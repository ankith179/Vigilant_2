from graph import Graph
import re

from parser import called_names, mentions_req, split_clauses
from retrieval import Search, balance_kinds, rerank
from config import settings
from diagnostics import check_python
from report import enrich
from rules import criterion_symbols, decide

# 11 agents. Each is a named stage with one job and one place in the
# flow. Routing is conditional: change impact runs only on changed
# symbols, the LLM judge inside evidence verification runs only on
# unresolved or abstained findings, report always runs last.
AGENTS = (
    ("requirement", "split requirement into clauses, check obligation",
     "start, per requirement"),
    ("code", "AST chunks, symbols, calls, stubs", "ingest"),
    ("test", "criterion tests, asserted symbols, missing tests", "ingest"),
    ("retrieval", "RAG: clause BM25 + dense + rerank evidence",
     "per requirement"),
    ("graph", "typed KG build, 1-2 hop expansion, stale edges",
     "per requirement, KG core"),
    ("traceability", "req-code-test links, candidate vs promoted",
     "after retrieval and graph"),
    ("consistency", "deterministic four-axis decision rules",
     "after traceability"),
    ("diagnostics", "static, type, dependency and safety checks",
     "on picked code"),
    ("change_impact", "changed symbol impact, stale drift, neighbours",
     "only when changed_ids given"),
    ("evidence", "verify evidence spans, reconcile, optional LLM judge",
     "before report; LLM only if unresolved"),
    ("report", "evidence, KG path, human level, notification, preview",
     "last, always"),
)
AGENT_NAMES = [name for name, _, _ in AGENTS]

# KG reserved-slot merge, tuned on dev splits only (heldout-dev +
# fresh-dev; pooled R@10 0.772 -> 0.854, complete@10 0.683 -> 0.829
# vs KG off). The pre-expansion head is preserved verbatim for the
# first KG_PRESERVE slots; counterparts of the top KG_SEEDS head
# items may only enter the next KG_RESERVE slots, kind-balanced, so
# expansion completes evidence without demoting head gold. Seeding
# from deeper ranks flooded the slots with distractor counterparts.
KG_PRESERVE = 6
KG_RESERVE = 4
KG_SEEDS = 4


def call_graph(code_items, test_items):
    """Typed KG from parsed facts: nodes, calls, covers, imports."""
    graph = Graph()
    for item in code_items + test_items:
        graph.add_artifact(item)
        for name in re.findall(r"^imports (.+)$", item.text, flags=re.M):
            for module in name.split():
                graph.add(item.id, module, "DEPENDS_ON", 1.0,
                          f"imports {module}", target_type="File")
    by_name = {}
    for item in code_items:
        by_name.setdefault(item.name, []).append(item)
        for alias in re.findall(r"alias (\w+) = \w+", item.text):
            by_name.setdefault(alias, []).append(item)  # alias resolves
    for item in code_items + test_items:
        # A test asserting on a symbol (call or plain reference, e.g.
        # "assert name is not None") verifies it, same as calling it.
        names = called_names(item.text)
        if item.kind == "test":
            names += [n for n in criterion_symbols(item) if n not in names]
        for name in names:
            for target in by_name.get(name, []):
                if target.id != item.id:
                    if item.kind == "test":
                        graph.add(item.id, target.id, "VERIFIES", 1.0,
                                  f"{item.name} asserts {name}")
                        graph.add(item.id, target.id, "COVERS", 1.0,
                                  f"{item.name} covers {name}")
                    else:
                        graph.add(item.id, target.id, "CALLS", 1.0,
                                  f"{item.name} calls {name}")
    return graph


def reserve_merge(base, counterparts, kinds, preserve=None, reserve=None):
    """Insert KG counterparts into reserved slots after a kept head.

    base is the pre-expansion ranking (the KG-off arm, verbatim).
    Its first `preserve` items keep their exact positions, so KG
    expansion can never demote head evidence. Up to `reserve`
    counterparts follow, kind-balanced (code/test alternating,
    starting with the kind scarcer in the preserved head), then the
    rest of base in its original order. Counterparts already in the
    preserved head are skipped; counterparts deeper in base are
    promoted into the reserved slot and removed from the tail.
    """
    preserve = KG_PRESERVE if preserve is None else preserve
    reserve = KG_RESERVE if reserve is None else reserve
    head, rest = base[:preserve], base[preserve:]
    head_ids = {doc_id for doc_id, _ in head}
    queues = {kind: [(doc_id, score) for doc_id, score in counterparts
                      if kinds.get(doc_id) == kind
                      and doc_id not in head_ids]
              for kind in ("code", "test")}
    counts = {kind: sum(1 for doc_id, _ in head
                         if kinds.get(doc_id) == kind)
              for kind in queues}
    order = sorted(queues, key=lambda kind: counts[kind])
    picked = []
    while len(picked) < reserve and any(queues.values()):
        for kind in order:
            if queues[kind] and len(picked) < reserve:
                picked.append(queues[kind].pop(0))
    # Score reserved items at the preserved head's floor so the
    # evidence picker treats them as head evidence, not tail noise.
    floor = head[-1][1] if head else 1.0
    picked = [(doc_id, floor) for doc_id, _ in picked]
    picked_ids = {doc_id for doc_id, _ in picked}
    tail = [(doc_id, score) for doc_id, score in rest
            if doc_id not in picked_ids]
    return head + picked + tail


def retrieve(requirement, code_items, test_items, graph=None, mode="rerank",
             limit=50):
    """Ranked evidence ids for one requirement.

    Modes: bm25 (clause BM25 + dense bonus), bm25+rerank (KG off
    ablation arm), kg (hybrid + KG counterparts in reserved slots),
    rerank (rerank head preserved + KG counterparts, full system).
    Rerank is lexical, not a cross-encoder model. Code/test kinds
    are interleaved in the head of every ranking so tiny test/stub
    chunks are not buried. KG modes never re-sort the pre-expansion
    head: expansion only fills reserved slots after it, because the
    old bonus-merge demoted gold the rerank had already placed.
    """
    items = code_items + test_items
    documents = {item.id: item.text for item in items}
    kinds = {item.id: item.kind for item in items}
    search = Search([(item.id, item.text) for item in items])
    ranked = search.hybrid(requirement.text, limit=limit)
    if mode == "bm25":
        return balance_kinds(ranked, kinds)
    if mode == "bm25+rerank":  # KG off: same rerank, no expansion
        return balance_kinds(
            rerank(requirement.text, ranked, documents, limit=limit),
            kinds)
    graph = graph or call_graph(code_items, test_items)
    # Pre-expansion head, identical to the matched KG-off arm.
    if mode == "kg":
        base = balance_kinds(ranked, kinds)
    else:
        base = balance_kinds(
            rerank(requirement.text, ranked, documents, limit=limit),
            kinds)
    # Seeds are the top of the preserved head itself: their KG
    # counterparts are the missing half of evidence already found.
    # Normalise to [0, 1], else raw scores dwarf expansion scores.
    top = max((score for _, score in base), default=0.0) or 1.0
    seeds = [(doc_id, score / top) for doc_id, score in base[:KG_SEEDS]
             if score > 0]
    seed_ids = {doc_id for doc_id, _ in seeds}
    counterparts = [(doc_id, score)
                    for doc_id, score in graph.expand(seeds, hops=2, cap=50)
                    if doc_id not in seed_ids and doc_id in kinds]
    return reserve_merge(base, counterparts, kinds)[:limit]


def pick_evidence(ranked, code_items, test_items, per_kind=3, floor=0.3):
    """Top few code/test chunks scoring at least floor * best score."""
    if not ranked:
        return [], []
    best = max(score for _, score in ranked) or 1.0
    code_by_id = {item.id: item for item in code_items}
    test_by_id = {item.id: item for item in test_items}
    code, tests = [], []
    for doc_id, score in ranked:
        if score < floor * best:
            continue
        if doc_id in code_by_id and len(code) < per_kind:
            code.append(code_by_id[doc_id])
        elif doc_id in test_by_id and len(tests) < per_kind:
            tests.append(test_by_id[doc_id])
    return code, tests



def structural_links(requirement, code_items, test_items, ranked=None,
                     use_kg=True):
    """Typed structural edges plus candidate retrieval edges.

    Deterministic: exact req-id mention, real test/code calls.
    Heuristic: criterion-test and transitive req->code->test links.
    Retrieval matches are candidate/heuristic, never coverage.
    use_kg=False is the ablation arm: direct req-id links only, no
    call/transitive/criterion inference. Returns tuples
    (source, target, kind, confidence, evidence, status, provenance);
    graph.add stores them in canonical direction.
    """
    edges, promoted_targets = [], set()
    by_id = {i.id: i for i in code_items + test_items}
    for item in code_items + test_items:
        if mentions_req(item.text, requirement.id):
            kind = "VERIFIES" if item.kind == "test" else "IMPLEMENTS"
            edges.append((requirement.id, item.id, kind, 0.95,
                          f"mentions {requirement.id}", "promoted",
                          "deterministic"))
            promoted_targets.add(item.id)
    if use_kg:
        code_by_name = {}
        for item in code_items:
            code_by_name.setdefault(item.name, []).append(item)
            for alias in re.findall(r"alias (\w+) = \w+", item.text):
                code_by_name.setdefault(alias, []).append(item)
        for item in code_items + test_items:
            for name in called_names(item.text):
                for target in code_by_name.get(name, []):
                    if target.id != item.id:
                        kind = "VERIFIES" if item.kind == "test" else "CALLS"
                        edges.append((item.id, target.id, kind, 1.0,
                                      f"{item.name} calls {name}",
                                      "promoted", "deterministic"))
                        if item.kind == "test":
                            edges.append((item.id, target.id, "COVERS", 1.0,
                                          f"{item.name} covers {name}",
                                          "promoted", "deterministic"))
        # Criterion-test promotion: asserting call to subject-matching
        # code. Token overlap alone (no asserting call) stays candidate.
        from retrieval import words as _words
        subject = {w for w in _words(requirement.text)
                   if len(w) > 3 and w not in ("must", "shall", "system",
                                               "when", "exceeds", "required")}
        for item in test_items:
            if "assert" not in item.text:
                continue
            for name in called_names(item.text):
                for target in code_by_name.get(name, []):
                    if subject & set(_words(target.text)):
                        for src, dst, kind in (
                                (requirement.id, target.id, "IMPLEMENTS"),
                                (requirement.id, item.id, "VERIFIES")):
                            if dst not in promoted_targets:
                                edges.append((src, dst, kind, 0.85,
                                              "criterion test calls "
                                              "subject-matching code",
                                              "promoted", "heuristic"))
                                promoted_targets.add(dst)
        linked_code = {t for _, t, k, *_ in edges if k == "IMPLEMENTS"}
        for source, target, kind, *_ in list(edges):
            if kind == "VERIFIES" and target in linked_code and source in by_id:
                edges.append((requirement.id, source, "VERIFIES", 0.9,
                              "transitive req->code->test", "promoted",
                              "heuristic"))
                promoted_targets.add(source)
    for doc_id, score in (ranked or [])[:10]:
        if doc_id in by_id and doc_id not in promoted_targets and score > 0:
            edges.append((requirement.id, doc_id, "CANDIDATE",
                          min(score, 0.49),
                          "retrieval match (candidate only, not coverage)",
                          "candidate", "heuristic"))
    return edges


def expand_picks(code, tests, graph, code_items, test_items, cap=6,
                 ranked=None, floor=0.3):
    """Add promoted KG neighbours of picks (test<->code counterparts).

    Promoted edges are structural evidence (a test asserting on the
    picked code), so neighbours are admitted even when retrieval
    scored the small test chunk below the floor. That is the KG's
    job: complete the evidence retrieval alone missed.
    """
    allowed = None
    by_id = {i.id: i for i in code_items + test_items}
    have = {i.id for i in code + tests}
    for item in list(code[:2] + tests[:2]):  # top picks only
        linked = [e.target for e in graph.outgoing[item.id]
                  if e.status == "promoted"]
        linked += [e.source for e in graph.incoming[item.id]
                   if e.status == "promoted"]
        for doc_id in linked:
            other = by_id.get(doc_id)
            if other is None or doc_id in have:
                continue
            if allowed is not None and doc_id not in allowed:
                continue
            bucket = tests if other.kind == "test" else code
            if len(bucket) < cap:
                bucket.append(other)
                have.add(doc_id)
    return code, tests


def add_requirement(graph, requirement):
    """Requirement + Clause nodes, Clause -DERIVED_FROM-> Requirement."""
    graph.add_artifact(requirement)
    for index, clause in enumerate(split_clauses(requirement.text), 1):
        clause_id = f"clause:{requirement.id}:{index}"
        graph.add_node(clause_id, "Clause", clause[:60],
                       requirement.revision)
        graph.add(clause_id, requirement.id, "DERIVED_FROM", 1.0,
                  "clause split of requirement")
    return graph


def build_graph(requirements, code_items, test_items):
    graph = call_graph(code_items, test_items)
    for req in requirements:
        add_requirement(graph, req)
        ranked = retrieve(req, code_items, test_items, graph)
        for edge in structural_links(req, code_items, test_items, ranked):
            if edge[2] in ("CANDIDATE", "IMPLEMENTS") or edge[0] == req.id:
                graph.add(*edge)
    return graph


def investigate(requirements, code_items, test_items, use_kg=True,
                changed_ids=(), commit="working-tree",
                llm_client=None, use_llm=None):
    """11-agent flow per requirement, conditional routing.

    requirement -> code/test facts -> retrieval RAG -> graph KG ->
    traceability -> consistency rules -> diagnostics -> change
    impact (only if changed) -> evidence verify (LLM judge only if
    unresolved/abstained and enabled) -> report human level.
    use_kg=False is the matched ablation arm. Deterministic rules
    keep the final decision unless they abstain and a strict-JSON
    LLM verdict cites real evidence with high confidence.
    """
    if use_llm is None:
        use_llm = settings.llm_enabled
    graph = call_graph(code_items, test_items)
    findings = []
    for req in requirements:
        run = ["requirement", "code", "test", "retrieval", "graph",
               "traceability", "consistency", "diagnostics"]
        add_requirement(graph, req)
        mode = "rerank" if use_kg else "bm25+rerank"
        ranked = retrieve(req, code_items, test_items, graph, mode=mode)
        code, tests = pick_evidence(ranked, code_items, test_items)
        if use_kg:
            code, tests = expand_picks(code, tests, graph,
                                       code_items, test_items,
                                       ranked=ranked)
        for edge in structural_links(req, code, tests, ranked,
                                     use_kg=use_kg):
            graph.add(*edge)
        finding = decide(req, code, tests, known_code=code_items,
                         known_tests=test_items)
        checks = []
        for item in code:
            lines = item.text.splitlines()
            while lines and lines[0].startswith(("symbol ", "calls ")):
                lines.pop(0)
            checks += check_python(item.path or item.id,
                                   "\n".join(lines))
        if changed_ids:
            run.append("change_impact")
            finding.kg_path = graph.neighbours(changed_ids[0], hops=2)
        run.append("evidence")
        if use_llm and (finding.decision == "unresolved"
                        or finding.abstained):
            if llm_client is None:
                from llm import OllamaClient
                llm_client = OllamaClient()
            by_id = {i.id: i for i in code_items + test_items}
            ranked_items = [by_id[d] for d, _ in ranked[:6]
                            if d in by_id]
            verdict = llm_client.judge(req, code + tests or ranked_items)
            finding.llm = verdict
            if verdict["decision"] != "unresolved" \
                    and verdict["confidence"] >= 0.8 \
                    and verdict["evidence_ids"]:
                finding.decision = verdict["decision"]
                finding.axes = verdict["axes"]
                finding.confidence = verdict["confidence"]
                finding.abstained = False
                finding.reason = "llm judge: " + verdict["reason"]
        run.append("report")
        enrich(finding, req, code, tests, graph, run)
        finding.notification["diagnostics"] = checks
        finding.notification["llm"] = finding.llm
        findings.append(finding)
    if changed_ids:
        graph.mark_changed(changed_ids, commit)
    return dedupe_findings(findings), graph


def dedupe_findings(findings):
    """Merge identical findings, keeping all evidence, order stable."""
    merged, order = {}, []
    for finding in findings:
        key = (finding.requirement_id, finding.decision, finding.reason)
        if key not in merged:
            merged[key] = finding
            order.append(key)
        else:
            kept = merged[key]
            kept.evidence = list(dict.fromkeys(
                kept.evidence + finding.evidence))
            kept.confidence = max(kept.confidence, finding.confidence)
    return [merged[key] for key in order]


def reconcile(findings):
    """Deterministic agent-disagreement reconciliation.

    Findings without evidence are unsupported and rejected. The rest
    vote by confidence; a clear winner is reported with the conflict
    noted, a tie stays unresolved for a human. No LLM needed.
    """
    supported = [f for f in findings if f.evidence]
    rejected = len(findings) - len(supported)
    if not supported:
        return {"decision": "unresolved", "conflict": True,
                "reason": "all agent claims unsupported, rejected",
                "rejected": rejected, "votes": {}}
    votes = {}
    for finding in supported:
        votes[finding.decision] = votes.get(finding.decision, 0.0) + \
            max(finding.confidence, 0.1)
    ranked = sorted(votes.items(), key=lambda item: -item[1])
    conflict = len(ranked) > 1
    if conflict and ranked[0][1] - ranked[1][1] < 0.2:
        return {"decision": "unresolved", "conflict": True,
                "reason": "agents disagree, no clear winner, human review",
                "rejected": rejected, "votes": votes}
    return {"decision": ranked[0][0], "conflict": conflict,
            "reason": "evidence-backed vote" +
                      (" after agent disagreement" if conflict else ""),
            "rejected": rejected, "votes": votes}
