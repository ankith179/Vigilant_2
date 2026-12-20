from graph import Graph
import re

from parser import called_names, mentions_req, split_clauses
from retrieval import balance_kinds, cached_search, rerank, words
from config import settings
from rules import (_content, _req_rule, _stem, _test_asserts,
                   alias_map, criterion_symbols, is_stub,
                   resolve_alias, symbol_match)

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

# KG reserved-slot merge, tuned on dev splits only. 2026-12-18
# sweep on pooled dev n=222 (round1/fresh/hard/extra/round7/round8
# dev, test untouched) with asserted-identity bonus and coverage
# gate: preserve 4/reserve 8/seeds 2, pick 4 per kind, retrieve
# limit 100. The pre-expansion head is preserved verbatim for the
# first KG_PRESERVE slots; counterparts of the top KG_SEEDS head
# items may only enter the next KG_RESERVE slots, kind-balanced, so
# expansion completes evidence without demoting head gold. Seeding
# from deeper ranks flooded the slots with distractor counterparts.
KG_PRESERVE = 4
KG_RESERVE = 8
KG_SEEDS = 2
PICK_PER_KIND = 4
PICK_FLOOR = 0.0
RETRIEVE_LIMIT = 100  # dev-tuned 2026-12-18 pooled dev n=222
# Exact-symbol gating + sibling penalty (Claude/Gemini consensus
# 2026-12-19): when the requirement names a symbol that exists in
# the indexed corpus, that symbol (and its test_<name>) is identity
# evidence and near-name siblings are penalised, not trusted for
# sharing requirement words. Env overrides exist only so the
# dev_repo_stress harness can sweep tau/gamma on dev repos;
# defaults are set from that sweep, never from sealed/fresh runs.
import os as _os
# Dev-stress 2026-12-19 (157 dev-repo cases, paired): gate on
# 125/157 at every tau/gamma swept, gate off 128/157, pruned
# BM25+KG no-rerank/no-gate 126/157, BM25 alone 127/157.
# Harmful stage pruned: gate defaults OFF, opt-in by env only.
EXACT_GATE = _os.environ.get("VIGILANT_EXACT_GATE", "0") == "1"
EXACT_GATE_TAU = float(_os.environ.get("VIGILANT_EXACT_TAU", "0.6"))
EXACT_GATE_GAMMA = float(_os.environ.get("VIGILANT_EXACT_GAMMA", "0.5"))
_retrieve_cache = {}


def _named_symbols(requirement, items):
    """Corpus symbols the requirement names exactly.

    Exact token (parse_limit) or every symbol word present
    (context + manager for contextmanager, multiword only so a
    stemmed single word is not identity). Test chunks map to
    their subject symbol.
    """
    req_words = set(words(requirement.text))
    names = {item.name[5:] if item.name.startswith("test_")
             else item.name for item in items}
    names = {n for n in names if len(n) > 2
             and not n.startswith("__")}
    # Exact token wins outright: parse_limit in the text must
    # not also name sibling parse_limits via word subset.
    exact = {n for n in names if re.search(
        r"\b" + re.escape(n) + r"\b", requirement.text)}
    if exact:
        return exact
    return {n for n in names
            if len(set(words(n)) - {"test"}) > 1
            and set(words(n)) - {"test"} <= req_words}


def exact_gate(requirement, ranked, items, tau=None, gamma=None):
    """Boost named-symbol evidence, penalise near-name siblings.

    Sibling = different symbol sharing at least tau of its symbol
    words with a named symbol (parse_limits vs parse_limit,
    asynccontextmanager vs contextmanager). Scores only; rules
    still decide. No named symbol in corpus: ranking unchanged,
    so absence evidence in rules.py stays the missing-code path.
    """
    if not EXACT_GATE or not ranked:
        return ranked
    tau = EXACT_GATE_TAU if tau is None else tau
    gamma = EXACT_GATE_GAMMA if gamma is None else gamma
    named = _named_symbols(requirement, items)
    if not named:
        return ranked
    named_words = {name: set(words(name)) - {"test"}
                   for name in named}
    by_id = {item.id: item for item in items}
    top = max((score for _, score in ranked), default=0.0) or 1.0
    out = []
    for doc_id, score in ranked:
        item = by_id.get(doc_id)
        if item is None:
            out.append((doc_id, score))
            continue
        name = item.name[5:] if item.name.startswith("test_") \
            else item.name
        if name in named:
            out.append((doc_id, score + top))
            continue
        symbol_words = set(words(name)) - {"test"}
        sibling = bool(symbol_words) and any(
            len(symbol_words & words_set)
            / max(len(symbol_words), len(words_set)) >= tau
            for words_set in named_words.values())
        out.append((doc_id, score * gamma if sibling else score))
    return sorted(out, key=lambda pair: -pair[1])


def _code_by_name(code_items, test_items=()):
    """Code chunks by symbol name, aliases resolved to targets.

    Alias lines on code and test chunks (import-as in a test
    file, re-export in __init__) map the alias name to the
    target chunk; a qualified target (impl.validate_x) pairs
    only with copies in that module when such a copy exists,
    so a same-named sibling does not get the VERIFIES edge.
    Chains resolve through rules.resolve_alias.
    """
    by_name = {}
    for item in code_items:
        by_name.setdefault(item.name, []).append(item)
    aliases = alias_map(list(code_items) + list(test_items))
    for alias in aliases:
        for target in resolve_alias(alias, aliases):
            leaf = target.rsplit(".", 1)[-1]
            copies = by_name.get(leaf, [])
            if "." in target:
                module = target.rsplit(".", 2)[-2]
                paired = [i for i in copies
                          if _stem(i.path) == module
                          or i.id.split(":", 1)[-1] == target]
                copies = paired or copies
            existing = by_name.setdefault(alias, [])
            seen = {id(i) for i in existing}
            for item in copies:
                if id(item) not in seen:
                    existing.append(item)
                    seen.add(id(item))
    return by_name


def call_graph(code_items, test_items, compact=False):
    """Typed KG from parsed facts: nodes, calls, covers, imports."""
    graph = Graph(compact=compact)
    for item in code_items + test_items:
        graph.add_artifact(item, compact=compact)
        for name in re.findall(r"^imports (.+)$", item.text, flags=re.M):
            for module in name.split():
                graph.add(item.id, module, "DEPENDS_ON", 1.0,
                          f"imports {module}", target_type="File")
    # CONTAINS structure edges (2026-12-18 dev work): file -> symbol
    # and class -> method, plus test-file -> module-symbol, so a tiny
    # stub/test chunk whose symbol never appears in the requirement is
    # reachable in 2 hops from a sibling seed in the same file/class.
    # Guards against snippet leakage: a file must hold >=3 chunks
    # (snippet cases put gold code+test alone in one artificial file),
    # and test/module linking needs distinct real paths with matching
    # stems (test_foo.py -> foo.py).
    from collections import Counter
    import os
    if os.environ.get("VIGILANT_NO_CONTAINS"):
        items = []
    else:
        items = code_items + test_items
    per_path = Counter(i.path for i in items if i.path)
    by_id = {i.id: i for i in items}
    for item in items:
        if item.path and per_path[item.path] >= 3:
            graph.add(item.path, item.id, "CONTAINS", 0.5,
                      f"{item.path} contains {item.name}",
                      source_type="File")
        if ":" in item.id:
            path, qualified = item.id.split(":", 1)
            if "." in qualified:
                parent_id = f"{path}:{qualified.rsplit('.', 1)[0]}"
                if parent_id in by_id and parent_id != item.id:
                    graph.add(parent_id, item.id, "CONTAINS", 0.8,
                              f"{qualified.rsplit('.', 1)[0]} contains "
                              f"{item.name}")
    code_by_stem = {}
    for item in [i for i in items if i.kind == "code"]:
        stem = os.path.splitext(os.path.basename(item.path or ""))[0]
        if stem:
            code_by_stem.setdefault(stem, []).append(item)
    # Unique test paths only: repeating the same CONTAINS edges
    # for every test chunk in a file is dedupe work, not new
    # edges (very-large repo runtime ledger, exact-preserving).
    seen_test_paths = set()
    for item in [i for i in items if i.kind == "test"]:
        stem = os.path.splitext(os.path.basename(item.path or ""))[0]
        module = stem[5:] if stem.startswith("test_") else (
            stem[:-5] if stem.endswith("_test") else "")
        if not module:
            continue
        if item.path not in seen_test_paths:
            seen_test_paths.add(item.path)
            for target in code_by_stem.get(module, []):
                if target.path != item.path:
                    graph.add(item.path, target.id, "CONTAINS", 0.5,
                              f"test file for module {module}",
                              source_type="File")
        graph.add(item.path, item.id, "CONTAINS", 0.5,
                  f"{item.path} contains {item.name}",
                  source_type="File")
    by_name = _code_by_name(code_items, test_items)
    for item in code_items + test_items:
        # A test asserting on a symbol (call or plain reference, e.g.
        # "assert name is not None") verifies it, same as calling it.
        names = list(dict.fromkeys(called_names(item.text)))
        if item.kind == "test":
            names += [n for n in criterion_symbols(item) if n not in names]
        for name in names:
            targets = by_name.get(name, [])
            if len(targets) > 25:
                # Ambiguous common name (get/save/delete in a
                # very large repo): name-only linking to every
                # copy is KG noise and quadratic edge work.
                # Keep same-module copies only, where identity
                # pairing is evidence, not a guess.
                stem = _stem(item.path)
                targets = [t for t in targets
                           if t.path == item.path
                           or _stem(t.path) == stem
                           or _stem(t.path) == stem[5:]]
            for target in targets:
                if target.id != item.id:
                    if item.kind == "test":
                        graph.add(item.id, target.id, "VERIFIES", 1.0,
                                  f"{item.name} asserts {name}")
                        graph.add(item.id, target.id, "COVERS", 1.0,
                                  f"{item.name} covers {name}")
                    else:
                        graph.add(item.id, target.id, "CALLS", 1.0,
                                  f"{item.name} calls {name}")
    return graph.compact() if compact else graph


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
             limit=None):
    """Cached retrieve: stage ablations reuse one case corpus."""
    # Hashed key + small cap: retaining a 40k-item tuple key
    # per case OOM-killed very-large sealed runs (2026-12-20,
    # no scores seen). Hash covers the same identity fields.
    import hashlib as _hl
    _h = _hl.blake2b(digest_size=16)
    for _part in (requirement.id, requirement.text, mode,
                  str(limit), str(EXACT_GATE),
                  str(EXACT_GATE_TAU), str(EXACT_GATE_GAMMA),
                  _os.environ.get("VIGILANT_NO_CONTAINS") or ""):
        _h.update(_part.encode()); _h.update(b"\0")
    for _item in code_items + test_items:
        _h.update(_item.id.encode()); _h.update(b"\0")
        _h.update(str(hash(_item.text)).encode()); _h.update(b"\0")
    key = (_h.digest(), id(graph) if graph is not None else None)
    cached = _retrieve_cache.get(key)
    if cached is not None:
        return list(cached)
    result = _retrieve_uncached(
        requirement, code_items, test_items, graph, mode, limit)
    if len(_retrieve_cache) >= 4:
        _retrieve_cache.clear()
    _retrieve_cache[key] = tuple(result)
    return result


def _retrieve_uncached(requirement, code_items, test_items, graph=None,
                       mode="rerank", limit=None):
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
    limit = RETRIEVE_LIMIT if limit is None else limit
    items = code_items + test_items
    documents = {item.id: item.text for item in items}
    kinds = {item.id: item.kind for item in items}
    search = cached_search([(item.id, item.text) for item in items])
    ranked = search.hybrid(requirement.text, limit=limit)
    if mode == "bm25":
        return balance_kinds(ranked, kinds)
    # Symbol-name candidate generation: in a full repository the
    # gold stub/test chunk is tiny and BM25 buries it under sibling
    # docstrings, but its symbol name (dispatch_hook, test_merge_
    # hooks) overlaps the requirement words. Add symbol-overlap
    # candidates to the rerank pool; rerank still orders them.
    req_words = set(words(requirement.text)) - {
        "the", "system", "must", "test", "req"}
    have = {doc_id for doc_id, _ in ranked}
    top_score = max((score for _, score in ranked), default=0.0) or 1.0
    extra = []
    for item in items:
        if item.id in have:
            continue
        symbol_words = set(words(item.name)) - {"test"}
        if not symbol_words:
            continue
        hits = sum(1 for w in symbol_words
                   if w in req_words or any(
                       len(w) >= 4 and len(r) >= 4
                       and (w in r or r in w) for r in req_words))
        if hits and hits / len(symbol_words) >= 0.5:
            extra.append((item.id,
                          top_score * 0.5 * hits / len(symbol_words)))
    if extra:
        ranked = ranked + sorted(extra, key=lambda pair: -pair[1])[:50]
    if mode == "bm25+rerank":  # KG off: same rerank, no expansion
        return exact_gate(requirement, balance_kinds(
            rerank(requirement.text, ranked, documents, limit=limit),
            kinds), items)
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
    # Order counterparts for the reserve slots: a tiny stub chunk
    # reached via CONTAINS scores far below direct VERIFIES/CALLS
    # counterparts, so plain graph score fills the slots with
    # siblings and the stub never surfaces (dev real-repo ablation
    # 2026-12-18: CONTAINS alone changed nothing). Stub-like code
    # and symbol overlap with the requirement are generic evidence
    # signals, so they boost counterpart order only.
    by_id = {item.id: item for item in items}
    def _counterpart_key(pair):
        doc_id, score = pair
        item = by_id[doc_id]
        bonus = 0.0
        if item.kind == "code" and re.search(
                r"return None\s*$|raise NotImplementedError|^\s*pass\s*$|"
                r"^\s*\.\.\.\s*$", item.text, flags=re.M):
            bonus += 0.30
        symbol_words = set(words(item.name)) - {"test"}
        if symbol_words:
            bonus += 0.20 * len(symbol_words & req_words) / len(symbol_words)
        return -(score + bonus)
    counterparts.sort(key=_counterpart_key)
    return exact_gate(
        requirement,
        reserve_merge(base, counterparts, kinds)[:limit], items)


def pick_evidence(ranked, code_items, test_items, per_kind=None, floor=None,
                  requirement=None):
    """Top few code/test chunks scoring at least floor * best score.

    Floor dev-tuned 2026-12-17 pooled dev n=51: rerank scores are
    compressed, so floor 0.3 dropped gold test/stub chunks (exact
    0.745); floor 0.0 keeps top picks and rules reject distractors
    by identity (exact 0.882, 0.902 with header weighting).
    """
    per_kind = PICK_PER_KIND if per_kind is None else per_kind
    floor = PICK_FLOOR if floor is None else floor
    if not ranked:
        return [], []
    best = max(score for _, score in ranked) or 1.0
    code_by_id = {item.id: item for item in code_items}
    test_by_id = {item.id: item for item in test_items}
    code, tests = [], []
    # Pick by score, not list order: KG reserve slots sit ahead of
    # higher-scored tail evidence in the merged ranking, and order
    # picking missed gold code sitting in that tail.
    for doc_id, score in sorted(ranked, key=lambda pair: -pair[1]):
        if score < floor * best:
            continue
        if doc_id in code_by_id and len(code) < per_kind:
            code.append(code_by_id[doc_id])
        elif doc_id in test_by_id and len(tests) < per_kind:
            tests.append(test_by_id[doc_id])
    if requirement is not None:
        # Candidate union: a criterion test asserting the
        # requirement threshold (limit/limit+1) is identity
        # evidence even when distractor tests outrank it and fill
        # the pick cap; without it a deleted symbol is invisible.
        limit, _sign = _req_rule(requirement.text)
        if limit is not None:
            have = {t.id for t in tests}
            for doc_id, _score in ranked:
                item = test_by_id.get(doc_id)
                if item is None or item.id in have:
                    continue
                if any(a[1] in (limit, limit + 1)
                       for a in _test_asserts(item)):
                    tests.append(item)
                    have.add(item.id)
        # Candidate union (symbol-table lookup): retrieval buries
        # the tiny stub chunk under sibling implementations in a
        # full repo, so add stub code whose symbol the requirement
        # names (prefix-aware) plus tests asserting those stubs,
        # even when they never ranked. Rules still decide; a
        # distractor stub sharing subject words is gated there by
        # primary coverage and criterion evidence.
        req_words = _content(requirement.text)
        have_code = {i.id for i in code}
        stub_names = set()
        for item in code_items:
            if item.id in have_code or not is_stub(item):
                continue
            if item.name.startswith("__") and item.name.endswith("__"):
                continue
            if symbol_match(item.name, req_words) >= 0.99:
                code.append(item)
                have_code.add(item.id)
                stub_names.add(item.name)
                if len(stub_names) >= 4:
                    break
        if stub_names:
            have_tests = {t.id for t in tests}
            added = 0
            for item in test_items:
                if item.id in have_tests or added >= 4:
                    continue
                if stub_names & set(criterion_symbols(item)):
                    tests.append(item)
                    have_tests.add(item.id)
                    added += 1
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
        code_by_name = _code_by_name(code_items, test_items)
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


def expand_picks(code, tests, graph, code_items, test_items, cap=10,
                 ranked=None, floor=0.3):
    """Add promoted KG neighbours of picks (test<->code counterparts).

    Promoted edges are structural evidence (a test asserting on the
    picked code), so neighbours are admitted even when retrieval
    scored the small test chunk below the floor. That is the KG's
    job: complete the evidence retrieval alone missed. Neighbours
    are ordered before the cap applies: criterion tests asserting
    a picked code symbol first (click echo/stdout: the one real
    criterion test sat beyond cap behind calling tests), then
    stub code counterparts, then the rest in graph order.
    """
    by_id = {i.id: i for i in code_items + test_items}
    have = {i.id for i in code + tests}
    picked_names = {i.name for i in code}
    candidates = []
    for item in list(code + tests):  # every pick's counterpart
        linked = [e.target for e in graph.outgoing[item.id]
                  if e.status == "promoted" and e.kind != "CONTAINS"]
        linked += [e.source for e in graph.incoming[item.id]
                   if e.status == "promoted" and e.kind != "CONTAINS"]
        for doc_id in linked:
            other = by_id.get(doc_id)
            if other is None or doc_id in have:
                continue
            have.add(doc_id)
            candidates.append(other)

    def priority(item):
        if item.kind == "test" and picked_names & set(
                criterion_symbols(item)):
            return 0
        if item.kind == "code" and is_stub(item):
            return 1
        return 2

    for other in sorted(candidates, key=priority):
        bucket = tests if other.kind == "test" else code
        if len(bucket) < cap:
            bucket.append(other)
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
    from workflow import run_requirement
    findings = []
    for req in requirements:
        finding, llm_client = run_requirement(
            req, code_items, test_items, graph, use_kg=use_kg,
            changed_ids=changed_ids, llm_client=llm_client,
            use_llm=use_llm)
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
