from graph import Graph
import re

from parser import called_names, mentions_req
from retrieval import Search, rerank
from rules import decide


def call_graph(code_items, test_items):
    """KG edges from calls only: test->code and code->code."""
    graph = Graph()
    by_name = {}
    for item in code_items:
        by_name.setdefault(item.name, []).append(item)
        for alias in re.findall(r"alias (\w+) = \w+", item.text):
            by_name.setdefault(alias, []).append(item)  # alias resolves
    for item in code_items + test_items:
        for name in called_names(item.text):
            for target in by_name.get(name, []):
                if target.id != item.id:
                    kind = "tests" if item.kind == "test" else "calls"
                    graph.add(item.id, target.id, kind, 1.0, f"{item.name} calls {name}")
    return graph


def retrieve(requirement, code_items, test_items, graph=None, mode="rerank",
             limit=50):
    """Ranked evidence ids for one requirement.

    mode bm25: clause-level BM25. kg: BM25 seeds expanded 1-2 hops in
    the call graph (cap 50). rerank: KG result through the deterministic
    lexical rerank (not a cross-encoder model).
    """
    items = code_items + test_items
    documents = {item.id: item.text for item in items}
    search = Search([(item.id, item.text) for item in items])
    ranked = search.search(requirement.text, limit=limit, clauses=True)
    if mode == "bm25":
        return ranked
    graph = graph or call_graph(code_items, test_items)
    # Normalise BM25 to [0, 1] first, else raw scores dwarf the decayed
    # KG expansion scores and expansion can never change the ranking.
    top = max((score for _, score in ranked), default=0.0) or 1.0
    ranked = [(doc_id, score / top) for doc_id, score in ranked]
    seeds = [(doc_id, score) for doc_id, score in ranked[:10] if score > 0]
    expanded = graph.expand(seeds, hops=2, cap=50)
    merged = dict(ranked)
    seed_ids = {doc_id for doc_id, _ in seeds}
    for doc_id, score in expanded:
        if doc_id not in seed_ids:  # KG neighbour bonus on top of BM25
            merged[doc_id] = merged.get(doc_id, 0.0) + score
    ranked = sorted(merged.items(), key=lambda item: -item[1])[:limit]
    if mode == "kg":
        return ranked
    return rerank(requirement.text, ranked, documents, limit=limit)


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


def structural_links(requirement, code_items, test_items, ranked=None):
    """Promoted structural edges plus candidate retrieval edges.

    Promoted: exact req-id mention, real test/code calls, and the
    transitive req->code->test chain through a req-id link. Retrieval
    matches are candidate status only and never coverage evidence.
    Returns (source, target, kind, confidence, evidence, status).
    """
    edges, promoted_targets = [], set()
    by_id = {i.id: i for i in code_items + test_items}
    for item in code_items + test_items:
        if mentions_req(item.text, requirement.id):
            kind = "tests" if item.kind == "test" else "implements"
            edges.append((requirement.id, item.id, kind, 0.95,
                          f"mentions {requirement.id}", "promoted"))
            promoted_targets.add(item.id)
    code_by_name = {}
    for item in code_items:
        code_by_name.setdefault(item.name, []).append(item)
        for alias in re.findall(r"alias (\w+) = \w+", item.text):
            code_by_name.setdefault(alias, []).append(item)
    for item in code_items + test_items:
        for name in called_names(item.text):
            for target in code_by_name.get(name, []):
                if target.id != item.id:
                    kind = "tests" if item.kind == "test" else "calls"
                    edges.append((item.id, target.id, kind, 1.0,
                                  f"{item.name} calls {name}", "promoted"))
    # Criterion-test promotion: a test asserting a call to code whose
    # text shares the requirement subject promotes req->code/test.
    # Token overlap alone (no asserting call) stays candidate.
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
                    for src, dst, kind in ((requirement.id, target.id, "implements"),
                                           (requirement.id, item.id, "tests")):
                        if dst not in promoted_targets:
                            edges.append((src, dst, kind, 0.85,
                                          "criterion test calls subject-matching code",
                                          "promoted"))
                            promoted_targets.add(dst)
    linked_code = {t for _, t, k, *_ in edges
                   if k == "implements"}
    for source, target, kind, *_ in list(edges):
        if kind == "tests" and target in linked_code and source in by_id:
            edges.append((requirement.id, source, "tests", 0.9,
                          "transitive req->code->test", "promoted"))
            promoted_targets.add(source)
    for doc_id, score in (ranked or [])[:10]:
        if doc_id in by_id and doc_id not in promoted_targets and score > 0:
            edges.append((requirement.id, doc_id, "candidate",
                          min(score, 0.49),
                          "retrieval match (candidate only, not coverage)",
                          "candidate"))
    return edges


def expand_picks(code, tests, graph, code_items, test_items, cap=6):
    """Add promoted KG neighbours of picks (test<->code counterparts)."""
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
            bucket = tests if other.kind == "test" else code
            if len(bucket) < cap:
                bucket.append(other)
                have.add(doc_id)
    return code, tests


def build_graph(requirements, code_items, test_items):
    graph = call_graph(code_items, test_items)
    for req in requirements:
        ranked = retrieve(req, code_items, test_items, graph)
        for edge in structural_links(req, code_items, test_items, ranked):
            if edge[2] in ("candidate", "implements") or edge[0] == req.id:
                graph.add(*edge)
    return graph


def investigate(requirements, code_items, test_items):
    """Clause BM25 -> KG expansion -> rerank -> structural decision."""
    graph = call_graph(code_items, test_items)
    findings = []
    for req in requirements:
        ranked = retrieve(req, code_items, test_items, graph, mode="rerank")
        code, tests = pick_evidence(ranked, code_items, test_items)
        code, tests = expand_picks(code, tests, graph, code_items, test_items)
        for edge in structural_links(req, code, tests, ranked):
            graph.add(*edge)
        findings.append(decide(req, code, tests, known_code=code_items,
                               known_tests=test_items))
    return findings, graph
