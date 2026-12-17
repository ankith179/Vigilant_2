from graph import Graph
from parser import called_names
from retrieval import Search, rerank
from rules import decide


def call_graph(code_items, test_items):
    """KG edges from calls only: test->code and code->code."""
    graph = Graph()
    by_name = {}
    for item in code_items:
        by_name.setdefault(item.name, []).append(item)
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


def build_graph(requirements, code_items, test_items):
    graph = call_graph(code_items, test_items)
    for req in requirements:
        for doc_id, score in retrieve(req, code_items, test_items, graph)[:5]:
            if score <= 0:
                continue
            kind = "tests" if ":test_" in doc_id else "implements"
            graph.add(req.id, doc_id, kind, min(score, 1.0), "retrieval match")
    return graph


def investigate(requirements, code_items, test_items):
    """Clause BM25 -> KG expansion -> rerank -> deterministic decision."""
    graph = call_graph(code_items, test_items)
    findings = []
    for req in requirements:
        ranked = retrieve(req, code_items, test_items, graph, mode="rerank")
        code, tests = pick_evidence(ranked, code_items, test_items)
        for item in code + tests:
            kind = "tests" if item.kind == "test" else "implements"
            graph.add(req.id, item.id, kind, 1.0, "retrieval match")
        findings.append(decide(req, code, tests))
    return findings, graph
