from graph import Graph
from parser import called_names
from retrieval import Search
from rules import decide


def build_graph(requirements, code_items, test_items):
    graph = Graph()
    search = Search([(item.id, item.text) for item in code_items + test_items])

    for req in requirements:
        for item_id, score in search.search(req.text, limit=5):
            if score <= 0:
                continue
            kind = "tests" if ":test_" in item_id else "implements"
            graph.add(req.id, item_id, kind, min(score, 1.0), "bm25 match")

    by_name = {item.name: item for item in code_items}
    for test in test_items:
        for name in called_names(test.text):
            if name in by_name:
                graph.add(test.id, by_name[name].id, "tests", 1.0, "test calls code")
    return graph


def investigate(requirements, code_items, test_items):
    """One simple flow: graph links, then deterministic decision per requirement."""
    graph = build_graph(requirements, code_items, test_items)
    code_by_id = {item.id: item for item in code_items}
    test_by_id = {item.id: item for item in test_items}
    findings = []

    for req in requirements:
        linked = graph.neighbours(req.id, hops=1)
        linked_code = [code_by_id[i] for i in linked if i in code_by_id]
        linked_tests = [test_by_id[i] for i in linked if i in test_by_id]
        findings.append(decide(req, linked_code, linked_tests))

    return findings, graph
