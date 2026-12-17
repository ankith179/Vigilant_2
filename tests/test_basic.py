import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents import investigate
from diagnostics import check_python
from evaluation import complete_recall_at_k, exact_match, recall_at_k
from graph import Graph
from parser import parse_python, parse_requirements
from retrieval import Search
from store import Store
from models import Artifact


def test_parser_and_flow():
    reqs = parse_requirements("r.md", "REQ-001 The system must validate payment\n")
    items = parse_python(
        "pay.py",
        "def handle_payment(x):\n    validate_payment(x)\n    return True\n\n"
        "def test_handle_payment():\n    assert handle_payment(1)\n",
    )
    code = [i for i in items if i.kind == "code"]
    tests = [i for i in items if i.kind == "test"]
    findings, graph = investigate(reqs, code, tests)
    assert findings[0].decision == "supported"
    assert graph.edges


def test_missing_test_is_contradicted():
    reqs = parse_requirements("r.md", "REQ-001 The system must validate payment\n")
    items = parse_python("pay.py", "def handle_payment(x):\n    validate_payment(x)\n")
    findings, _ = investigate(reqs, items, [])
    assert findings[0].decision == "contradicted"


def test_graph_impact_and_path():
    graph = Graph()
    graph.add("REQ-1", "code:a", "implements")
    graph.add("code:a", "test:a", "tests")
    assert graph.path("REQ-1", "test:a") == ["REQ-1", "code:a", "test:a"]
    assert "test:a" in graph.neighbours("REQ-1", hops=2)


def test_search_and_metrics():
    search = Search([("a", "validate payment audit"), ("b", "login user")])
    assert search.search("payment validate")[0][0] == "a"
    assert exact_match(["supported"], ["supported"]) == 1.0
    assert recall_at_k(["a", "b"], ["a"], k=1) == 1.0
    assert complete_recall_at_k(["a"], ["a", "b"], k=10) == 0.0


def test_store_and_diagnostics():
    store = Store()
    store.add_artifact(Artifact("REQ-1", "requirement", "REQ-1", "must validate"))
    assert store.artifacts("requirement")[0].id == "REQ-1"
    assert check_python("x.py", "try:\n    pass\nexcept:\n    pass\n")
    assert check_python("x.py", "def broken(:\n")


def test_ast_chunks_and_clauses():
    from parser import chunk_python, split_clauses
    items = chunk_python(
        "pay.py",
        "class Payments:\n    \"\"\"Payment rules.\"\"\"\n"
        "    def handle(self, x):\n        \"\"\"Validate payment.\"\"\"\n"
        "        return validate_payment(x)\n")
    ids = [item.id for item in items]
    assert "pay.py:Payments" in ids and "pay.py:Payments.handle" in ids
    handle = [i for i in items if i.name == "handle"][0]
    assert "symbol Payments.handle" in handle.text
    assert "docstring Validate payment." in handle.text
    assert "calls validate_payment" in handle.text
    clauses = split_clauses(
        "REQ-9 The system must validate payment and record audit. "
        "It must notify the user")
    assert len(clauses) >= 2


def test_kg_expansion_and_rerank():
    from agents import call_graph, retrieve
    reqs = parse_requirements("r.md", "REQ-001 The system must validate payment\n")
    items = parse_python(
        "pay.py",
        "def handle_payment(x):\n    validate_payment(x)\n    return True\n\n"
        "def test_handle_payment():\n    assert handle_payment(1)\n\n"
        "def handle_login(x):\n    validate_login(x)\n    return True\n")
    code = [i for i in items if i.kind == "code"]
    tests = [i for i in items if i.kind == "test"]
    graph = call_graph(code, tests)
    assert graph.edges  # call edges survive AST chunk headers
    expanded = graph.expand([(code[0].id, 1.0)], hops=2, cap=5)
    assert tests[0].id in [doc_id for doc_id, _ in expanded]
    ranked = retrieve(reqs[0], code, tests, graph, mode="rerank")
    assert ranked[0][0] == code[0].id


def test_abstain_and_selective():
    from evaluation import calibration_error, selective_metrics
    from rules import decide
    vague = Artifact("REQ-X", "requirement", "REQ-X", "Make it fast and nice")
    finding = decide(vague, [], [])
    assert finding.decision == "unresolved" and finding.abstained
    assert set(finding.axes) == {"trace", "consistency",
                                 "test_obligation", "contract_authority"}
    metrics = selective_metrics([1.0, 0.0], [0.9, 0.3], threshold=0.55)
    assert metrics == {"coverage": 0.5, "selective_exact": 1.0}
    assert calibration_error([1.0], [1.0]) == 0.0


def test_number_clash_and_ladder():
    from evaluation import run_ladder
    from main import DEMO_CASES
    from rules import decide
    req = Artifact("REQ-1", "requirement", "REQ-1",
                   "The system must reject payment when amount exceeds 9 days")
    items = parse_python(
        "pay.py",
        "def check_payment(value):\n"
        "    if value > 30: return reject('payment')\n    return accept('payment')\n")
    finding = decide(req, items, [])
    assert finding.axes["consistency"] == "contradicted"
    summary = run_ladder(DEMO_CASES)
    assert summary["oracle"]["recall_at_10"] == 1.0
    assert summary["bm25+kg+rerank"]["axis_exact_match"] >= summary["rules-only"]["axis_exact_match"]
