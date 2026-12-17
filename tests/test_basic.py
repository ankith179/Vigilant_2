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
