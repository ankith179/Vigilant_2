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


def test_manifest_wilson_and_metrics(tmp_path=None):
    import json, os, tempfile
    from evaluation import (build_manifest, check_cases, ndcg_at_k, prf,
                            verify_manifest, wilson_interval)
    # Hand-computed Wilson 95% intervals.
    low, high = wilson_interval(3, 5)
    assert abs(low - 0.231) < 0.002 and abs(high - 0.882) < 0.002
    low, high = wilson_interval(285, 300)
    assert abs(low - 0.919) < 0.002 and abs(high - 0.970) < 0.002
    assert ndcg_at_k(["a", "a", "b"], ["a", "b"], k=10) <= 1.0
    try:
        recall_at_k(["a"], ["a"], k=-1); assert False
    except ValueError:
        pass
    assert prf(["supported"], ["supported"])["f1"] == 1.0
    case = {"id": "c1", "split": "dev",
            "input_artifacts": {"requirement": "REQ-1 must reject x"},
            "provisional_decision": {"trace": "supported",
                "consistency": "supported", "test_obligation": "supported",
                "contract_authority": "supported"}}
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "cases.jsonl")
        open(path, "w").write(json.dumps(case) + "\n")
        manifest = build_manifest(path)
        assert verify_manifest(path, manifest)
        open(path, "a").write(" ")  # tamper one byte
        assert not verify_manifest(path, manifest)
    leaked = [case, dict(case, id="c2", split="test")]
    assert any("leaks" in issue for issue in check_cases(leaked))


def test_signed_polarity_and_req_id():
    from parser import mentions_req, parse_file
    from rules import contradicts
    assert not contradicts("must not include the fee",
                           "must exclude the fee")
    assert contradicts("must include the fee", "must exclude the fee")
    assert contradicts("shall refuse the invoice above 9 days",
                       "must always accept the invoice regardless")
    assert mentions_req("see REQ-001 done", "REQ-001")
    assert not mentions_req("see REQ-0010 done", "REQ-001")
    items, problems = parse_file("x.py", "def broken(:\n")
    assert items == [] and problems  # recorded, not a crash


def test_identity_deletion_and_import_only():
    from rules import decide
    req = Artifact("REQ-1", "requirement", "REQ-1",
                   "The system must reject invoice when amount exceeds 9 days")
    code = parse_python("pay.py",
        "def format_label(x):\n    return 'invoice label'\n")
    tests = parse_python("pay.py",
        "def test_limit():\n"
        "    assert check_invoice(10).status == 'rejected'\n"
        "    assert check_invoice(9).status == 'accepted'\n")
    finding = decide(req, code, tests)  # survivor does not mask deletion
    assert finding.axes["trace"] == "contradicted"
    assert finding.axes["test_obligation"] == "supported"
    code = parse_python("pay.py",
        "def check_invoice(value):\n"
        "    if value > 9: return reject('invoice')\n"
        "    return accept('invoice')\n")
    tests = parse_python("pay.py",
        "import check_invoice\n"
        "def test_imports(): assert check_invoice is not None\n")
    finding = decide(req, code, tests)  # import-only is not a criterion test
    assert finding.axes["test_obligation"] == "contradicted"
    assert finding.axes["consistency"] == "supported"


def test_stale_test_renamed_and_candidate_edges():
    from agents import structural_links
    from rules import decide
    req = Artifact("REQ-1", "requirement", "REQ-1",
                   "The system must reject invoice when amount exceeds 9 days")
    code = parse_python("pay.py",
        "def check_invoice(value):\n"
        "    if value > 9: return reject('invoice')\n"
        "    return accept('invoice')\n")
    tests = parse_python("pay.py",
        "def test_limit():\n"
        "    assert check_invoice(13).status == 'rejected'\n"
        "    assert check_invoice(12).status == 'accepted'\n")
    finding = decide(req, code, tests)
    assert finding.axes["consistency"] == "unresolved"  # stale test limit
    assert finding.axes["test_obligation"] == "unresolved"
    renamed = parse_python("pay.py",
        "def screen_invoice_1_entry(value):\n"
        "    if value > 9: return reject('invoice')\n"
        "    return accept('invoice')\n")
    tests = parse_python("pay.py",
        "def test_limit():\n"
        "    assert check_invoice_1(10).status == 'rejected'\n"
        "    assert check_invoice_1(9).status == 'accepted'\n")
    finding = decide(req, renamed, tests)
    assert finding.axes["trace"] == "contradicted"  # renamed identity
    edges = structural_links(req, code, tests, ranked=[(code[0].id, 5.0)])
    candidate = [e for e in edges if e[5] == "candidate"]
    assert candidate and candidate[0][2] == "candidate"
    graph = Graph()
    graph.add("REQ-1", code[0].id, "candidate", 0.4, "retrieval", "candidate")
    assert graph.expand([("REQ-1", 1.0)]) == [("REQ-1", 1.0)]


def test_alias_refactor_still_supported():
    from rules import decide
    req = Artifact("REQ-1", "requirement", "REQ-1",
                   "The system must reject invoice when amount exceeds 9 days")
    items = parse_python("pay.py",
        "def validate_invoice_rule(value):\n"
        "    if value > 9: return reject('invoice')\n"
        "    return accept('invoice')\n"
        "check_invoice = validate_invoice_rule\n"
        "def test_limit():\n"
        "    assert check_invoice(10).status == 'rejected'\n"
        "    assert check_invoice(9).status == 'accepted'\n")
    code = [i for i in items if i.kind == "code"]
    tests = [i for i in items if i.kind == "test"]
    assert decide(req, code, tests).decision == "supported"


def test_benchmark_36():
    from benchmark import run_benchmark
    report = run_benchmark()
    assert len(report["cases"]) == 36
    assert [c["id"] for c in report["cases"]] == \
        [f"C{i:02d}" for i in range(1, 37)]
    counts = report["counts"]
    assert counts["pass"] + counts["partial"] + counts["fail"] == 36
    assert counts["partial"] > 0 and counts["fail"] > 0  # honest gaps
    assert 0.0 <= report["links"]["f1"] <= 1.0
    assert report["dense"] == "not-run"
    assert report["multi_agent"] == "not-run"
    assert set(report["baselines"]) == {"rules-only", "bm25", "hybrid", "graph"}
