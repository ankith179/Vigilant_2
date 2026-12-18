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
    graph.add("REQ-1", "code:a", "implements")  # stored canonical
    graph.add("test:a", "code:a", "tests")
    assert graph.edges[0].kind == "IMPLEMENTS"
    assert graph.edges[0].source == "code:a"
    assert graph.path("test:a", "REQ-1") == ["test:a", "code:a", "REQ-1"]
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
    # No code left to verify: obligation unmet, contract authoritative.
    assert finding.axes["test_obligation"] == "contradicted"
    assert finding.axes["contract_authority"] == "supported"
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
    assert candidate and candidate[0][2] == "CANDIDATE"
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
    assert counts == {"pass": 36, "partial": 0, "fail": 0}
    assert counts["pass"] + counts["partial"] + counts["fail"] == 36
    assert 0.0 <= report["links"]["f1"] <= 1.0
    assert report["dense"] == "not-run"
    assert report["multi_agent"] == "not-run"
    assert set(report["baselines"]) == {"rules-only", "bm25", "hybrid", "graph"}


def test_typed_kg_provenance_and_stale():
    graph = Graph()
    graph.add_node("REQ-1", "Requirement")
    graph.add_node("clause:REQ-1:1", "Clause")
    graph.add("clause:REQ-1:1", "REQ-1", "DERIVED_FROM")
    graph.add("code:a", "REQ-1", "IMPLEMENTS", provenance="deterministic")
    graph.add("code:b", "REQ-1", "IMPLEMENTS", provenance="llm",
              status="candidate")
    assert graph.nodes["clause:REQ-1:1"].type == "Clause"
    assert graph.structural_findings()[0]["kind"] == "test_gap"
    graph.add("test:a", "code:a", "VERIFIES")
    graph.add("test:a", "code:a", "COVERS")
    assert graph.structural_findings() == []
    stale = graph.mark_changed(["code:a"], "commit-2")
    assert stale >= 2
    assert graph.nodes["commit-2"].type == "Commit"
    assert any(e.kind == "MODIFIED_IN" for e in graph.edges)
    assert any(f["kind"] == "stale_drift"
               for f in graph.structural_findings())
    assert "code:a" not in graph.neighbours("REQ-1", hops=1)
    try:
        graph.add("x", "y", "NOPE"); assert False
    except ValueError:
        pass
    try:
        graph.add("x", "y", "CALLS", provenance="magic"); assert False
    except ValueError:
        pass


def test_kg_ablation_benchmark():
    from benchmark import run_ablation
    ablation = run_ablation()
    on, off = ablation["on"], ablation["off"]
    assert on["counts"]["pass"] > off["counts"]["pass"]
    assert on["links"]["f1"] > off["links"]["f1"]
    assert on["links"]["tp"] == 93 and off["links"]["tp"] == 2


def test_runner_and_recovery():
    from diagnostics import run_code, run_tests, run_with_fallback
    result = run_tests("def test_bad():\n    assert 1 == 2\n")
    assert result["status"] == "fail"
    assert result["tests"] == [{"name": "test_bad", "status": "fail"}]
    boom = run_code("raise ValueError('x')")
    assert boom["status"] == "fail" and "ValueError" in boom["output"]
    net = run_code("import socket\nsocket.socket()")
    assert net["status"] == "fail" and "network disabled" in net["output"]
    slow = run_code("import time\ntime.sleep(2)", timeout=1)
    assert slow["status"] == "timeout"
    recovered = run_with_fallback(
        lambda: (_ for _ in ()).throw(RuntimeError("tool down")),
        lambda: "fallback")
    assert recovered["status"] == "recovered"
    assert recovered["value"] == "fallback"


def test_reconcile_and_dedupe():
    from agents import dedupe_findings, reconcile
    from models import Finding
    findings = [Finding("REQ-1", "supported", "agree", ["a.py:1"], 0.9),
                Finding("REQ-1", "contradicted", "stale", ["t.py:1"], 0.4),
                Finding("REQ-1", "contradicted", "claim", [], 0.99)]
    result = reconcile(findings)
    assert result["decision"] == "supported" and result["rejected"] == 1
    tied = reconcile(findings[:1] + [Finding(
        "REQ-1", "contradicted", "stale", ["t.py:1"], 0.85)])
    assert tied["decision"] == "unresolved" and tied["conflict"]
    assert len(dedupe_findings(findings[:1] * 3)) == 1


def test_git_reader(tmp_path=None):
    import os
    import subprocess
    import tempfile
    from reader import changed_files, commits, detect_commit, head
    with tempfile.TemporaryDirectory() as folder:
        def git(*args):
            subprocess.run(["git", "-C", folder, *args], check=True,
                           capture_output=True, text=True)
        git("init", "-q")
        git("config", "user.email", "vigilant@example.invalid")
        git("config", "user.name", "Vigilant Test")
        path = os.path.join(folder, "case.py")
        open(path, "w").write("x = 1\n")
        git("add", "case.py"); git("commit", "-qm", "first")
        known = head(folder)
        assert detect_commit(folder, known)["changed"] is False
        open(path, "w").write("x = 2\n")
        git("add", "case.py"); git("commit", "-qm", "second")
        found = detect_commit(folder, known)
        assert found["changed"] and found["files"][0]["path"] == "case.py"
        assert changed_files(folder, known)[0]["status"] == "M"
        assert commits(folder)[0]["subject"] == "second"


def test_heldout_cases_split_by_project():
    from heldout import DEV_PROJECTS, TEST_PROJECTS, build_cases
    cases = build_cases()
    assert len(cases) == 60
    assert not set(DEV_PROJECTS) & set(TEST_PROJECTS)
    for case in cases:
        assert case["project"] in (
            DEV_PROJECTS if case["split"] == "dev" else TEST_PROJECTS)
        assert case["reviewer1"] is None and case["adjudicated"] is None
    assert build_cases() == cases  # deterministic, frozen by hash


def test_plain_assertion_stub_and_contract():
    from models import Artifact
    from parser import chunk_python
    from rules import asserted_symbols, decide, is_stub

    def items(kind, text):
        parsed = chunk_python("case.py", text)
        for item in parsed:
            item.kind = kind
        return parsed

    req = Artifact(id="REQ-9", kind="requirement", name="REQ-9",
                   text="The system must compute the invoice total",
                   path="req.md", line=1)
    code = items("code", "def invoice_total(items):\n"
                         "    return sum(items)\n")
    plain = items("test", "def test_invoice_total():\n"
                          "    assert invoice_total is not None\n")
    assert asserted_symbols(plain[0]) == ["invoice_total"]
    smoke = items("test", "def test_smoke():\n    assert True\n")
    assert asserted_symbols(smoke[0]) == []
    finding = decide(req, code, plain, known_code=code, known_tests=plain)
    assert finding.decision == "supported", finding
    assert set(finding.axes.values()) == {"supported"}

    for body in ("return None", "pass", "...",
                 "raise NotImplementedError"):
        stub = items("code", f"def invoice_total(items):\n    {body}\n")
        assert is_stub(stub[0]), body
        finding = decide(req, stub, plain,
                         known_code=stub, known_tests=plain)
        assert finding.axes == {
            "trace": "supported", "consistency": "contradicted",
            "test_obligation": "supported",
            "contract_authority": "supported"}, (body, finding)
    assert not is_stub(code[0])

    # Missing code: contract stays authoritative, test cannot verify.
    finding = decide(req, [], plain, known_code=[], known_tests=plain)
    assert finding.axes == {
        "trace": "contradicted", "consistency": "contradicted",
        "test_obligation": "contradicted",
        "contract_authority": "supported"}, finding


def test_hybrid_retrieval_and_balance():
    from retrieval import balance_kinds, rerank, rrf, words
    assert words("prints formatting calendars") == [
        "print", "format", "calendar"]
    search = Search([("a.py:prmonth", "symbol prmonth print month"),
                     ("b.py:other", "symbol other unrelated words here")])
    assert search.hybrid("must print a month calendar")[0][0] \
        == "a.py:prmonth"
    assert search.dense("print month")[0][0] == "a.py:prmonth"
    fused = rrf([[("a", 1.0), ("b", 0.5)], [("b", 1.0), ("a", 0.5)]])
    assert {doc for doc, _ in fused} == {"a", "b"}
    ranked = [(f"c{i}", 10 - i) for i in range(5)] \
        + [(f"t{i}", 5 - i) for i in range(5)]
    kinds = {**{f"c{i}": "code" for i in range(5)},
             **{f"t{i}": "test" for i in range(5)}}
    balanced = balance_kinds(ranked, kinds)
    assert [doc for doc, _ in balanced[:4]] == ["c0", "t0", "c1", "t1"]
    # Acronym + compound substring: pdf, month inside prmonth.
    docs = {"x.py:pdf": "symbol pdf return value",
            "x.py:prmonth": "symbol prmonth return value",
            "x.py:zzz": "symbol zzz return value"}
    top = rerank("probability density function",
                 [(doc, 1.0) for doc in docs], docs)
    assert top[0][0] == "x.py:pdf"
    top = rerank("print a month calendar",
                 [(doc, 1.0) for doc in docs], docs)
    assert top[0][0] == "x.py:prmonth"


def test_reserve_merge_preserves_head():
    from agents import reserve_merge
    base = [(f"c{i}", 10.0 - i) for i in range(6)] \
        + [(f"t{i}", 4.0 - i) for i in range(6)]
    kinds = {**{f"c{i}": "code" for i in range(6)},
             **{f"t{i}": "test" for i in range(6)},
             "kg-code": "code", "kg-test": "test", "kg-code-2": "code"}
    counterparts = [("kg-code", 0.9), ("kg-code-2", 0.8),
                    ("kg-test", 0.7), ("c0", 0.6)]
    merged = reserve_merge(base, counterparts, kinds,
                           preserve=6, reserve=4)
    ids = [doc for doc, _ in merged]
    # Head verbatim, counterparts kind-balanced in reserved slots,
    # tail keeps original order, nothing duplicated or lost.
    assert ids[:6] == [f"c{i}" for i in range(6)]
    assert ids[6:10] == ["kg-test", "kg-code", "kg-code-2", "t0"]
    assert ids[10:] == [f"t{i}" for i in range(1, 6)]
    assert len(ids) == len(set(ids)) == 15


def test_agents_llm_evidence_human():
    import json
    from agents import AGENTS, AGENT_NAMES
    from llm import OllamaClient, validate_verdict
    assert len(AGENTS) == 11 and len(set(AGENT_NAMES)) == 11
    reqs = parse_requirements(
        "r.md", "REQ-001 The system must validate payment\n"
                "REQ-002 Make it nice\n")
    items = parse_python(
        "pay.py",
        "def handle_payment(x):\n    validate_payment(x)\n    return True\n\n"
        "def test_handle_payment():\n    assert handle_payment(1)\n")
    code = [i for i in items if i.kind == "code"]
    tests = [i for i in items if i.kind == "test"]
    findings, _ = investigate(reqs, code, tests)
    first = findings[0]
    assert first.human_level in ("L0", "L1")
    assert first.evidence_items[0].path == "r.md"
    assert first.notification["auto_edit"] is False
    assert "report" in first.agents_run
    assert findings[1].human_level == "L4"
    # Strict JSON judge with fake transport, no network.
    verdict = {"decision": "supported",
               "axes": {"trace": "supported", "consistency": "supported",
                        "test_obligation": "supported",
                        "contract_authority": "supported"},
               "confidence": 0.9, "evidence_ids": [code[0].id],
               "reason": "evidence agrees"}
    client = OllamaClient(transport=lambda payload: {
        "response": json.dumps(verdict)})
    assert client.model == "qwen3:8b"
    assert OllamaClient.gpu().model == "qwen3:14b"
    got = client.judge(reqs[0], code + tests)
    assert got["decision"] == "supported" and got["provenance"] == "llm"
    bad = OllamaClient(transport=lambda payload: {"response": "not json"})
    assert bad.judge(reqs[0], code)["decision"] == "unresolved"
    assert validate_verdict(verdict, {"other"}) is None
    # LLM only on unresolved, high confidence cited verdict adopted.
    findings, _ = investigate(reqs[1:], code, tests,
                              llm_client=client, use_llm=True)
    assert findings[0].llm["decision"] == "supported"


def test_web_page_upload_review():
    import base64
    import io
    import json
    import zipfile
    from app import analyze, application, page, review
    text = page()
    assert "Upload project zip" in text and "qwen3:14b" in text
    assert "L2" in text and "L3" in text and "L4" in text
    result = analyze({
        "requirement": "REQ-001 The system must validate payment",
        "code": "def handle_payment(x):\n    validate_payment(x)\n"
                "    return True",
        "test": "def test_handle_payment():\n    assert handle_payment(1)",
        "model": "qwen3:14b"})
    assert result["findings"][0]["decision"] == "supported"
    assert result["findings"][0]["evidence"]
    assert len(result["agents"]) == 11
    assert analyze({"model": "other"})["error"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("requirements.md",
                         "REQ-001 The system must validate payment")
        archive.writestr("pay.py",
                         "def handle_payment(x):\n"
                         "    validate_payment(x)\n    return True\n"
                         "def test_handle_payment():\n"
                         "    assert handle_payment(1)\n")
        archive.writestr(".env", "SECRET=never-read")
    zipped = analyze({"zip_base64": base64.b64encode(
        buffer.getvalue()).decode(), "model": "qwen3:8b"})
    assert zipped["files_read"] == 2
    assert review({"id": "REQ-001", "action": "approved"})["action"] \
        == "approved"
    status = []
    body = b"".join(application(
        {"PATH_INFO": "/", "REQUEST_METHOD": "GET"},
        lambda code, headers: status.append(code)))
    assert status == ["200 OK"] and b"Vigilant" in body


def test_workflow_and_indexer():
    import workflow
    from reader import index
    # LangGraph when installed, identical sequential nodes otherwise.
    graph = workflow.build_graph()
    assert graph is None or hasattr(graph, "invoke")
    reqs = parse_requirements(
        "req.md", "REQ-1 The system must reject invoice "
                  "when amount exceeds 100")
    code = parse_python(
        "case.py", "def check_invoice(v):\n"
                   "    if v > 100: return reject(v)\n"
                   "    return accept(v)\n")
    tests = parse_python(
        "t.py", "def test_invoice():\n"
                "    assert check_invoice(101) == 'rejected'\n")
    findings, _ = investigate(reqs, code, tests)
    assert findings[0].decision == "supported"
    assert findings[0].notification["agents"][-1] == "report"
    rows = index(".")
    assert any(row["path"] == "agents.py" and "investigate"
               in row["symbols"] for row in rows)
    assert all(len(row["hash"]) == 16 for row in rows)


def test_tuned_defaults():
    from agents import pick_evidence
    from retrieval import DENSE_WEIGHT, cached_search
    assert DENSE_WEIGHT == 0.05
    docs = [("a.py:f", "symbol f kind code\ndocstring fill text\n"
                       "def f():\n    return fill(text)"),
            ("b.py:g", "symbol g kind code\ndef g():\n    return 1")]
    assert cached_search(docs) is cached_search(docs)
    code = parse_python("a.py", "def f():\n    return 1\n")
    picked, _ = pick_evidence([(code[0].id, 0.001)], code, [])
    assert picked == code  # floor 0.0 keeps top pick, rules decide


def test_trivial_baselines_and_extra_dev():
    from evaluation import RUNGS, run_ladder
    from heldout import build_extra
    assert "random" in RUNGS and "filename" in RUNGS
    cases = build_extra(limit=6)
    assert {c["scenario"] for c in cases} == {
        "no-link", "stale-limit", "conflicting"}
    summary = run_ladder(cases)
    assert summary["bm25+kg+rerank"]["n"] == 6


def _stack_overview(files, project):
    from agents import call_graph
    from documents import DocumentStore
    from parser import parse_source
    items = []
    for path, text in files:
        items += parse_source(path, text)
    code = [i for i in items if i.kind == "code"]
    tests = [i for i in items if i.kind == "test"]
    store = DocumentStore()
    overview = store.put_project(project, items, call_graph(code, tests))
    return store, overview


def _assert_full_stack(store, overview, project):
    layers = overview["counts"]["by_layer"]
    for layer in ("frontend", "api", "backend", "data", "test"):
        assert layers.get(layer, 0) >= 1, (project, layers)
    chains = [c for c in overview["chains"]
              if c["kind"] == "frontend_api_backend"]
    assert chains and chains[0]["layers"][:4] == [
        "frontend", "api", "backend", "data"], chains
    assert any(c["kind"] == "test_coverage" for c in overview["chains"])
    assert overview["er_mermaid"].startswith("erDiagram")
    assert "Relations:" in overview["er_text"]
    api = store.find_entities(project, layer="api")
    assert api
    impacted = store.impact(project, api[0]["id"])
    assert any("UserList" in item for item in impacted), impacted


def test_document_store_and_er(tmp_path=None):
    import json, os, tempfile
    from documents import DocumentStore
    from graph import Graph
    graph = Graph()
    graph.add("REQ-1", "code:a", "implements")
    graph.add("test:a", "code:a", "tests")
    reqs = parse_requirements("r.md", "REQ-1 The system must validate\n")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "documents.json")
        store = DocumentStore(path)
        overview = store.put_project("demo", reqs, graph)
        assert os.path.exists(path)
        assert json.load(open(path))["projects"]["demo"]["counts"][
            "entities"] == overview["counts"]["entities"]
        reopened = DocumentStore(path)
        assert reopened.list_projects() == ["demo"]
        assert reopened.find_entities("demo", layer="requirement")
        assert reopened.relations_for("demo", "REQ-1")
        assert "code:a" in reopened.impact("demo", "REQ-1")
    assert "not Neo4j" in overview["store"]
    assert "REQUIREMENT" in overview["er_mermaid"]
    assert "IMPLEMENTS" in overview["er_text"]


def test_mern_stack_overview_and_impact():
    files = [
        ("client/src/components/UserList.jsx",
         "export function UserList() {\n"
         "  fetch('/api/users').then(r => r.json());\n"
         "  return null;\n}\n"),
        ("server/routes/userRoutes.js",
         "const router = require('express').Router();\n"
         "const { getUsers } = require('../services/userService');\n"
         "router.get('/api/users', async (req, res) => "
         "{ res.json(await getUsers()); });\n"),
        ("server/services/userService.js",
         "const User = require('../models/User');\n"
         "async function getUsers() { return User.find(); }\n"),
        ("server/models/User.js",
         "const mongoose = require('mongoose');\n"
         "const userSchema = new mongoose.Schema({ name: String });\n"
         "const User = mongoose.model('User', userSchema);\n"),
        ("server/userService.test.js",
         "const { getUsers } = require('./services/userService');\n"
         "describe('getUsers', () => {\n"
         "  it('returns users', async () => "
         "{ expect(await getUsers()).toBeDefined(); });\n});\n"),
    ]
    store, overview = _stack_overview(files, "mern")
    _assert_full_stack(store, overview, "mern")


def test_java_spring_stack_overview_and_impact():
    files = [
        ("frontend/src/UserList.jsx",
         "export function UserList() {\n"
         "  fetch('/api/users').then(r => r.json());\n"
         "  return null;\n}\n"),
        ("src/main/java/app/UserController.java",
         "package app;\n@RestController\n"
         "@RequestMapping(\"/api/users\")\n"
         "public class UserController {\n"
         "    private final UserService service;\n"
         "    @GetMapping\n"
         "    public java.util.List<User> getUsers() "
         "{ return service.listUsers(); }\n}\n"),
        ("src/main/java/app/UserService.java",
         "package app;\n@Service\npublic class UserService {\n"
         "    private final UserRepository repository;\n"
         "    public java.util.List<User> listUsers() "
         "{ return repository.findAll(); }\n}\n"),
        ("src/main/java/app/UserRepository.java",
         "package app;\npublic interface UserRepository extends "
         "JpaRepository<User, Long> {\n}\n"),
        ("src/main/java/app/User.java",
         "package app;\n@Entity\npublic class User {\n"
         "    private String name;\n"
         "    public String getName() { return name; }\n}\n"),
        ("src/test/java/app/UserServiceTest.java",
         "package app;\npublic class UserServiceTest {\n"
         "    @Test\n    public void testListUsers() "
         "{ UserService service = null; }\n}\n"),
    ]
    store, overview = _stack_overview(files, "java-spring")
    _assert_full_stack(store, overview, "java-spring")


def test_aspnet_stack_overview_and_impact():
    files = [
        ("ClientApp/src/UserList.tsx",
         "export function UserList() {\n"
         "  fetch('/api/users').then(r => r.json());\n"
         "  return null;\n}\n"),
        ("Controllers/UsersController.cs",
         "using Microsoft.AspNetCore.Mvc;\n[ApiController]\n"
         "[Route(\"api/users\")]\n"
         "public class UsersController : ControllerBase\n{\n"
         "    private readonly UserService _service;\n"
         "    [HttpGet]\n"
         "    public IActionResult GetUsers() "
         "{ return Ok(_service.ListUsers()); }\n}\n"),
        ("Services/UserService.cs",
         "public class UserService\n{\n"
         "    private readonly AppDbContext _db;\n"
         "    public object ListUsers() { return _db.Users; }\n}\n"),
        ("Data/AppDbContext.cs",
         "using Microsoft.EntityFrameworkCore;\n"
         "public class AppDbContext : DbContext\n{\n"
         "    public DbSet<User> Users { get; set; }\n}\n"
         "public class User\n{\n"
         "    public string Name { get; set; }\n}\n"),
        ("Tests/UserServiceTests.cs",
         "using Xunit;\npublic class UserServiceTests\n{\n"
         "    [Fact]\n"
         "    public void ListUsersWorks() "
         "{ var service = new UserService(null); }\n}\n"),
    ]
    store, overview = _stack_overview(files, "aspnet")
    _assert_full_stack(store, overview, "aspnet")


def test_app_analyze_includes_overview():
    from app import analyze
    result = analyze({
        "requirement": "REQ-001 The system must list users",
        "code": "", "test": "",
        "files": [
            {"name": "client/UserList.jsx",
             "text": "export function UserList() {\n"
                     "  fetch('/api/users');\n  return null;\n}\n"},
            {"name": "server/userRoutes.js",
             "text": "const router = require('express').Router();\n"
                     "router.get('/api/users', (req, res) => "
                     "res.json([]));\n"},
        ]})
    assert "error" not in result, result
    overview = result["overview"]
    assert overview["counts"]["by_layer"].get("frontend", 0) >= 1
    assert overview["counts"]["by_layer"].get("api", 0) >= 1
    assert overview["er_mermaid"].startswith("erDiagram")


def test_vector_store_memory_and_fallback():
    from adapters import MemoryVectorStore, open_vector_store
    store, status = open_vector_store("memory")
    assert isinstance(store, MemoryVectorStore)
    assert status["available"] and not status.get("fallback")
    store.add("a", "validate payment", {0: 1.0, 2: 0.5},
              {"kind": "code"})
    store.add("b", "login user", [0.0, 1.0, 0.0])
    hits = store.search([1.0, 0.0, 0.4], limit=2)
    assert hits[0]["id"] == "a" and hits[0]["score"] > hits[1]["score"]
    assert store.count() == 2
    # Unknown/missing optional backends fall back, never raise.
    for backend in ("chroma", "faiss", "bogus-backend"):
        fallback, info = open_vector_store(backend)
        if info["backend"] == "memory":
            assert info["fallback"] and info["requested"] == backend
            assert info["reason"]
            fallback.add("x", "text", [1.0, 0.0])
            assert fallback.search([1.0, 0.0])[0]["id"] == "x"
        else:  # package installed in this environment: must work
            assert info["backend"] == backend and info["available"]
            fallback.add("x", "text", [1.0, 0.0])
            assert fallback.search([1.0, 0.0])[0]["id"] == "x"


def test_cypher_export_and_neo4j_fallback():
    from adapters import Neo4jAdapter, cypher_export, store_status, \
        sync_graph
    from documents import DocumentStore, build_overview
    from graph import Graph
    graph = Graph()
    graph.add("REQ-1", "code:a", "implements")
    graph.add("test:a", "code:a", "tests")
    reqs = parse_requirements(
        "r.md", "REQ-1 The system must validate O'Brien\n")
    overview = build_overview(reqs, graph, project="demo")
    cypher = cypher_export(overview)
    assert "CREATE CONSTRAINT vigilant_entity_id" in cypher
    assert "MERGE (n:Entity:Requirement {id: 'REQ-1'})" in cypher
    assert "-[r:IMPLEMENTS]->" in cypher
    assert "O\\'Brien" in cypher or "validate" in cypher
    assert cypher == cypher_export(overview)  # deterministic
    # No server/driver here: honest unavailable + JSON fallback,
    # relational SQLite untouched and still usable.
    adapter = Neo4jAdapter(uri="bolt://127.0.0.1:1", timeout=0.5)
    status = adapter.status()
    assert status["available"] is False and status["reason"]
    assert "password" not in str(status).lower()
    documents = DocumentStore()
    result = sync_graph(overview, document_store=documents,
                        neo4j=adapter)
    assert result["backend"] == "fallback"
    assert documents.get_project("demo")["counts"]["entities"] == \
        overview["counts"]["entities"]
    sqlite = Store()
    sqlite.add_artifact(Artifact("REQ-1", "requirement", "REQ-1"))
    assert sqlite.artifacts("requirement")[0].id == "REQ-1"
    stores = store_status()
    assert stores["relational"]["available"]
    assert stores["non_relational"]["available"]
    assert stores["vector"]["available"]
    assert "available" in stores["neo4j"]


def test_reverse_engineering_and_exports():
    import json, os, tempfile
    import xml.etree.ElementTree as ET
    from reverse import analyze_project, neighbours, report_markdown, \
        shortest_path, to_dot, to_graphml, to_html, to_json, \
        to_mermaid, write_outputs
    files = {
        "client/UserList.jsx":
            "export function UserList() { fetch('/api/users'); "
            "return null; }\n",
        "server/routes.js":
            "const router = require('express').Router();\n"
            "router.get('/api/users', (req, res) => res.json([]));\n",
        "server/service.py":
            "def list_users():\n    return fetch_users()\n"
            "def fetch_users():\n    return []\n",
        "server/test_service.py":
            "from service import list_users\n"
            "def test_list_users():\n    assert list_users() == []\n",
        "db/schema.sql":
            "CREATE TABLE users (id INT PRIMARY KEY, name TEXT);\n",
        "requirements.md": "REQ-001 The system must list users\n",
        ".env": "SECRET=should-not-be-read\n",
        "a.py": "def alpha():\n    return beta()\n"
                "def beta():\n    return alpha()\n",
    }
    with tempfile.TemporaryDirectory() as folder:
        for rel, text in files.items():
            path = os.path.join(folder, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as handle:
                handle.write(text)
        analysis = analyze_project(folder, project="fixture")
        arch = analysis["architecture"]
        assert analysis["stats"]["skipped_secret"] == 1
        assert "should-not-be-read" not in to_json(analysis)
        assert arch["layers"].get("frontend", 0) >= 1
        assert arch["layers"].get("api", 0) >= 1
        assert any(r["route"] == "/api/users"
                   for r in arch["api_surface"])
        assert any(r["route"] == "/api/users"
                   for r in arch["api_calls"])
        assert any("users" in item for item in arch["data_model"])
        assert arch["god_nodes"] and arch["communities"]
        assert arch["provenance"].get("extracted", 0) >= 1
        assert arch["cycles"], "alpha<->beta cycle must be found"
        assert neighbours(analysis, "a.py:alpha")
        assert shortest_path(analysis, "a.py:alpha", "a.py:beta")
        assert to_mermaid(analysis).startswith("flowchart LR")
        assert "subgraph frontend" in to_mermaid(analysis)
        assert to_dot(analysis).startswith('digraph "fixture"')
        ET.fromstring(to_graphml(analysis))  # valid XML
        graph = json.loads(to_json(analysis))
        assert graph["nodes"] and graph["edges"]
        assert graph["architecture"]["api_surface"]
        page = to_html(analysis)
        assert "<svg" in page and "search nodes" in page
        assert "http://" not in page and "https://" not in page
        report = report_markdown(analysis)
        assert "Architecture report: fixture" in report
        assert "God nodes" in report and "Communities" in report
        outdir = os.path.join(folder, "graph-out")
        paths = write_outputs(analysis, outdir)
        assert set(paths) == {"graph.json", "graph.mmd", "graph.dot",
                              "graph.graphml", "graph.html",
                              "report.md"}
        assert all(os.path.getsize(p) > 0 for p in paths.values())
