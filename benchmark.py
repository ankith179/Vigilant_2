"""C01-C36 benchmark fixtures (see vigilant-rebuild/test-cases-36.md).

Each case is pass, partial or fail; partial is never counted as pass.
Cases needing capabilities the product does not have yet (test
execution, git ingest, multi-agent/LLM, dense retrieval) report
fail/not-run honestly instead of a fabricated score.
"""
from agents import (call_graph, dedupe_findings, expand_picks, investigate,
                    pick_evidence, reconcile, retrieve, structural_links)
from diagnostics import (check_performance, check_python, run_code,
                         run_tests, run_with_fallback)
from models import Finding
from graph import Graph
from models import Artifact
from parser import parse_file, parse_python, parse_requirements
from rules import decide

REQ = "REQ-1 The system must reject invoice when amount exceeds 9 days"
CODE = ("def check_invoice(value):\n"
        "    if value > 9: return reject('invoice')\n"
        "    return accept('invoice')\n")
TEST = ("def test_invoice_limit():\n"
        "    assert check_invoice(10).status == 'rejected'\n"
        "    assert check_invoice(9).status == 'accepted'\n")
LINKS = {("REQ-1", "check_invoice"), ("REQ-1", "test_invoice_limit"),
         ("test_invoice_limit", "check_invoice")}


def _case(cid, title, req=REQ, code=CODE, test=TEST, decision="supported",
          links=LINKS, check=None):
    items = parse_python("case.py", code) + parse_python("case_test.py", test)
    return {"id": cid, "title": title,
            "req": Artifact("REQ-1", "requirement", "REQ-1", req, "req.md", 1),
            "code": [i for i in items if i.kind == "code"],
            "tests": [i for i in items if i.kind == "test"],
            "decision": decision, "links": set(links), "check": check}


def _decision(case):
    finding = decide(case["req"], case["code"], case["tests"],
                     known_code=case["code"], known_tests=case["tests"])
    ok = finding.decision == case["decision"]
    return ("pass" if ok else "fail"), f"decision={finding.decision} {finding.reason}"


def cases():
    vague = "Make invoice handling fast and nice"
    pair = (REQ + ". REQ-1B: The system must always accept the invoice "
            "regardless of amount")
    return [
        _case("C01", "direct requirement"),
        _case("C02", "multi-file", check=lambda c: _multi_file(c)),
        _case("C03", "decomposition",
              req="REQ-1 The system must validate payment and record audit",
              code=("def handle_payment(x):\n    validate_payment(x)\n"
                    "    record_audit(x)\n    return True\n"),
              test="def test_payment():\n    assert handle_payment(1) is True\n",
              links={("REQ-1", "handle_payment"), ("REQ-1", "test_payment"),
                     ("test_payment", "handle_payment")}),
        _case("C04", "direct code",
              code='def check_invoice(value):\n    """REQ-1 rule."""\n'
                   "    if value > 9: return reject('invoice')\n"
                   "    return accept('invoice')\n"),
        _case("C05", "indirect code", check=lambda c: _indirect(c)),
        _case("C06", "missing implementation", code="# no code\n",
              decision="contradicted", links=set()),
        _case("C07", "direct test"),
        _case("C08", "indirect test", check=lambda c: _indirect_test(c)),
        _case("C09", "missing test",
              test="def test_smoke():\n    assert open_home() == 'ok'\n",
              decision="contradicted",
              links={("REQ-1", "check_invoice")}),
        _case("C10", "test-requirement",
              test='def test_invoice_limit():\n    """REQ-1."""\n'
                   "    assert check_invoice(10).status == 'rejected'\n"
                   "    assert check_invoice(9).status == 'accepted'\n"),
        _case("C11", "multiple requirement", check=lambda c: _multi_req(c)),
        _case("C12", "orphan test", code="# no code\n",
              decision="contradicted", links=set()),
        _case("C13", "requirement modification",
              code=CODE.replace("> 9", "> 12"),
              test=TEST.replace("(10)", "(13)").replace("(9)", "(12)"),
              decision="contradicted"),
        _case("C14", "source modification", code=CODE.replace("> 9", "> 30"),
              decision="contradicted"),
        _case("C15", "shared method", check=lambda c: _multi_req(c)),
        _case("C16", "req-code contradiction",
              code=("def check_invoice(value):\n"
                    "    if value < 9: return accept_fast('invoice')\n"
                    "    return accept('invoice')\n"),
              decision="contradicted"),
        _case("C17", "req-test contradiction",
              test=TEST.replace("(10)", "(13)").replace("(9)", "(12)"),
              decision="unresolved"),
        _case("C18", "three-artifact contradiction", req=pair,
              decision="contradicted"),
        _case("C19", "semantic retrieval", check=lambda c: _retrieval(c)),
        _case("C20", "similar code", check=lambda c: _similar(c)),
        _case("C21", "cross-artifact", check=lambda c: _multi_file(c)),
        _case("C22", "multi-hop KG", check=lambda c: _multi_hop(c)),
        _case("C23", "renamed method",
              code=CODE.replace("check_invoice", "screen_invoice_1_entry"),
              test=TEST.replace("check_invoice", "check_invoice_1"),
              decision="unresolved", links=set()),
        _case("C24", "stale graph edge", check=lambda c: _stale_edge(c)),
        _case("C25", "test failure", check=lambda c: _test_failure()),
        _case("C26", "runtime exception", check=lambda c: _runtime()),
        _case("C27", "performance regression", check=lambda c: _perf()),
        _case("C28", "syntax/type", check=lambda c: _syntax_type()),
        _case("C29", "dependency", check=lambda c: _dependency(c)),
        _case("C30", "code quality/security", check=lambda c: _security()),
        _case("C31", "agent disagreement", check=lambda c: _disagree()),
        _case("C32", "unsupported claim", req=vague, decision="unresolved",
              links=set()),
        _case("C33", "duplicate findings", check=lambda c: _duplicates(c)),
        _case("C34", "git commit detection", check=lambda c: _git_case()),
        _case("C35", "agent/tool failure", check=lambda c: _tool_failure()),
        _case("C36", "relationship invalidation",
              check=lambda c: _invalidation(c)),
    ]


def _multi_file(case=None):
    reqs = parse_requirements("req.md", REQ + "\n")
    code = parse_python("billing.py", CODE)
    tests = parse_python("tests/test_billing.py", TEST)
    findings, _ = investigate(reqs, code, tests,
                              use_kg=(case or {}).get("kg", True))
    ok = findings[0].decision == "supported"
    return ("pass" if ok else "fail"), f"cross-file decision={findings[0].decision}"


def _indirect(case=None):
    code = parse_python("case.py",
                        "def main_invoice(v):\n    return check_invoice(v)\n"
                        + CODE)
    tests = parse_python("t.py", TEST.replace("check_invoice", "main_invoice"))
    if not (case or {}).get("kg", True):
        return "fail", "KG off: no call-chain path"
    graph = call_graph(code, tests)
    path = graph.path(tests[0].id, code[1].id)
    return ("pass" if path else "fail"), f"test->main->helper path={path}"


def _indirect_test(case=None):
    code = parse_python("case.py", CODE)
    tests = parse_python("t.py",
                         "def run_invoice(v):\n    return check_invoice(v)\n"
                         + TEST.replace("check_invoice", "run_invoice"))
    graph = call_graph(code + [t for t in tests if t.kind == "code"],
                       [t for t in tests if t.kind == "test"])
    # Test -VERIFIES-> wrapper -CALLS-> code: indirect coverage path.
    test_id = [t for t in tests if t.kind == "test"][0].id
    path = graph.path(test_id, code[0].id)
    if not (case or {}).get("kg", True):
        return "partial", "KG off: indirect test path not credited"
    return ("pass" if len(path) == 3 else "fail",
            f"indirect VERIFIES/CALLS path={path}")


def _multi_req(case=None):
    reqs = parse_requirements(
        "req.md", REQ + "\nREQ-2 The system must reject invoice "
        "when amount exceeds 9 days for audit\n")
    code, tests = parse_python("case.py", CODE), parse_python("t.py", TEST)
    findings, _ = investigate(reqs, code, tests,
                              use_kg=(case or {}).get("kg", True))
    ok = all(f.decision == "supported" for f in findings)
    return ("pass" if ok else "fail"), \
        f"decisions={[f.decision for f in findings]}"


def _retrieval(case):
    ranked = retrieve(case["req"], case["code"], case["tests"],
                      mode="rerank" if case.get("kg", True) else "bm25+rerank")
    ok = ranked and ranked[0][0] == case["code"][0].id
    return ("pass" if ok else "fail"), f"top={ranked[0][0] if ranked else None}"


def _similar(case=None):
    code = parse_python("case.py", CODE +
                        "def check_login(value):\n"
                        "    if value > 9: return reject('login')\n"
                        "    return accept('login')\n")
    tests = parse_python("t.py", TEST)
    req = Artifact("REQ-1", "requirement", "REQ-1", REQ, "req.md", 1)
    ranked = retrieve(req, code, tests,
                      mode="rerank" if (case or {}).get("kg", True) else "bm25+rerank")
    ok = ranked and "check_invoice" in ranked[0][0]
    return ("pass" if ok else "fail"), f"top={ranked[0][0] if ranked else None}"


def _multi_hop(case=None):
    if not (case or {}).get("kg", True):
        return "fail", "KG off: no multi-hop path"
    graph = Graph()
    graph.add("code:main", "REQ-1", "IMPLEMENTS")
    graph.add("code:main", "code:helper", "CALLS")
    graph.add("test:main", "code:main", "VERIFIES")
    found = graph.neighbours("REQ-1", hops=2)
    ok = "code:helper" in found and "test:main" in found
    return ("pass" if ok else "fail"), f"2-hop neighbours={found}"


def _stale_edge(case=None):
    graph = Graph()
    graph.add("code:deleted", "REQ-1", "IMPLEMENTS")
    if not (case or {}).get("kg", True):
        return "partial", "KG off: stale edge not invalidated"
    count = graph.invalidate("code:deleted", reason="symbol deleted")
    gone = "code:deleted" not in graph.neighbours("REQ-1", hops=2)
    ok = count == 1 and gone and graph.edges[0].status == "stale"
    return ("pass" if ok else "fail"), f"invalidated={count} neighbours clean={gone}"


def _syntax_type():
    _, syntax = parse_file("x.py", "def broken(:\n")
    typed = check_python("x.py", "def add(x: int) -> int:\n    return 'no'\n")
    ok = bool(syntax) and any("type error" in p for p in typed)
    return ("pass" if ok else "fail",
            f"syntax={len(syntax)} type={typed}")


def _dependency(case=None):
    items = parse_python("t.py", "import check_invoice\n" + TEST)
    if not (case or {}).get("kg", True):
        found = any("imports check_invoice" in i.text for i in items)
        return ("partial" if found else "fail",
                "KG off: imports in header, no DEPENDS_ON edge")
    graph = call_graph([], items)
    deps = graph.active_edges("DEPENDS_ON")
    return ("pass" if deps else "fail"), f"DEPENDS_ON edges={len(deps)}"


def _security():
    problems = check_python("x.py", "def f():\n    return eval('1')\n")
    return ("pass" if problems else "fail"), f"diagnostics={problems}"


def _duplicates(case):
    findings, _ = investigate([case["req"], case["req"]],
                              case["code"], case["tests"],
                              use_kg=case.get("kg", True))
    ok = len(findings) == 1 and len(dedupe_findings(findings * 2)) == 1
    return ("pass" if ok else "fail",
            f"findings after dedupe={len(findings)} evidence kept")


def _tool_failure():
    items, problems = parse_file("x.py", "def broken(:\n")
    def broken_tool():
        raise RuntimeError("llm unavailable")
    recovered = run_with_fallback(broken_tool, lambda: "rules-only result")
    ok = items == [] and bool(problems) and \
        recovered["status"] == "recovered"
    return ("pass" if ok else "fail",
            f"fallback={recovered['status']} errors={recovered['errors']}")


def _invalidation(case):
    renamed = _case("C36", "x",
                    code=CODE.replace("check_invoice", "screen_invoice_1_entry"),
                    test=TEST.replace("check_invoice", "check_invoice_1"))
    finding = decide(renamed["req"], renamed["code"], renamed["tests"])
    detected = finding.axes["trace"] == "contradicted"
    if not case.get("kg", True):
        return ("partial" if detected else "fail"), \
            "KG off: renamed identity in rules; edge not invalidated"
    graph = Graph()
    graph.add("case.py:check_invoice", "REQ-1", "IMPLEMENTS")
    graph.add("case.py:test_invoice_limit", "case.py:check_invoice",
              "VERIFIES")
    stale = graph.mark_changed(["case.py:check_invoice"], "commit-2")
    drift = [f for f in graph.structural_findings()
             if f["kind"] == "stale_drift"]
    ok = detected and stale >= 1 and bool(drift)
    return ("pass" if ok else "fail"), \
        f"stale edges={stale} stale_drift={bool(drift)}"


def _test_failure():
    source = ("def check(v):\n    return v > 9\n"
              "def test_limit():\n    assert check(10) is False\n"
              "def test_ok():\n    assert check(10) is True\n")
    result = run_tests(source)
    failed = [t["name"] for t in result["tests"] if t["status"] == "fail"]
    ok = result["status"] == "fail" and failed == ["test_limit"]
    return ("pass" if ok else "fail",
            f"sandbox tests={result['tests']} failed={failed}")


def _runtime():
    result = run_code("def boom():\n    raise ValueError('bad invoice')\n"
                      "boom()\n")
    ok = result["status"] == "fail" and "ValueError" in result["output"] \
        and "case.py" in result["output"]
    return ("pass" if ok else "fail",
            "exception captured with traceback" if ok else result["output"])


def _perf():
    fast = run_code("print(sum(range(1000)))")
    slow = check_performance(
        "import time\ntime.sleep(0.3)\nprint('done')",
        baseline_seconds=max(fast["seconds"], 0.01), repeats=2)
    ok = slow["status"] == "regression"
    return ("pass" if ok else "fail",
            f"median={slow['median']}s baseline={slow['baseline']}s "
            f"limit={slow['limit']}s status={slow['status']}")


def _disagree():
    findings = [
        Finding("REQ-1", "supported", "code and test agree",
                ["case.py:1 check_invoice"], 0.9),
        Finding("REQ-1", "contradicted", "test looks stale",
                ["t.py:1 test_invoice_limit"], 0.4),
        Finding("REQ-1", "contradicted", "no evidence claim", [], 0.99),
    ]
    result = reconcile(findings)
    ok = result["decision"] == "supported" and result["conflict"] \
        and result["rejected"] == 1
    return ("pass" if ok else "fail",
            f"decision={result['decision']} conflict={result['conflict']} "
            f"rejected={result['rejected']} votes={result['votes']}")


def _git_case():
    import os
    import subprocess
    import tempfile
    from reader import detect_commit, head
    with tempfile.TemporaryDirectory(prefix="vigilant-git-") as folder:
        def git(*args):
            subprocess.run(["git", "-C", folder, *args], check=True,
                           capture_output=True, text=True)
        git("init", "-q")
        git("config", "user.email", "vigilant@example.invalid")
        git("config", "user.name", "Vigilant Test")
        path = os.path.join(folder, "case.py")
        open(path, "w").write("def check(v):\n    return v > 9\n")
        git("add", "case.py"); git("commit", "-qm", "first")
        known = head(folder)
        open(path, "w").write("def check(v):\n    return v > 12\n")
        git("add", "case.py"); git("commit", "-qm", "change limit")
        found = detect_commit(folder, known)
    ok = found["changed"] and [f["path"] for f in found["files"]] == ["case.py"]
    return ("pass" if ok else "fail",
            f"commit detected files={found['files']}")


def _predicted_links(case, use_kg=True):
    ranked = retrieve(case["req"], case["code"], case["tests"],
                      mode="rerank" if use_kg else "bm25+rerank")
    names = {i.id: i.name for i in case["code"] + case["tests"]}
    names[case["req"].id] = case["req"].id
    return {(names.get(src, src), names.get(dst, dst))
            for src, dst, kind, conf, ev, status, *_ in structural_links(
                case["req"], case["code"], case["tests"], ranked,
                use_kg=use_kg)
            if status == "promoted"}


def _baseline_decisions(case, use_kg=True):
    """Decision per baseline; dense/multi-agent are not-run, never scored."""
    req, code, tests = case["req"], case["code"], case["tests"]
    graph = call_graph(code, tests)
    out = {"rules-only": decide(req, [], [], evidence_given=False).decision}
    for name, mode in (("bm25", "bm25"),
                       ("hybrid", "rerank" if use_kg else "bm25+rerank")):
        ranked = retrieve(req, code, tests, graph, mode)
        picked_code, picked_tests = pick_evidence(ranked, code, tests)
        if name == "hybrid" and use_kg:
            picked_code, picked_tests = expand_picks(
                picked_code, picked_tests, graph, code, tests,
                ranked=ranked)
        out[name] = decide(req, picked_code, picked_tests,
                           known_code=code, known_tests=tests).decision
    out["graph"] = decide(req, code, tests, known_code=code,
                          known_tests=tests).decision
    return out


def run_benchmark(use_kg=True):
    results, tp, fp, fn = [], 0, 0, 0
    baseline_hits = {"rules-only": 0, "bm25": 0, "hybrid": 0, "graph": 0}
    for case in cases():
        case["kg"] = use_kg
        status, note = case["check"](case) if case["check"] else _decision(case)
        results.append({"id": case["id"], "title": case["title"],
                        "status": status, "note": note})
        predicted = _predicted_links(case, use_kg)
        tp += len(predicted & case["links"])
        fp += len(predicted - case["links"])
        fn += len(case["links"] - predicted)
        for name, decision in _baseline_decisions(case, use_kg).items():
            baseline_hits[name] += decision == case["decision"]
    counts = {s: sum(1 for r in results if r["status"] == s)
              for s in ("pass", "partial", "fail")}
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    links = {"precision": precision, "recall": recall,
             "f1": 2 * precision * recall / (precision + recall)
             if precision + recall else 0.0, "tp": tp, "fp": fp, "fn": fn}
    return {"kg": use_kg, "cases": results, "counts": counts, "links": links,
            "baselines": {name: hits / len(results)
                          for name, hits in baseline_hits.items()},
            "dense": "not-run", "multi_agent": "not-run"}


def format_benchmark(report):
    lines = [f"{r['id']} {r['status']:<7} {r['title']}: {r['note']}"
             for r in report["cases"]]
    counts, links = report["counts"], report["links"]
    lines.append(f"kg={'on' if report.get('kg', True) else 'off'} "
                 f"pass={counts['pass']} partial={counts['partial']} "
                 f"fail={counts['fail']} (partial is not pass)")
    lines.append(f"links precision={links['precision']:.3f} "
                 f"recall={links['recall']:.3f} f1={links['f1']:.3f}")
    lines.append("baseline decision match: " + " ".join(
        f"{k}={v:.3f}" for k, v in report["baselines"].items())
        + " dense=not-run multi-agent=not-run")
    return "\n".join(lines)


def run_ablation():
    """Matched KG on/off on identical C01-C36 fixtures."""
    return {"on": run_benchmark(use_kg=True),
            "off": run_benchmark(use_kg=False)}


def format_ablation(ablation):
    on, off = ablation["on"], ablation["off"]
    lines = [format_benchmark(on), format_benchmark(off)]
    lines.append(
        "kg delta pass {:+d} partial {:+d} fail {:+d} link-f1 {:+.3f}".format(
            on["counts"]["pass"] - off["counts"]["pass"],
            on["counts"]["partial"] - off["counts"]["partial"],
            on["counts"]["fail"] - off["counts"]["fail"],
            on["links"]["f1"] - off["links"]["f1"]))
    return "\n".join(lines)
