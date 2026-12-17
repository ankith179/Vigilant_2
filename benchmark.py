"""C01-C36 benchmark fixtures (see vigilant-rebuild/test-cases-36.md).

Each case is pass, partial or fail; partial is never counted as pass.
Cases needing capabilities the product does not have yet (test
execution, git ingest, multi-agent/LLM, dense retrieval) report
fail/not-run honestly instead of a fabricated score.
"""
from agents import (call_graph, expand_picks, investigate, pick_evidence,
                    retrieve, structural_links)
from diagnostics import check_python
from evaluation import prf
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
        _case("C02", "multi-file", check=lambda c: _multi_file()),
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
        _case("C05", "indirect code", check=lambda c: _indirect()),
        _case("C06", "missing implementation", code="# no code\n",
              decision="contradicted", links=set()),
        _case("C07", "direct test"),
        _case("C08", "indirect test", check=lambda c: _indirect_test()),
        _case("C09", "missing test",
              test="def test_smoke():\n    assert open_home() == 'ok'\n",
              decision="contradicted",
              links={("REQ-1", "check_invoice")}),
        _case("C10", "test-requirement",
              test='def test_invoice_limit():\n    """REQ-1."""\n'
                   "    assert check_invoice(10).status == 'rejected'\n"
                   "    assert check_invoice(9).status == 'accepted'\n"),
        _case("C11", "multiple requirement", check=lambda c: _multi_req()),
        _case("C12", "orphan test", code="# no code\n",
              decision="contradicted", links=set()),
        _case("C13", "requirement modification",
              code=CODE.replace("> 9", "> 12"),
              test=TEST.replace("(10)", "(13)").replace("(9)", "(12)"),
              decision="contradicted"),
        _case("C14", "source modification", code=CODE.replace("> 9", "> 30"),
              decision="contradicted"),
        _case("C15", "shared method", check=lambda c: _multi_req()),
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
        _case("C20", "similar code", check=lambda c: _similar()),
        _case("C21", "cross-artifact", check=lambda c: _multi_file()),
        _case("C22", "multi-hop KG", check=lambda c: _multi_hop()),
        _case("C23", "renamed method",
              code=CODE.replace("check_invoice", "screen_invoice_1_entry"),
              test=TEST.replace("check_invoice", "check_invoice_1"),
              decision="unresolved", links=set()),
        _case("C24", "stale graph edge", check=lambda c: _stale_edge()),
        _case("C25", "test failure", check=lambda c: (
            "fail", "no test execution runner in product (not-run)")),
        _case("C26", "runtime exception", check=lambda c: (
            "fail", "no runtime execution in product (not-run)")),
        _case("C27", "performance regression", check=lambda c: (
            "fail", "no performance tracking in product (not-run)")),
        _case("C28", "syntax/type", check=lambda c: _syntax_type()),
        _case("C29", "dependency", check=lambda c: _dependency()),
        _case("C30", "code quality/security", check=lambda c: _security()),
        _case("C31", "agent disagreement", check=lambda c: (
            "fail", "no multi-agent/LLM judge in product (not-run)")),
        _case("C32", "unsupported claim", req=vague, decision="unresolved",
              links=set()),
        _case("C33", "duplicate findings", check=lambda c: _duplicates(c)),
        _case("C34", "git commit detection", check=lambda c: (
            "fail", "no git ingest in product (not-run)")),
        _case("C35", "agent/tool failure", check=lambda c: _tool_failure()),
        _case("C36", "relationship invalidation",
              check=lambda c: _invalidation(c)),
    ]


def _multi_file():
    reqs = parse_requirements("req.md", REQ + "\n")
    code = parse_python("billing.py", CODE)
    tests = parse_python("tests/test_billing.py", TEST)
    findings, _ = investigate(reqs, code, tests)
    ok = findings[0].decision == "supported"
    return ("pass" if ok else "fail"), f"cross-file decision={findings[0].decision}"


def _indirect():
    code = parse_python("case.py",
                        "def main_invoice(v):\n    return check_invoice(v)\n"
                        + CODE)
    tests = parse_python("t.py", TEST.replace("check_invoice", "main_invoice"))
    graph = call_graph(code, tests)
    path = graph.path(tests[0].id, code[1].id)
    return ("pass" if path else "fail"), f"test->main->helper path={path}"


def _indirect_test():
    code = parse_python("case.py", CODE)
    tests = parse_python("t.py",
                         "def run_invoice(v):\n    return check_invoice(v)\n"
                         + TEST.replace("check_invoice", "run_invoice"))
    graph = call_graph(code + [t for t in tests if t.kind == "code"],
                       [t for t in tests if t.kind == "test"])
    # Wrapper is parsed as code-kind, so the call chain is visible in the
    # graph but decide() does not yet credit indirect criterion tests.
    found = bool(graph.edges)
    return ("partial" if found else "fail",
            "call chain in KG; indirect criterion test not credited by rules")


def _multi_req():
    reqs = parse_requirements(
        "req.md", REQ + "\nREQ-2 The system must reject invoice "
        "when amount exceeds 9 days for audit\n")
    code, tests = parse_python("case.py", CODE), parse_python("t.py", TEST)
    findings, _ = investigate(reqs, code, tests)
    ok = all(f.decision == "supported" for f in findings)
    return ("pass" if ok else "fail"), \
        f"decisions={[f.decision for f in findings]}"


def _retrieval(case):
    ranked = retrieve(case["req"], case["code"], case["tests"], mode="rerank")
    ok = ranked and ranked[0][0] == case["code"][0].id
    return ("pass" if ok else "fail"), f"top={ranked[0][0] if ranked else None}"


def _similar():
    code = parse_python("case.py", CODE +
                        "def check_login(value):\n"
                        "    if value > 9: return reject('login')\n"
                        "    return accept('login')\n")
    tests = parse_python("t.py", TEST)
    req = Artifact("REQ-1", "requirement", "REQ-1", REQ, "req.md", 1)
    ranked = retrieve(req, code, tests, mode="rerank")
    ok = ranked and "check_invoice" in ranked[0][0]
    return ("pass" if ok else "fail"), f"top={ranked[0][0] if ranked else None}"


def _multi_hop():
    graph = Graph()
    graph.add("REQ-1", "code:main", "implements")
    graph.add("code:main", "code:helper", "calls")
    graph.add("test:main", "code:main", "tests")
    found = graph.neighbours("REQ-1", hops=2)
    ok = "code:helper" in found and "test:main" in found
    return ("pass" if ok else "fail"), f"2-hop neighbours={found}"


def _stale_edge():
    graph = Graph()
    graph.add("REQ-1", "code:deleted", "implements")
    return "partial", "edge retained; no stale-marking/invalidation API yet"


def _syntax_type():
    _, problems = parse_file("x.py", "def broken(:\n")
    return ("partial" if problems else "fail",
            "syntax error recorded; no type checking")


def _dependency():
    items = parse_python("t.py", "import check_invoice\n" + TEST)
    found = any("imports check_invoice" in i.text for i in items)
    return ("partial" if found else "fail",
            "imports recorded in chunk header; no dependency graph edges")


def _security():
    problems = check_python("x.py", "def f():\n    return eval('1')\n")
    return ("pass" if problems else "fail"), f"diagnostics={problems}"


def _duplicates(case):
    findings, _ = investigate([case["req"], case["req"]],
                              case["code"], case["tests"])
    same = len(findings) == 2 and findings[0].decision == findings[1].decision
    return ("partial" if same else "fail",
            "duplicate findings identical but not deduplicated by product")


def _tool_failure():
    items, problems = parse_file("x.py", "def broken(:\n")
    ok = items == [] and bool(problems)
    return ("partial" if ok else "fail",
            "bad input recorded gracefully; no tool-failure recovery")


def _invalidation(case):
    renamed = _case("C36", "x",
                    code=CODE.replace("check_invoice", "screen_invoice_1_entry"),
                    test=TEST.replace("check_invoice", "check_invoice_1"))
    finding = decide(renamed["req"], renamed["code"], renamed["tests"])
    detected = finding.axes["trace"] == "contradicted"
    return ("partial" if detected else "fail"), \
        "renamed identity detected by rules; graph edge not invalidated"


def _predicted_links(case):
    ranked = retrieve(case["req"], case["code"], case["tests"], mode="rerank")
    names = {i.id: i.name for i in case["code"] + case["tests"]}
    names[case["req"].id] = case["req"].id
    return {(names.get(src, src), names.get(dst, dst))
            for src, dst, kind, conf, ev, status in structural_links(
                case["req"], case["code"], case["tests"], ranked)
            if status == "promoted"}


def _baseline_decisions(case):
    """Decision per baseline; dense/multi-agent are not-run, never scored."""
    req, code, tests = case["req"], case["code"], case["tests"]
    graph = call_graph(code, tests)
    out = {"rules-only": decide(req, [], [], evidence_given=False).decision}
    for name, mode in (("bm25", "bm25"), ("hybrid", "rerank")):
        ranked = retrieve(req, code, tests, graph, mode)
        picked_code, picked_tests = pick_evidence(ranked, code, tests)
        if name == "hybrid":
            picked_code, picked_tests = expand_picks(
                picked_code, picked_tests, graph, code, tests)
        out[name] = decide(req, picked_code, picked_tests,
                           known_code=code, known_tests=tests).decision
    out["graph"] = decide(req, code, tests, known_code=code,
                          known_tests=tests).decision
    return out


def run_benchmark():
    results, predicted_all, expected_all = [], [], []
    baseline_hits = {"rules-only": 0, "bm25": 0, "hybrid": 0, "graph": 0}
    for case in cases():
        status, note = case["check"](case) if case["check"] else _decision(case)
        results.append({"id": case["id"], "title": case["title"],
                        "status": status, "note": note})
        predicted = _predicted_links(case)
        predicted_all += [("link",) for _ in predicted & case["links"]]
        predicted_all += [("extra",) for _ in predicted - case["links"]]
        expected_all += [("link",) for _ in case["links"]]
        expected_all += [("none",) for _ in predicted - case["links"]]
        for name, decision in _baseline_decisions(case).items():
            baseline_hits[name] += decision == case["decision"]
    counts = {s: sum(1 for r in results if r["status"] == s)
              for s in ("pass", "partial", "fail")}
    links = prf([p[0] for p in predicted_all], [e[0] for e in expected_all],
                positive="link")
    return {"cases": results, "counts": counts, "links": links,
            "baselines": {name: hits / len(results)
                          for name, hits in baseline_hits.items()},
            "dense": "not-run", "multi_agent": "not-run"}


def format_benchmark(report):
    lines = [f"{r['id']} {r['status']:<7} {r['title']}: {r['note']}"
             for r in report["cases"]]
    counts, links = report["counts"], report["links"]
    lines.append(f"pass={counts['pass']} partial={counts['partial']} "
                 f"fail={counts['fail']} (partial is not pass)")
    lines.append(f"links precision={links['precision']:.3f} "
                 f"recall={links['recall']:.3f} f1={links['f1']:.3f}")
    lines.append("baseline decision match: " + " ".join(
        f"{k}={v:.3f}" for k, v in report["baselines"].items())
        + " dense=not-run multi-agent=not-run")
    return "\n".join(lines)
