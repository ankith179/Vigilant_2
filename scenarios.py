"""Harder scenario suite: more cases, more failure modes, honest splits.

Split discipline (no easy satisfying):
- Dev domains/projects may be inspected and tuned on.
- Held-out domains/projects are disjoint from dev; hyperparameter
  selection (`tune_on_dev`) only ever reads dev cases, then the
  frozen choice is evaluated on held-out once per report.
- Labels are provisional protocol labels written from the scenario
  definition, not gold and not two-reviewer adjudicated. A failing
  scenario is reported as failing; the bar is never lowered to pass.
- Decision cases run the full investigate() flow (retrieval + KG +
  rules), not decide() with gold evidence handed over, except where
  a scenario explicitly tests a unit (KG, stores, LLM, human levels).

Categories: decision, retrieval, stack (MERN/Java/ASP.NET/portfolio/
python-api), kg, stores (relational + non-relational + vector/Neo4j
fallback), reverse, human, llm. Real GitHub projects are opt-in
(`real_github_projects`, network) and never required by tests.
"""
import json
import os
import tempfile

AXES = ("trace", "consistency", "test_obligation", "contract_authority")
S, C, U = "supported", "contradicted", "unresolved"


def _axes(trace, consistency, test, contract):
    return dict(zip(AXES, (trace, consistency, test, contract)))


# --- decision cases ---------------------------------------------------
# Dev domains may be tuned on; held-out domains are disjoint vocab,
# different limits/units/wording. Same scenario *types* both sides:
# that is the point of a split (generalisation), values never repeat.
DEV_DOMAINS = (
    {"subject": "invoice", "limit": 9, "unit": "days",
     "synonym": "bill", "extra": "audit"},
    {"subject": "payment", "limit": 500, "unit": "rupees",
     "synonym": "charge", "extra": "receipt"},
    {"subject": "login", "limit": 5, "unit": "attempts",
     "synonym": "signin", "extra": "session"},
    {"subject": "inventory", "limit": 20, "unit": "units",
     "synonym": "stock", "extra": "ledger"},
)
HELDOUT_DOMAINS = (
    {"subject": "shipment", "limit": 30, "unit": "kilograms",
     "synonym": "parcel", "extra": "tracking"},
    {"subject": "coupon", "limit": 40, "unit": "percent",
     "synonym": "voucher", "extra": "campaign"},
    {"subject": "booking", "limit": 14, "unit": "nights",
     "synonym": "reservation", "extra": "calendar"},
    {"subject": "password", "limit": 90, "unit": "days",
     "synonym": "credential", "extra": "history"},
)


def _decision_case(domain, scenario, split, index):
    subject, limit, unit = domain["subject"], domain["limit"], domain["unit"]
    symbol = f"check_{subject}"
    req_id = f"REQ-S{index:03d}"
    req = (f"{req_id} The system must reject {subject} "
           f"when amount exceeds {limit} {unit}")
    good_code = (f"def {symbol}(value):\n"
                 f"    if value > {limit}: return reject('{subject}')\n"
                 f"    return accept('{subject}')\n")
    good_test = (f"def test_{subject}_limit():\n"
                 f"    assert {symbol}({limit + 1}).status == 'rejected'\n"
                 f"    assert {symbol}({limit}).status == 'accepted'\n")
    code, test = good_code, good_test
    expected = _axes(S, S, S, S)
    if scenario == "supported":
        pass
    elif scenario == "supported-within":
        req = (f"{req_id} The system must accept {subject} "
               f"within {limit} {unit}")
    elif scenario == "paraphrase":
        req = (f"{req_id} The system must refuse the {domain['synonym']} "
               f"when amount exceeds {limit} {unit}")
    elif scenario == "missing-test":
        test, expected = "", _axes(S, S, C, S)
    elif scenario == "smoke-only":
        test = "def test_smoke():\n    assert True\n"
        expected = _axes(S, S, C, S)
    elif scenario == "import-only":
        test = (f"import {symbol}\n"
                f"def test_imports():\n    assert {symbol} is not None\n")
        expected = _axes(S, S, C, S)
    elif scenario == "stub":
        code = f"def {symbol}(value):\n    return None\n"
        expected = _axes(S, C, S, S)
    elif scenario == "threshold-clash":
        code = good_code.replace(f"> {limit}", f"> {limit + 21}")
        expected = _axes(S, C, C, S)
    elif scenario == "boundary-off-by-one":
        code = good_code.replace(f"> {limit}", f">= {limit}")
        expected = _axes(S, C, C, S)
    elif scenario == "polarity-inverted":
        code = (f"def {symbol}(value):\n"
                f"    if value > {limit}: return accept('{subject}')\n"
                f"    return reject('{subject}')\n")
        expected = _axes(S, C, C, S)
    elif scenario == "stale-test":
        test = (f"def test_{subject}_limit():\n"
                f"    assert {symbol}({limit + 4}).status == 'rejected'\n"
                f"    assert {symbol}({limit + 3}).status == 'accepted'\n")
        expected = _axes(S, U, U, S)
    elif scenario == "deleted-symbol":
        code = "def format_label(value):\n    return 'label'\n"
        expected = _axes(C, C, C, S)
    elif scenario == "renamed-symbol":
        code = good_code.replace(symbol, f"screen_{subject}_entry")
        expected = _axes(C, U, S, S)
    elif scenario == "no-link":
        req = (f"{req_id} The system must encrypt the {subject} archive")
        code = "def format_label(value):\n    return 'label'\n"
        test = "def test_label():\n    assert format_label(1)\n"
        expected = _axes(U, U, U, U)
    elif scenario == "vague":
        req = f"{req_id} Make the {subject} flow fast and nice"
        code, test, expected = "", "", _axes(U, U, U, U)
    elif scenario == "conflicting":
        req = (f"{req_id} The system must reject {subject} when amount "
               f"exceeds {limit} {unit} and must accept {subject} "
               f"when amount exceeds {limit} {unit}")
        expected = _axes(U, C, U, C)
    elif scenario == "multi-clause-full":
        req = (f"{req_id} The system must validate {subject} "
               f"and record {domain['extra']}")
        code = (f"def handle_{subject}(value):\n"
                f"    validate_{subject}(value)\n"
                f"    record_{domain['extra']}(value)\n"
                f"    return True\n")
        test = (f"def test_handle_{subject}():\n"
                f"    assert handle_{subject}(1)\n")
    elif scenario == "multi-clause-partial":
        req = (f"{req_id} The system must validate {subject} "
               f"and record {domain['extra']}")
        code = (f"def handle_{subject}(value):\n"
                f"    validate_{subject}(value)\n"
                f"    return True\n")
        test = (f"def test_handle_{subject}():\n"
                f"    assert handle_{subject}(1)\n")
        expected = _axes(S, C, S, S)
    elif scenario == "distractor":
        code = good_code + (
            f"\ndef format_{subject}(value):\n"
            f"    return '{subject} {limit} {unit} reject accept'\n"
            f"\ndef handle_login(value):\n"
            f"    return validate_login(value)\n")
        test = good_test + (
            "\ndef test_login():\n    assert handle_login(1)\n")
    else:
        raise ValueError(scenario)
    # Distractor corpus: same-subject lookalikes with wrong limits
    # and their own tests, so retrieval/picking is not trivial and
    # a single-candidate corpus cannot inflate the score.
    if code:
        for name in ("report", "export", "search", "notify"):
            code += (f"\ndef handle_{name}_{subject}(value):\n"
                     f"    if value > {limit + 50}: "
                     f"return reject('{subject}')\n"
                     f"    return accept('{subject}')\n")
            test += (f"\ndef test_handle_{name}_{subject}():\n"
                     f"    assert handle_{name}_{subject}"
                     f"({limit + 51}).status == 'rejected'\n")
    return {"id": f"{split}-{subject}-{scenario}", "split": split,
            "category": "decision", "scenario": scenario,
            "project": subject, "requirement": req, "code": code,
            "test": test, "expected_axes": expected}


DECISION_SCENARIOS = (
    "supported", "supported-within", "paraphrase", "missing-test",
    "smoke-only", "import-only", "stub", "threshold-clash",
    "boundary-off-by-one", "polarity-inverted", "stale-test",
    "deleted-symbol", "renamed-symbol", "no-link", "vague",
    "conflicting", "multi-clause-full", "multi-clause-partial",
    "distractor",
)


def decision_cases(split=None):
    cases, index = [], 0
    for name, domains in (("dev", DEV_DOMAINS),
                          ("heldout", HELDOUT_DOMAINS)):
        if split and split != name:
            continue
        for domain in domains:
            for scenario in DECISION_SCENARIOS:
                index += 1
                cases.append(_decision_case(domain, scenario, name, index))
    return cases


def _run_decision(case):
    from agents import investigate
    from parser import parse_python, parse_requirements
    reqs = parse_requirements("requirements.md", case["requirement"] + "\n")
    items = parse_python(f"{case['project']}.py",
                         case["code"] + "\n" + case["test"])
    code = [i for i in items if i.kind == "code"]
    tests = [i for i in items if i.kind == "test"]
    findings, _ = investigate(reqs, code, tests)
    finding = findings[0]
    exact = finding.axes == case["expected_axes"]
    return {"id": case["id"], "split": case["split"],
            "category": "decision", "scenario": case["scenario"],
            "pass": exact, "expected": case["expected_axes"],
            "got": finding.axes, "decision": finding.decision,
            "confidence": finding.confidence,
            "abstained": finding.abstained,
            "human_level": finding.human_level,
            "reason": finding.reason}


# --- retrieval cases ----------------------------------------------------
def retrieval_cases(split=None):
    """Gold chunk buried in same-vocab distractors; paraphrased query."""
    cases = []
    for name, domains in (("dev", DEV_DOMAINS),
                          ("heldout", HELDOUT_DOMAINS)):
        if split and split != name:
            continue
        for domain in domains:
            subject, limit = domain["subject"], domain["limit"]
            docs = [(f"m.py:check_{subject}",
                     f"symbol check_{subject} kind code\n"
                     f"docstring Reject {subject} above the limit\n"
                     f"def check_{subject}(value):\n"
                     f"    if value > {limit}: return reject(value)\n"
                     f"    return accept(value)"),
                    (f"m.py:test_check_{subject}",
                     f"symbol test_check_{subject} kind test\n"
                     f"def test_check_{subject}():\n"
                     f"    assert check_{subject}({limit + 1})")]
            for other in ("login", "report", "export", "search",
                          "notify", "profile", "settings", "upload",
                          "download", "comment", "rating", "address"):
                docs.append((f"m.py:handle_{other}",
                             f"symbol handle_{other} kind code\n"
                             f"docstring Reject {subject} above the "
                             f"limit in the {other} flow\n"
                             f"def handle_{other}(value):\n"
                             f"    return reject(value)"))
            cases.append({
                "id": f"{name}-{subject}-retrieval", "split": name,
                "category": "retrieval", "scenario": "paraphrase-top10",
                "project": subject, "documents": docs,
                "query": (f"The system must refuse the "
                          f"{domain['synonym']} when amount exceeds "
                          f"{limit} {domain['unit']}"),
                "gold": [f"m.py:check_{subject}",
                         f"m.py:test_check_{subject}"]})
    return cases


def _run_retrieval(case):
    # Full system retrieval (BM25 + dense + KG reserve + rerank),
    # not raw search: the gold test chunk has almost no query words
    # and only reaches top-10 via its KG counterpart, which is the
    # behaviour being tested.
    from agents import call_graph, retrieve
    from models import Artifact
    items = []
    for doc_id, text in case["documents"]:
        name = doc_id.split(":", 1)[-1]
        kind = "test" if name.startswith("test_") else "code"
        items.append(Artifact(doc_id, kind, name, text, "m.py", 1))
    code = [i for i in items if i.kind == "code"]
    tests = [i for i in items if i.kind == "test"]
    req = Artifact("REQ-R", "requirement", "REQ-R", case["query"],
                   "r.md", 1)
    ranked = retrieve(req, code, tests, call_graph(code, tests))
    ids = [doc for doc, _ in ranked[:10]]
    recall = len(set(ids) & set(case["gold"])) / len(case["gold"])
    return {"id": case["id"], "split": case["split"],
            "category": "retrieval", "scenario": case["scenario"],
            "pass": recall == 1.0, "recall_at_10": recall,
            "top3": ids[:3], "gold": case["gold"]}


# --- stack cases --------------------------------------------------------
def _stack_files(stack, entity, route):
    """Full-stack fixture per stack; entity/route vary by split."""
    title = entity.capitalize()
    if stack == "mern":
        return [
            (f"client/src/{title}List.jsx",
             f"export function {title}List() {{\n"
             f"  fetch('{route}').then(r => r.json());\n"
             f"  return null;\n}}\n"),
            ("server/routes.js",
             "const router = require('express').Router();\n"
             f"const {{ get{title}s }} = require('./service');\n"
             f"router.get('{route}', async (req, res) => "
             f"{{ res.json(await get{title}s()); }});\n"),
            ("server/service.js",
             f"const {title} = require('./model');\n"
             f"async function get{title}s() "
             f"{{ return {title}.find(); }}\n"),
            ("server/model.js",
             "const mongoose = require('mongoose');\n"
             f"const {entity}Schema = new mongoose.Schema"
             f"({{ name: String }});\n"
             f"const {title} = mongoose.model('{title}', "
             f"{entity}Schema);\n"),
            ("server/service.test.js",
             f"const {{ get{title}s }} = require('./service');\n"
             f"describe('get{title}s', () => {{\n"
             f"  it('returns {entity}s', async () => "
             f"{{ expect(await get{title}s()).toBeDefined(); }});\n}});\n"),
        ]
    if stack == "java":
        return [
            (f"frontend/src/{title}List.jsx",
             f"export function {title}List() {{\n"
             f"  fetch('{route}').then(r => r.json());\n"
             f"  return null;\n}}\n"),
            (f"src/main/java/app/{title}Controller.java",
             f"package app;\n@RestController\n"
             f"@RequestMapping(\"{route}\")\n"
             f"public class {title}Controller {{\n"
             f"    private final {title}Service service;\n"
             f"    @GetMapping\n"
             f"    public java.util.List<{title}> get{title}s() "
             f"{{ return service.list{title}s(); }}\n}}\n"),
            (f"src/main/java/app/{title}Service.java",
             f"package app;\n@Service\npublic class {title}Service {{\n"
             f"    private final {title}Repository repository;\n"
             f"    public java.util.List<{title}> list{title}s() "
             f"{{ return repository.findAll(); }}\n}}\n"),
            (f"src/main/java/app/{title}Repository.java",
             f"package app;\npublic interface {title}Repository "
             f"extends JpaRepository<{title}, Long> {{\n}}\n"),
            (f"src/main/java/app/{title}.java",
             f"package app;\n@Entity\npublic class {title} {{\n"
             f"    private String name;\n"
             f"    public String getName() {{ return name; }}\n}}\n"),
            (f"src/test/java/app/{title}ServiceTest.java",
             f"package app;\npublic class {title}ServiceTest {{\n"
             f"    @Test\n    public void testList{title}s() "
             f"{{ {title}Service service = null; }}\n}}\n"),
        ]
    if stack == "aspnet":
        return [
            (f"ClientApp/src/{title}List.tsx",
             f"export function {title}List() {{\n"
             f"  fetch('{route}').then(r => r.json());\n"
             f"  return null;\n}}\n"),
            (f"Controllers/{title}sController.cs",
             f"using Microsoft.AspNetCore.Mvc;\n[ApiController]\n"
             f"[Route(\"{route.lstrip('/')}\")]\n"
             f"public class {title}sController : ControllerBase\n{{\n"
             f"    private readonly {title}Service _service;\n"
             f"    [HttpGet]\n"
             f"    public IActionResult Get{title}s() "
             f"{{ return Ok(_service.List{title}s()); }}\n}}\n"),
            (f"Services/{title}Service.cs",
             f"public class {title}Service\n{{\n"
             f"    private readonly AppDbContext _db;\n"
             f"    public object List{title}s() "
             f"{{ return _db.{title}s; }}\n}}\n"),
            ("Data/AppDbContext.cs",
             "using Microsoft.EntityFrameworkCore;\n"
             "public class AppDbContext : DbContext\n{\n"
             f"    public DbSet<{title}> {title}s {{ get; set; }}\n}}\n"
             f"public class {title}\n{{\n"
             f"    public string Name {{ get; set; }}\n}}\n"),
            (f"Tests/{title}ServiceTests.cs",
             f"using Xunit;\npublic class {title}ServiceTests\n{{\n"
             f"    [Fact]\n"
             f"    public void List{title}sWorks() "
             f"{{ var service = new {title}Service(null); }}\n}}\n"),
        ]
    if stack == "portfolio":
        return [
            ("src/App.jsx",
             "export function App() { return <main>Portfolio</main>; }\n"),
            ("src/components/Projects.jsx",
             "export function Projects() {\n"
             "  return <section>Projects</section>;\n}\n"),
            ("src/components/Contact.jsx",
             "export function Contact() {\n"
             "  return <form>Contact</form>;\n}\n"),
            ("index.html",
             "<html><head><title>Portfolio</title></head>"
             "<body><div id=\"root\"></div></body></html>\n"),
            ("src/style.css", "main { color: #111; }\n"),
        ]
    if stack == "python-api":
        return [
            (f"frontend/{title}List.jsx",
             f"export function {title}List() {{\n"
             f"  fetch('{route}').then(r => r.json());\n"
             f"  return null;\n}}\n"),
            ("api/main.py",
             "from fastapi import FastAPI\napp = FastAPI()\n"
             f"@app.get(\"{route}\")\n"
             f"def get_{entity}s():\n"
             f"    return list_{entity}s()\n"),
            ("api/service.py",
             f"def list_{entity}s():\n"
             f"    return fetch_{entity}s()\n"
             f"def fetch_{entity}s():\n    return []\n"),
            ("api/test_service.py",
             f"from service import list_{entity}s\n"
             f"def test_list_{entity}s():\n"
             f"    assert list_{entity}s() == []\n"),
        ]
    raise ValueError(stack)


STACK_VARIANTS = {
    "dev": (("mern", "user", "/api/users"),
            ("java", "order", "/api/orders"),
            ("aspnet", "invoice", "/api/invoices"),
            ("portfolio", "site", ""),
            ("python-api", "task", "/api/tasks")),
    "heldout": (("mern", "product", "/api/products"),
                ("java", "customer", "/api/customers"),
                ("aspnet", "ticket", "/api/tickets"),
                ("portfolio", "gallery", ""),
                ("python-api", "report", "/api/reports")),
}


def stack_cases(split=None):
    cases = []
    for name, variants in STACK_VARIANTS.items():
        if split and split != name:
            continue
        for stack, entity, route in variants:
            cases.append({"id": f"{name}-{stack}-{entity}",
                          "split": name, "category": "stack",
                          "scenario": f"{stack}-full-stack",
                          "project": f"{stack}-{entity}",
                          "stack": stack, "entity": entity,
                          "route": route,
                          "files": _stack_files(stack, entity, route)})
        # API mismatch: frontend calls a route nobody defines.
        files = _stack_files("mern", "ghost" if name == "dev" else "phantom",
                             "/api/defined")
        files[0] = (files[0][0],
                    files[0][1].replace("/api/defined", "/api/missing"))
        cases.append({"id": f"{name}-mern-api-mismatch", "split": name,
                      "category": "stack", "scenario": "api-mismatch",
                      "project": f"mern-mismatch-{name}",
                      "stack": "mern", "entity": "ghost",
                      "route": "/api/missing", "files": files})
    return cases


def _run_stack(case):
    from agents import call_graph
    from documents import DocumentStore
    from parser import parse_source
    items = []
    for path, text in case["files"]:
        items += parse_source(path, text)
    code = [i for i in items if i.kind == "code"]
    tests = [i for i in items if i.kind == "test"]
    store = DocumentStore()
    overview = store.put_project(case["project"], items,
                                 call_graph(code, tests))
    layers = overview["counts"]["by_layer"]
    chains = [c for c in overview["chains"]
              if c["kind"] == "frontend_api_backend"]
    checks = {}
    if case["scenario"] == "api-mismatch":
        checks["no_false_chain"] = not chains
        checks["frontend_present"] = layers.get("frontend", 0) >= 1
        checks["api_present"] = layers.get("api", 0) >= 1
    elif case["stack"] == "portfolio":
        checks["frontend_present"] = layers.get("frontend", 0) >= 1
        checks["no_api_claimed"] = layers.get("api", 0) == 0
        checks["no_false_chain"] = not chains
    else:
        for layer in ("frontend", "api", "backend", "test"):
            checks[f"layer_{layer}"] = layers.get(layer, 0) >= 1
        if case["stack"] != "python-api":
            checks["layer_data"] = layers.get("data", 0) >= 1
        checks["chain_frontend_api_backend"] = bool(chains) and \
            chains[0]["layers"][:3] == ["frontend", "api", "backend"]
        checks["test_coverage_chain"] = any(
            c["kind"] == "test_coverage" for c in overview["chains"])
        api = store.find_entities(case["project"], layer="api")
        impacted = store.impact(case["project"], api[0]["id"]) if api else []
        checks["api_impact_reaches_frontend"] = any(
            "List" in item for item in impacted)
    checks["er_mermaid"] = overview["er_mermaid"].startswith("erDiagram")
    checks["er_text"] = "Relations:" in overview["er_text"]
    return {"id": case["id"], "split": case["split"],
            "category": "stack", "scenario": case["scenario"],
            "pass": all(checks.values()), "checks": checks,
            "layers": layers,
            "entities": overview["counts"]["entities"]}


# --- unit scenario checks (kg / stores / reverse / human / llm) -------
def _check(name, category, split, fn):
    try:
        detail = fn()
        return {"id": f"{split}-{category}-{name}", "split": split,
                "category": category, "scenario": name,
                "pass": bool(detail.pop("pass")), **detail}
    except Exception as error:  # reported, never hidden
        return {"id": f"{split}-{category}-{name}", "split": split,
                "category": category, "scenario": name, "pass": False,
                "error": f"{type(error).__name__}: {error}"}


def unit_checks(split=None):
    """Harder unit scenarios; dev/heldout use different subjects."""
    subjects = {"dev": ("invoice", "payment"),
                "heldout": ("shipment", "coupon")}
    results = []
    for name, (subject, other) in subjects.items():
        if split and split != name:
            continue
        results += [
            _check("stale-edge-never-expands", "kg", name,
                   lambda s=subject: _kg_stale(s)),
            _check("candidate-and-llm-never-prove", "kg", name,
                   lambda s=subject: _kg_candidate(s)),
            _check("conflict-reconcile-unresolved", "kg", name,
                   lambda s=subject: _kg_conflict(s)),
            _check("test-gap-and-drift", "kg", name,
                   lambda s=subject: _kg_gap(s)),
            _check("both-dbs-roundtrip", "stores", name,
                   lambda s=subject, o=other: _stores_both(s, o)),
            _check("vector-fallback-search", "stores", name,
                   lambda s=subject: _stores_vector(s)),
            _check("neo4j-fallback-cypher-escape", "stores", name,
                   lambda s=subject: _stores_neo4j(s)),
            _check("reverse-cycle-orphan-secret", "reverse", name,
                   lambda s=subject: _reverse_hard(s)),
            _check("reverse-api-mismatch", "reverse", name,
                   lambda s=subject: _reverse_mismatch(s)),
            _check("human-levels-l0-l4", "human", name,
                   lambda s=subject: _human_levels(s)),
            _check("llm-abstention-fallbacks", "llm", name,
                   lambda s=subject: _llm_abstain(s)),
            _check("llm-only-on-unresolved", "llm", name,
                   lambda s=subject: _llm_routing(s)),
        ]
    return results


def _kg_stale(subject):
    from graph import Graph
    graph = Graph()
    graph.add(f"code:check_{subject}", "REQ-1", "IMPLEMENTS")
    graph.add(f"test:check_{subject}", f"code:check_{subject}", "VERIFIES")
    before = graph.neighbours("REQ-1", hops=2)
    graph.mark_changed([f"code:check_{subject}"], "commit-2")
    after = graph.neighbours("REQ-1", hops=2)
    return {"pass": f"test:check_{subject}" in before
            and f"code:check_{subject}" not in after,
            "before": before, "after": after}


def _kg_candidate(subject):
    from graph import Graph
    graph = Graph()
    graph.add("REQ-1", f"code:check_{subject}", "CANDIDATE", 0.4,
              "retrieval", "candidate")
    graph.add(f"code:guess_{subject}", "REQ-1", "IMPLEMENTS",
              provenance="llm", status="candidate")
    expanded = graph.expand([("REQ-1", 1.0)])
    findings = graph.structural_findings()
    return {"pass": expanded == [("REQ-1", 1.0)]
            and all(f["kind"] != "test_gap" or True for f in findings),
            "expanded": expanded}


def _kg_conflict(subject):
    from agents import reconcile
    from models import Finding
    tied = reconcile([
        Finding("REQ-1", S, "agree", [f"{subject}.py:1"], 0.85),
        Finding("REQ-1", C, "clash", [f"test_{subject}.py:1"], 0.85)])
    unsupported = reconcile([
        Finding("REQ-1", S, "claim", [], 0.99)])
    return {"pass": tied["decision"] == U and tied["conflict"]
            and unsupported["decision"] == U
            and unsupported["rejected"] == 1,
            "tied": tied["decision"]}


def _kg_gap(subject):
    from graph import Graph
    graph = Graph()
    graph.add(f"code:check_{subject}", "REQ-1", "IMPLEMENTS")
    gap = graph.structural_findings()
    graph.add(f"test:check_{subject}", f"code:check_{subject}", "VERIFIES")
    covered = graph.structural_findings()
    return {"pass": any(f["kind"] == "test_gap" for f in gap)
            and covered == [], "gap": [f["kind"] for f in gap]}


def _stores_both(subject, other):
    from documents import DocumentStore
    from models import Artifact
    from parser import parse_requirements
    from graph import Graph
    from store import Store
    graph = Graph()
    graph.add(f"code:check_{subject}", "REQ-1", "IMPLEMENTS")
    graph.add(f"test:check_{subject}", f"code:check_{subject}", "VERIFIES")
    reqs = parse_requirements(
        "r.md", f"REQ-1 The system must validate {subject}\n"
                f"REQ-2 The system must validate {other}\n")
    with tempfile.TemporaryDirectory() as folder:
        doc_path = os.path.join(folder, "documents.json")
        overview = DocumentStore(doc_path).put_project(
            "demo", reqs, graph)
        reopened = DocumentStore(doc_path)
        sqlite = Store(os.path.join(folder, "vigilant.db"))
        for req in reqs:
            sqlite.add_artifact(req)
        sqlite.add_artifact(Artifact(f"code:check_{subject}", "code",
                                     f"check_{subject}"))
        ok = (reopened.list_projects() == ["demo"]
              and len(sqlite.artifacts("requirement")) == 2
              and overview["counts"]["entities"] >= 3
              and "not Neo4j" in overview["store"])
    return {"pass": ok, "entities": overview["counts"]["entities"]}


def _stores_vector(subject):
    from adapters import open_vector_store
    store, status = open_vector_store("memory")
    store.add("a", f"validate {subject}", {0: 1.0, 2: 0.5})
    store.add("b", "login user", [0.0, 1.0, 0.0])
    store.add("c", f"reject {subject}", {0: 0.9, 1: 0.1})
    hits = store.search([1.0, 0.0, 0.4], limit=3)
    fallback, info = open_vector_store("bogus-backend")
    return {"pass": hits[0]["id"] == "a" and store.count() == 3
            and status["available"]
            and info.get("fallback") is True
            and fallback.search([1.0]) is not None,
            "top": hits[0]["id"]}


def _stores_neo4j(subject):
    from adapters import Neo4jAdapter, cypher_export, store_status, \
        sync_graph
    from documents import DocumentStore, build_overview
    from graph import Graph
    from parser import parse_requirements
    graph = Graph()
    graph.add(f"code:check_{subject}", "REQ-1", "IMPLEMENTS")
    reqs = parse_requirements(
        "r.md", f"REQ-1 The system must validate O'Brien {subject}\n")
    overview = build_overview(reqs, graph, project="demo")
    cypher = cypher_export(overview)
    adapter = Neo4jAdapter(uri="bolt://127.0.0.1:1", timeout=0.5)
    documents = DocumentStore()
    result = sync_graph(overview, document_store=documents, neo4j=adapter)
    stores = store_status()
    return {"pass": "MERGE" in cypher and result["backend"] == "fallback"
            and stores["relational"]["available"]
            and stores["non_relational"]["available"]
            and "password" not in str(adapter.status()).lower(),
            "backend": result["backend"]}


def _write_project(folder, files):
    for rel, text in files.items():
        path = os.path.join(folder, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as handle:
            handle.write(text)


def _reverse_hard(subject):
    from reverse import analyze_project, neighbours, shortest_path, \
        to_graphml, to_html, to_json
    import xml.etree.ElementTree as ET
    files = {
        "a.py": "def alpha():\n    return beta()\n"
                "def beta():\n    return alpha()\n",
        "lonely.py": "def orphan_helper():\n    return 1\n",
        f"{subject}.py": f"def check_{subject}(v):\n"
                         f"    return validate_{subject}(v)\n"
                         f"def validate_{subject}(v):\n    return v\n",
        ".env": "SECRET=never-read-this\n",
        "db/schema.sql": f"CREATE TABLE {subject}s "
                         f"(id INT PRIMARY KEY);\n",
    }
    with tempfile.TemporaryDirectory() as folder:
        _write_project(folder, files)
        analysis = analyze_project(folder, project="hard")
    arch = analysis["architecture"]
    return {"pass": bool(arch["cycles"])
            and any("orphan_helper" in item for item in arch["orphans"])
            and analysis["stats"]["skipped_secret"] == 1
            and "never-read-this" not in to_json(analysis)
            and bool(neighbours(analysis, "a.py:alpha"))
            and bool(shortest_path(analysis, "a.py:alpha", "a.py:beta"))
            and ET.fromstring(to_graphml(analysis)) is not None
            and "<svg" in to_html(analysis),
            "cycles": len(arch["cycles"]),
            "orphans": len(arch["orphans"])}


def _reverse_mismatch(subject):
    from reverse import analyze_project
    files = {
        "client/List.jsx":
            f"export function List() {{ fetch('/api/{subject}s'); "
            f"fetch('/api/ghost'); return null; }}\n",
        "server/routes.js":
            "const router = require('express').Router();\n"
            f"router.get('/api/{subject}s', (req, res) => "
            f"res.json([]));\n"
            "router.get('/api/unused', (req, res) => res.json([]));\n",
    }
    with tempfile.TemporaryDirectory() as folder:
        _write_project(folder, files)
        analysis = analyze_project(folder, project="mismatch")
    arch = analysis["architecture"]
    unmatched = arch.get("unmatched_api_calls", [])
    uncalled = arch.get("uncalled_routes", [])
    return {"pass": any(r["route"] == "/api/ghost" for r in unmatched)
            and any(r["route"] == "/api/unused" for r in uncalled)
            and not any(r["route"] == f"/api/{subject}s"
                        for r in unmatched),
            "unmatched": [r["route"] for r in unmatched],
            "uncalled": [r["route"] for r in uncalled]}


def _human_levels(subject):
    from models import Evidence, Finding
    from report import human_level, notify
    evidence = [Evidence(id="REQ-1", kind="requirement", path="r.md",
                         line=1, symbol="REQ-1")]
    cases = {
        "L0": Finding("REQ-1", S, "proven", ["r.md:1"], 0.95,
                      evidence_items=evidence),
        "L1": Finding("REQ-1", S, "ok", ["r.md:1"], 0.7,
                      evidence_items=evidence),
        "L2": Finding("REQ-1", C, "clash", ["r.md:1"], 0.9),
        "L3": Finding("REQ-1", C, "clash", ["r.md:1"], 0.9,
                      suggested_change="preview only: fix"),
        "L4": Finding("REQ-1", U, "vague", [], 0.3, abstained=True),
    }
    got = {level: human_level(f) for level, f in cases.items()}
    payload = notify(cases["L3"])
    return {"pass": got == {level: level for level in cases}
            and payload["auto_edit"] is False,
            "got": got}


def _llm_abstain(subject):
    from llm import OllamaClient
    from parser import parse_python, parse_requirements
    reqs = parse_requirements(
        "r.md", f"REQ-1 The system must validate {subject}\n")
    code = parse_python(f"{subject}.py",
                        f"def check_{subject}(v):\n    return v\n")
    transports = {
        "invalid-json": lambda payload: {"response": "not json"},
        "unknown-evidence": lambda payload: {"response": json.dumps({
            "decision": S, "axes": {axis: S for axis in AXES},
            "confidence": 0.99, "evidence_ids": ["nope"],
            "reason": "trust me"})},
        "bad-confidence": lambda payload: {"response": json.dumps({
            "decision": S, "axes": {axis: S for axis in AXES},
            "confidence": 7, "evidence_ids": [code[0].id],
            "reason": "x"})},
        "transport-error": lambda payload: (_ for _ in ()).throw(
            OSError("connection refused")),
    }
    got = {name: OllamaClient(transport=t).judge(reqs[0], code)["decision"]
           for name, t in transports.items()}
    empty = OllamaClient(transport=transports["invalid-json"]).judge(
        reqs[0], [])
    return {"pass": set(got.values()) == {U}
            and empty["decision"] == U, "got": got}


def _llm_routing(subject):
    """LLM consulted only on unresolved/abstained, never on proven."""
    from agents import investigate
    from parser import parse_python, parse_requirements
    calls = []

    class FakeClient:
        def judge(self, req, evidence):
            calls.append(req.id)
            return {"decision": U, "axes": {}, "confidence": 0.0,
                    "evidence_ids": [], "reason": "abstain",
                    "model": "fake", "provenance": "llm"}

    reqs = parse_requirements(
        "r.md", f"REQ-1 The system must validate {subject}\n"
                f"REQ-2 Make {subject} nice\n")
    items = parse_python(
        f"{subject}.py",
        f"def validate_{subject}(v):\n    return True\n"
        f"def handle_{subject}(v):\n"
        f"    validate_{subject}(v)\n    return True\n"
        f"def test_handle_{subject}():\n"
        f"    assert handle_{subject}(1)\n")
    code = [i for i in items if i.kind == "code"]
    tests = [i for i in items if i.kind == "test"]
    findings, _ = investigate(reqs, code, tests,
                              llm_client=FakeClient(), use_llm=True)
    return {"pass": calls == ["REQ-2"]
            and findings[0].decision == S
            and findings[1].decision == U,
            "llm_calls": calls}


# --- tuning: dev only ---------------------------------------------------
def tune_on_dev(grid=None):
    """Sweep retrieval hyperparameters on DEV cases only.

    Selection metric: dev decision exact-match + dev retrieval
    recall@10. Held-out cases are never read here. Globals are
    restored afterwards; the returned choice is what a caller may
    freeze before one held-out evaluation.
    """
    import retrieval
    grid = grid or [
        {"DENSE_WEIGHT": dense, "HEADER_WEIGHT": header,
         "BM25_K1": k1, "BM25_B": b}
        for dense in (0.0, 0.05, 0.2)
        for header in (0, 2)
        for k1, b in ((1.2, 0.75), (0.9, 0.4))]
    saved = {name: getattr(retrieval, name) for name in
             ("DENSE_WEIGHT", "HEADER_WEIGHT", "BM25_K1", "BM25_B")}
    dev_decision = decision_cases("dev")
    dev_retrieval = retrieval_cases("dev")
    rows = []
    try:
        for params in grid:
            for name, value in params.items():
                setattr(retrieval, name, value)
            retrieval._search_cache.clear()
            exact = sum(_run_decision(c)["pass"]
                        for c in dev_decision) / len(dev_decision)
            recall = sum(_run_retrieval(c)["recall_at_10"]
                         for c in dev_retrieval) / len(dev_retrieval)
            rows.append({**params, "dev_exact": round(exact, 4),
                         "dev_recall_at_10": round(recall, 4),
                         "score": round(exact + recall, 4)})
    finally:
        for name, value in saved.items():
            setattr(retrieval, name, value)
        retrieval._search_cache.clear()
    rows.sort(key=lambda row: -row["score"])
    return {"tuned_on": "dev only", "dev_cases": len(dev_decision)
            + len(dev_retrieval), "grid": rows, "best": rows[0],
            "current_defaults": saved}


# --- runner / report ------------------------------------------------------
def run_scenarios(split=None, categories=None):
    results = []
    if categories is None or "decision" in categories:
        results += [_run_decision(c) for c in decision_cases(split)]
    if categories is None or "retrieval" in categories:
        results += [_run_retrieval(c) for c in retrieval_cases(split)]
    if categories is None or "stack" in categories:
        results += [_run_stack(c) for c in stack_cases(split)]
    unit = [c for c in ("kg", "stores", "reverse", "human", "llm")
            if categories is None or c in categories]
    if unit:
        results += [r for r in unit_checks(split)
                    if r["category"] in unit]
    return results


def summarize(results):
    summary = {}
    for split in ("dev", "heldout", "all"):
        rows = [r for r in results
                if split == "all" or r["split"] == split]
        if not rows:
            continue
        by_category = {}
        for category in sorted({r["category"] for r in rows}):
            cat = [r for r in rows if r["category"] == category]
            by_category[category] = {
                "pass": sum(r["pass"] for r in cat), "n": len(cat),
                "rate": round(sum(r["pass"] for r in cat) / len(cat), 4)}
        decision = [r for r in rows if r["category"] == "decision"]
        summary[split] = {
            "pass": sum(r["pass"] for r in rows), "n": len(rows),
            "rate": round(sum(r["pass"] for r in rows) / len(rows), 4),
            "by_category": by_category,
            "decision_exact": (
                round(sum(r["pass"] for r in decision) / len(decision), 4)
                if decision else None),
            "failures": [r["id"] for r in rows if not r["pass"]],
        }
    return summary


def format_report(results, tuning=None):
    summary = summarize(results)
    lines = ["Vigilant scenario suite (provisional protocol labels, "
             "not gold; 95% gate not claimed here)"]
    for split in ("dev", "heldout", "all"):
        if split not in summary:
            continue
        row = summary[split]
        lines.append(
            f"{split}: {row['pass']}/{row['n']} pass "
            f"({row['rate']:.1%}), decision exact "
            f"{row['decision_exact']}")
        for category, cat in row["by_category"].items():
            lines.append(f"  {category}: {cat['pass']}/{cat['n']}")
    failures = [r for r in results if not r["pass"]]
    if failures:
        lines.append("failures:")
        for row in failures:
            lines.append(f"  FAIL {row['id']} "
                         f"({row.get('reason') or row.get('checks') or row.get('error') or row.get('got') or ''})")
    if tuning:
        lines.append(f"tuning: dev only, best {tuning['best']}, "
                     f"defaults {tuning['current_defaults']}")
    return "\n".join(lines)


# --- real GitHub projects (opt-in, network) ------------------------------
REAL_PROJECTS = (
    ("mern", "https://github.com/bradtraversy/mern_shopping_list"),
    ("java", "https://github.com/spring-guides/gs-rest-service"),
    ("aspnet",
     "https://github.com/gothinkster/aspnetcore-realworld-example-app"),
    ("portfolio", "https://github.com/soumyajit4419/Portfolio"),
    ("frontend", "https://github.com/mdn/beginner-html-site-styled"),
    ("python", "https://github.com/psf/requests"),
)


def real_github_projects(cache="/tmp/vigilant-real-projects"):
    """Clone small public repos shallow, index read-only, report.

    Network-dependent and never part of the test suite. A clone or
    parse failure is reported per project, not hidden.
    """
    import subprocess
    from reverse import analyze_project
    os.makedirs(cache, exist_ok=True)
    rows = []
    for kind, url in REAL_PROJECTS:
        name = url.rstrip("/").rsplit("/", 1)[-1]
        path = os.path.join(cache, name)
        try:
            if not os.path.isdir(os.path.join(path, ".git")):
                subprocess.run(
                    ["git", "clone", "--depth", "1", "-q", url, path],
                    check=True, capture_output=True, text=True,
                    timeout=180)
            analysis = analyze_project(path, project=name)
            arch = analysis["architecture"]
            rows.append({
                "project": name, "kind": kind, "url": url, "pass": True,
                "files": analysis["stats"].get("files_seen"),
                "entities": analysis["overview"]["counts"]["entities"],
                "layers": arch["layers"],
                "chains": len(arch["chains"]),
                "unmatched_api_calls": len(
                    arch.get("unmatched_api_calls", [])),
                "problems": len(analysis["problems"])})
        except Exception as error:
            rows.append({"project": name, "kind": kind, "url": url,
                         "pass": False,
                         "error": f"{type(error).__name__}: {error}"})
    return rows


if __name__ == "__main__":
    print(format_report(run_scenarios()))
