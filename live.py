"""Live change analysis for the prototype demo.

Edit code or an API in the web page and Vigilant compares the
before and after snapshots: file diff, changed entities, knowledge
graph relations added or removed, impact in both directions
(upstream: who uses the changed thing, for example the frontend
and tests; downstream: what the changed thing calls or depends
on, for example backend and data), route breaks, references left
behind by a rename, ER diagrams before and after, and the
requirement decision with its human level before and after.

Rules only here, no LLM, so the demo is fast and deterministic.
Nothing is edited on disk; the human decides.
"""
import difflib
import hashlib
import re
from collections import defaultdict, deque

from agents import investigate
from documents import build_overview, classify_layer
from parser import SUPPORTED_EXTENSIONS, parse_requirements, parse_source

MAX_FILES = 30
MAX_CHARS = 200_000
_LEVEL_ORDER = {"L0": 0, "L1": 1, "L2": 2, "L3": 3, "L4": 4}
_WORD = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
_COMMON = {
    "const", "return", "function", "import", "from", "export", "class",
    "def", "self", "true", "false", "null", "none", "this", "await",
    "async", "require", "module", "exports", "string", "number",
    "public", "private", "static", "void", "new", "var", "let",
}


def _file(name, before, after=None):
    return {"name": name, "before": before,
            "after": before if after is None else after}


DEMOS = [
    {
        "id": "api-field-rename",
        "title": "API field rename: title becomes name",
        "guide_note": "Backend renames the field, frontend and test "
                      "still read title. Watch frontend impact.",
        "requirement": "REQ-101 The system must list tasks with "
                       "their title",
        "files": [
            _file("client/TaskList.jsx",
                  "export function TaskList() {\n"
                  "  const tasks = fetch('/api/tasks');\n"
                  "  return tasks.map(task => task.title);\n"
                  "}\n"),
            _file("server/tasks.py",
                  "def load_tasks():\n"
                  "    return [{'title': 'demo'}]\n"
                  "\n"
                  "@app.get('/api/tasks')\n"
                  "def list_tasks():\n"
                  "    return load_tasks()\n",
                  "def load_tasks():\n"
                  "    return [{'name': 'demo'}]\n"
                  "\n"
                  "@app.get('/api/tasks')\n"
                  "def list_tasks():\n"
                  "    return [{'name': task['name']} "
                  "for task in load_tasks()]\n"),
            _file("server/test_tasks.py",
                  "def test_list_tasks():\n"
                  "    assert list_tasks()[0]['title'] == 'demo'\n"),
        ],
    },
    {
        "id": "route-rename",
        "title": "Route rename: /api/users becomes /api/customers",
        "guide_note": "Backend route changes, frontend still calls "
                      "the old route. Watch the route break.",
        "requirement": "REQ-102 The system must list users",
        "files": [
            _file("client/UserList.jsx",
                  "export function UserList() {\n"
                  "  const users = fetch('/api/users');\n"
                  "  return users.map(user => user.name);\n"
                  "}\n"),
            _file("server/users.py",
                  "def load_users():\n"
                  "    return [{'name': 'demo'}]\n"
                  "\n"
                  "@app.get('/api/users')\n"
                  "def list_users():\n"
                  "    return load_users()\n",
                  "def load_users():\n"
                  "    return [{'name': 'demo'}]\n"
                  "\n"
                  "@app.get('/api/customers')\n"
                  "def list_users():\n"
                  "    return load_users()\n"),
            _file("server/test_users.py",
                  "def test_list_users():\n"
                  "    assert list_users()[0]['name'] == 'demo'\n"),
        ],
    },
    {
        "id": "remove-validation",
        "title": "Remove payment validation",
        "guide_note": "Backend drops validate_payment. Requirement, "
                      "frontend call and test are affected.",
        "requirement": "REQ-103 The system must validate payment "
                       "request and record audit",
        "files": [
            _file("client/PaymentForm.jsx",
                  "export function PaymentForm() {\n"
                  "  return fetch('/api/payments', "
                  "{ method: 'POST' });\n"
                  "}\n"),
            _file("server/payment.py",
                  "def validate_payment(request):\n"
                  "    return bool(request)\n"
                  "\n"
                  "def record_audit(request):\n"
                  "    return True\n"
                  "\n"
                  "@app.post('/api/payments')\n"
                  "def handle_payment(request):\n"
                  "    validate_payment(request)\n"
                  "    record_audit(request)\n"
                  "    return True\n",
                  "def record_audit(request):\n"
                  "    return True\n"
                  "\n"
                  "@app.post('/api/payments')\n"
                  "def handle_payment(request):\n"
                  "    record_audit(request)\n"
                  "    return True\n"),
            _file("server/test_payment.py",
                  "def test_handle_payment():\n"
                  "    assert handle_payment('ok') is True\n"),
        ],
    },
    {
        "id": "threshold-change",
        "title": "Threshold change: reject limit 10000 to 50000",
        "guide_note": "Backend limit changes, requirement and test "
                      "still say 10000. Watch the decision flip.",
        "requirement": "REQ-104 The system must reject order when "
                       "amount exceeds 10000 rupees",
        "files": [
            _file("client/OrderForm.jsx",
                  "export function OrderForm() {\n"
                  "  return fetch('/api/orders', "
                  "{ method: 'POST' });\n"
                  "}\n"),
            _file("server/orders.py",
                  "def check_order(value):\n"
                  "    if value > 10000: return reject('order')\n"
                  "    return accept('order')\n"
                  "\n"
                  "@app.post('/api/orders')\n"
                  "def handle_order(amount):\n"
                  "    return check_order(amount)\n",
                  "def check_order(value):\n"
                  "    if value > 50000: return reject('order')\n"
                  "    return accept('order')\n"
                  "\n"
                  "@app.post('/api/orders')\n"
                  "def handle_order(amount):\n"
                  "    return check_order(amount)\n"),
            _file("server/test_orders.py",
                  "def test_order_limit():\n"
                  "    assert check_order(10001).status == "
                  "'rejected'\n"
                  "    assert check_order(10000).status == "
                  "'accepted'\n"),
        ],
    },
    {
        "id": "mern-field-rename",
        "title": "MERN field rename: title becomes name",
        "guide_note": "Full stack: React, Express route, Mongoose "
                      "model, Jest test. Decision on this stack is "
                      "not benchmarked; impact and broken reference "
                      "are the demo.",
        "requirement": "REQ-105 The system must list tasks with "
                       "their title",
        "files": [
            _file("client/TaskList.jsx",
                  "export function TaskList() {\n"
                  "  const tasks = fetch('/api/tasks');\n"
                  "  return tasks.map(task => task.title);\n"
                  "}\n"),
            _file("server/routes/tasks.js",
                  "const router = require('express').Router();\n"
                  "const Task = require('../models/Task');\n"
                  "async function listTasks() {\n"
                  "  const tasks = await Task.find();\n"
                  "  return tasks.map(task => "
                  "({ title: task.title }));\n"
                  "}\n"
                  "router.get('/api/tasks', async (req, res) => {\n"
                  "  res.json(await listTasks());\n"
                  "});\n"
                  "module.exports = router;\n",
                  "const router = require('express').Router();\n"
                  "const Task = require('../models/Task');\n"
                  "async function listTasks() {\n"
                  "  const tasks = await Task.find();\n"
                  "  return tasks.map(task => "
                  "({ name: task.name }));\n"
                  "}\n"
                  "router.get('/api/tasks', async (req, res) => {\n"
                  "  res.json(await listTasks());\n"
                  "});\n"
                  "module.exports = router;\n"),
            _file("server/models/Task.js",
                  "const mongoose = require('mongoose');\n"
                  "const taskSchema = new mongoose.Schema({\n"
                  "  title: String,\n"
                  "});\n"
                  "module.exports = mongoose.model('Task', "
                  "taskSchema);\n",
                  "const mongoose = require('mongoose');\n"
                  "const taskSchema = new mongoose.Schema({\n"
                  "  name: String,\n"
                  "});\n"
                  "module.exports = mongoose.model('Task', "
                  "taskSchema);\n"),
            _file("server/tasks.test.js",
                  "test('list tasks returns title', async () => {\n"
                  "  const tasks = await listTasks();\n"
                  "  expect(tasks[0].title).toBe('demo');\n"
                  "});\n"),
        ],
    },
]

def _safe_name(name):
    parts = name.replace("\\", "/").split("/")
    return bool(name) and ".." not in parts \
        and not name.startswith("/") \
        and not parts[-1].startswith(".env") \
        and name.lower().endswith(SUPPORTED_EXTENSIONS)


def _clean_files(entries, side):
    files, total = [], 0
    for entry in (entries or [])[:MAX_FILES]:
        name = str(entry.get("name", ""))
        text = str(entry.get(side, ""))
        total += len(text)
        if _safe_name(name):
            files.append({"name": name, "text": text})
    return files, total


def _artifacts(files, revision):
    code, tests, problems = [], [], []
    for entry in files:
        try:
            parsed = parse_source(entry["name"], entry["text"], revision)
        except SyntaxError as error:
            parsed = []
            problems.append({"file": entry["name"],
                             "problem": f"syntax error: {error.msg}"})
        for item in parsed:
            (tests if item.kind == "test" else code).append(item)
    return code, tests, problems


def _snapshot(requirement_text, files, revision, changed_ids=()):
    requirements = parse_requirements("requirements.md",
                                      requirement_text, revision)
    if not requirements and requirement_text.strip():
        requirements = parse_requirements(
            "requirements.md", "REQ-001 " + requirement_text.strip(),
            revision)
    code, tests, problems = _artifacts(files, revision)
    findings, graph = investigate(
        requirements, code, tests, changed_ids=tuple(changed_ids),
        commit=revision, use_llm=False)
    overview = build_overview(requirements + code + tests, graph,
                              project="live demo")
    return {
        "requirements": requirements, "code": code, "tests": tests,
        "problems": problems, "findings": [f.notification
                                           for f in findings],
        "overview": overview,
    }


def _norm_route(route):
    route = re.sub(r"^https?://[^/]+", "", route or "")
    route = route.split("?")[0].rstrip("/") or "/"
    route = re.sub(r"/(\{[^}]+\}|:[A-Za-z_]\w*|\d+)(?=/|$)", "/{}",
                   route)
    return route.lower()


def _routes(overview):
    called, defined = {}, {}
    for entity in overview["entities"]:
        for route in entity["routes_called"]:
            called.setdefault(_norm_route(route), []).append(
                entity["id"])
        for route in entity["routes_defined"]:
            defined.setdefault(_norm_route(route), []).append(
                entity["id"])
    unmatched = sorted(set(called) - set(defined))
    return {"called": sorted(called), "defined": sorted(defined),
            "unmatched_calls": unmatched}


def _entity_map(snapshot):
    out = {}
    for item in snapshot["requirements"] + snapshot["code"] \
            + snapshot["tests"]:
        digest = hashlib.sha1(item.text.encode()).hexdigest()[:10]
        out[item.id] = {"id": item.id, "kind": item.kind,
                        "name": item.name, "path": item.path,
                        "line": item.line, "hash": digest,
                        "layer": classify_layer(item.kind, item.path,
                                                item.name, item.text)}
    return out


def _impact(changed_ids, relations, layers):
    """Both directions from each changed entity, depth 3.

    upstream = incoming edges, who uses the changed thing
    (frontend, tests, requirements). downstream = outgoing edges,
    what the changed thing calls or depends on (backend, data).
    """
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for rel in relations:
        # Candidate retrieval links and file/commit bookkeeping
        # never prove impact; promoted and route links do.
        if rel["kind"] in ("CANDIDATE", "DERIVED_FROM",
                           "MODIFIED_IN"):
            continue
        outgoing[rel["source"]].append(rel)
        incoming[rel["target"]].append(rel)
    affected = {}
    for start in changed_ids:
        for direction, index, step in (
                ("upstream", incoming, "source"),
                ("downstream", outgoing, "target")):
            queue = deque([(start, [start], [])])
            seen = {start}
            while queue:
                node, path, kinds = queue.popleft()
                if len(path) > 3:
                    continue
                for rel in index.get(node, []):
                    nxt = rel[step]
                    if nxt in seen:
                        continue
                    seen.add(nxt)
                    new_path, new_kinds = path + [nxt], \
                        kinds + [rel["kind"]]
                    key = (nxt, direction)
                    # Upstream paths read caller -> ... -> changed,
                    # downstream reads changed -> ... -> dependency.
                    display = list(reversed(new_path)) \
                        if direction == "upstream" else new_path
                    via = list(reversed(new_kinds)) \
                        if direction == "upstream" else new_kinds
                    entry = {
                        "id": nxt, "layer": layers.get(nxt, "other"),
                        "direction": direction,
                        "distance": len(new_path) - 1,
                        "path": display, "via": via,
                        "changed": start,
                    }
                    old = affected.get(key)
                    if old is None or entry["distance"] < \
                            old["distance"]:
                        affected[key] = entry
                    queue.append((nxt, new_path, new_kinds))
    rows = sorted(
        (r for r in affected.values() if r["layer"] in (
            "frontend", "api", "backend", "data", "test",
            "requirement")),
        key=lambda r: (r["direction"], r["distance"],
                       r["layer"], r["id"]))
    by_layer = defaultdict(list)
    for row in rows:
        if row["id"] not in by_layer[row["layer"]]:
            by_layer[row["layer"]].append(row["id"])
    return rows, dict(sorted(by_layer.items()))


def _broken_references(before_files, after_files):
    """Names removed in a changed file but still used elsewhere."""
    after_by_name = {f["name"]: f["text"] for f in after_files}
    broken = []
    for entry in before_files:
        after_text = after_by_name.get(entry["name"], "")
        if after_text == entry["text"]:
            continue
        removed = {w for w in _WORD.findall(entry["text"])
                   if w.lower() not in _COMMON} - \
            set(_WORD.findall(after_text))
        for word in sorted(removed):
            users = [f["name"] for f in after_files
                     if f["name"] != entry["name"]
                     and re.search(rf"\b{re.escape(word)}\b",
                                   f["text"])]
            if users:
                for item in broken:
                    if item["name"] == word:
                        if entry["name"] not in item["removed_from"]:
                            item["removed_from"].append(entry["name"])
                        for user in users:
                            if user not in item["still_used_in"]:
                                item["still_used_in"].append(user)
                        break
                else:
                    broken.append({"name": word,
                                   "removed_from": [entry["name"]],
                                   "still_used_in": users})
    return broken


def live_change(payload):
    """Before/after live change analysis. See module docstring."""
    entries = payload.get("files") or []
    requirement = str(payload.get("requirement", "")).strip()
    if not requirement:
        return {"error": "add a requirement for the live demo"}
    before_files, before_chars = _clean_files(entries, "before")
    after_files, after_chars = _clean_files(entries, "after")
    if not before_files and not after_files:
        return {"error": "add at least one supported code file"}
    if before_chars + after_chars > MAX_CHARS:
        return {"error": "demo files too large"}

    before = _snapshot(requirement, before_files, "before")
    before_entities = _entity_map(before)
    # Changed ids first, so the after run gets change-impact routing.
    probe_code, probe_tests, _ = _artifacts(after_files, "after")
    probe = {"requirements": before["requirements"],
             "code": probe_code, "tests": probe_tests}
    after_entities_probe = _entity_map(probe)
    changed_ids = sorted(
        item_id for item_id in set(before_entities)
        | set(after_entities_probe)
        if before_entities.get(item_id, {}).get("hash")
        != after_entities_probe.get(item_id, {}).get("hash")
        and not item_id.startswith("REQ-"))
    after = _snapshot(requirement, after_files, "after",
                      changed_ids=changed_ids)
    after_entities = _entity_map(after)

    changed_entities = []
    for item_id in changed_ids:
        old, new = before_entities.get(item_id), \
            after_entities.get(item_id)
        changed_entities.append({
            "id": item_id,
            "change": "added" if old is None else
                      "removed" if new is None else "modified",
            "layer": (new or old)["layer"],
            "path": (new or old)["path"],
        })

    before_by_name = {f["name"]: f["text"] for f in before_files}
    after_by_name = {f["name"]: f["text"] for f in after_files}
    diffs = []
    for name in sorted(set(before_by_name) | set(after_by_name)):
        old, new = before_by_name.get(name, ""), \
            after_by_name.get(name, "")
        if old == new:
            continue
        diffs.append({
            "file": name,
            "diff": "\n".join(difflib.unified_diff(
                old.splitlines(), new.splitlines(),
                fromfile="before/" + name, tofile="after/" + name,
                lineterm="")),
        })

    def relation_keys(overview):
        return {(r["source"], r["kind"], r["target"], r["status"])
                for r in overview["relations"]}

    before_relations = relation_keys(before["overview"])
    after_relations = relation_keys(after["overview"])
    meaningful = lambda keys: [dict(zip(
        ("source", "kind", "target", "status"), key))
        for key in sorted(keys)
        if key[1] not in ("DERIVED_FROM", "MODIFIED_IN")]
    relations_added = meaningful(after_relations - before_relations)
    relations_removed = meaningful(
        before_relations - after_relations)

    layers = {}
    for overview in (before["overview"], after["overview"]):
        for entity in overview["entities"]:
            layers[entity["id"]] = entity["layer"]
    for item_id, entity in {**before_entities,
                            **after_entities}.items():
        layers.setdefault(item_id, entity["layer"])
    union_relations = [dict(zip(
        ("source", "kind", "target", "status"), key))
        for key in sorted(before_relations | after_relations)]
    impact, impact_by_layer = _impact(changed_ids, union_relations,
                                      layers)
    for entity in changed_entities:
        ids = impact_by_layer.setdefault(entity["layer"], [])
        if entity["id"] not in ids:
            ids.insert(0, entity["id"])

    routes_before, routes_after = _routes(before["overview"]), \
        _routes(after["overview"])
    route_breaks = sorted(set(routes_after["unmatched_calls"])
                          - set(routes_before["unmatched_calls"]))
    broken = _broken_references(before_files, after_files)

    def finding_view(snapshot):
        if not snapshot["findings"]:
            return {"decision": "unresolved", "confidence": 0,
                    "human_level": "L4", "reason": "no finding",
                    "action": "manual decision, unresolved"}
        item = snapshot["findings"][0]
        return {key: item.get(key) for key in (
            "requirement_id", "decision", "confidence",
            "human_level", "action", "reason", "suggested_change",
            "kg_path")}

    finding_before, finding_after = finding_view(before), \
        finding_view(after)
    level = finding_after["human_level"]
    if (route_breaks or broken) and _LEVEL_ORDER[level] < 2:
        level = "L2"
    frontend = impact_by_layer.get("frontend", [])
    backend = impact_by_layer.get("backend", []) + \
        impact_by_layer.get("api", [])
    summary = (
        f"{len(changed_entities)} entit"
        f"{'y' if len(changed_entities) == 1 else 'ies'} changed; "
        f"frontend affected: {len(frontend)}, "
        f"api/backend affected: {len(set(backend))}, "
        f"tests affected: {len(impact_by_layer.get('test', []))}; "
        f"decision {finding_before['decision']} -> "
        f"{finding_after['decision']}, human level {level}."
        + (f" Route break: {', '.join(route_breaks)}." if
           route_breaks else "")
        + (f" Broken reference: "
           f"{', '.join(b['name'] for b in broken)}." if broken
           else ""))

    return {
        "demo": payload.get("demo", "custom"),
        "summary": summary,
        "changed_files": [d["file"] for d in diffs],
        "diffs": diffs,
        "changed_entities": changed_entities,
        "impact": impact,
        "impact_by_layer": impact_by_layer,
        "frontend_backend": {
            "frontend_affected": frontend,
            "api_affected": impact_by_layer.get("api", []),
            "backend_affected": impact_by_layer.get("backend", []),
            "data_affected": impact_by_layer.get("data", []),
            "test_affected": impact_by_layer.get("test", []),
            "requirement_affected":
                impact_by_layer.get("requirement", []),
            "chains_before": before["overview"]["chains"],
            "chains_after": after["overview"]["chains"],
            "routes_before": routes_before,
            "routes_after": routes_after,
            "route_breaks": route_breaks,
            "broken_references": broken,
        },
        "kg": {
            "relations_before": len(before_relations),
            "relations_after": len(after_relations),
            "relations_added": relations_added,
            "relations_removed": relations_removed,
        },
        "er_before": before["overview"]["er_text"],
        "er_after": after["overview"]["er_text"],
        "er_mermaid_before": before["overview"]["er_mermaid"],
        "er_mermaid_after": after["overview"]["er_mermaid"],
        "finding_before": finding_before,
        "finding_after": finding_after,
        "decision_changed": finding_before["decision"]
        != finding_after["decision"],
        "human_level": level,
        "problems_before": before["problems"],
        "problems_after": after["problems"],
        "auto_edit": False,
        "note": "Prototype live analysis, rules only, no LLM. "
                "Impact links are review candidates, human decides.",
    }
