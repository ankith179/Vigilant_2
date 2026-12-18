"""Non-relational document/graph layer and project overview.

SQLite (`store.py`) stays the relational store for artifacts and
edges. This module adds the non-relational view the user asked for:
one JSON document per project, with nested entity documents (each
embedding its outgoing/incoming relations, layer and attributes) and
a relations collection. It is a local JSON document database, not
Neo4j and not MongoDB: no server, no install, plain file or memory.

From the same documents it builds:
- a project overview: entities by type and layer (frontend, api,
  backend, test, requirement, file, data), all relations, and
  frontend -> api -> backend -> test impact chains;
- an ER diagram in Mermaid `erDiagram` form (schema level, from the
  relation types actually present) and a plain-text form
  (instance level, every entity and relation listed).

Layer and chain links are honest about provenance: KG edges are
structural, route/name matches added here are labelled heuristic.
Nothing here decides a finding; rules still decide.
"""
import json
import os
import re
from collections import Counter, defaultdict, deque

LAYERS = ("frontend", "api", "backend", "data", "test", "requirement",
          "file", "other")

_FRONTEND_EXT = (".jsx", ".tsx", ".vue", ".html", ".htm", ".css",
                 ".scss", ".svelte")
_FRONTEND_PATH = ("frontend/", "front-end/", "client/", "src/components/",
                  "components/", "pages/", "views/", "public/", "ui/")
_API_TEXT = re.compile(
    r"@(Get|Post|Put|Delete|Patch|Request)Mapping|@RestController|"
    r"@Controller\b|\[ApiController\]|\[Route\(|\[Http(Get|Post|Put|"
    r"Delete|Patch)|\bapp\.(get|post|put|delete|patch|use)\s*\(|"
    r"\brouter\.(get|post|put|delete|patch)\s*\(|"
    r"@(app|router)\.(get|post|put|delete|patch)\b|"
    r"\b(FastAPI|APIRouter|Blueprint)\s*\(", re.I)
_DATA_TEXT = re.compile(
    r"mongoose\.model|new\s+Schema\s*\(|@Entity\b|@Table\b|"
    r":\s*DbContext|DbSet<|@Repository\b|JpaRepository|"
    r"CREATE\s+TABLE|class\s+\w+\(models\.Model\)", re.I)
# Called routes only: fetch/axios/http clients. Bare .get( also
# matches router.get/app.get route *definitions*, which made every
# defined route look called and hid uncalled routes (dev scenario).
_ROUTE = re.compile(
    r"""(?:fetch|axios(?:\.\w+)?|http\.\w+|requests\.\w+|client\.\w+)
        \s*\(\s*[`'"]([^`'"]+)""", re.X)
_ROUTE_DEF = re.compile(
    r"""(?:@(?:Get|Post|Put|Delete|Patch|Request)Mapping|
         \[(?:Route|HttpGet|HttpPost|HttpPut|HttpDelete|HttpPatch)|
         \b(?:app|router)\.(?:get|post|put|delete|patch)|
         @(?:app|router)\.(?:get|post|put|delete|patch))
        \s*\((?:[^)]*?(?:value|path)\s*=\s*)?[`'"]([^`'"]*)""", re.X)


def classify_layer(kind="", path="", name="", text=""):
    """frontend/api/backend/data/test/requirement/file/other for an item."""
    lower_path = (path or "").replace("\\", "/").lower()
    lower_name = (name or "").lower()
    if kind == "requirement":
        return "requirement"
    if kind == "test" or lower_name.startswith(("test_", "test")) \
            or "/test" in lower_path or lower_path.startswith("test") \
            or ".test." in lower_path or ".spec." in lower_path \
            or lower_path.endswith(("test.java", "tests.java", "test.cs",
                                    "tests.cs")):
        return "test"
    if kind == "file" and not text:
        return "file"
    if lower_path.endswith(_FRONTEND_EXT) or any(
            part in lower_path for part in _FRONTEND_PATH) or re.search(
            r"from\s+['\"]react['\"]|className=|return\s*\(\s*<\w",
            text or ""):
        # A React/HTML file that also defines server routes is still
        # frontend; route definitions live in api files below.
        if not _API_TEXT.search(text or ""):
            return "frontend"
    # A service under api/ is backend logic, not the API surface,
    # unless it actually defines routes / is a controller.
    if ("service" in lower_name or "/service" in lower_path) \
            and not _API_TEXT.search(text or "") \
            and "controller" not in lower_name:
        return "backend"
    if _API_TEXT.search(text or "") or "controller" in lower_name \
            or "/api/" in lower_path or lower_path.startswith("api/") \
            or "routes" in lower_path or "endpoint" in lower_name:
        return "api"
    if _DATA_TEXT.search(text or "") or "repository" in lower_name \
            or "model" in lower_path or "entity" in lower_path \
            or "/data/" in lower_path or lower_path.startswith("data/") \
            or "schema" in lower_name:
        return "data"
    if kind in ("code", "symbol"):
        return "backend"
    if kind == "file":
        return "file"
    return "other"


def routes_in(text):
    """(called_routes, defined_routes) found in a text snippet."""
    text = text or ""
    called = [r for r in _ROUTE.findall(text) if r.startswith(("/", "http"))]
    defined = [r if r.startswith("/") else "/" + r
               for r in _ROUTE_DEF.findall(text) if r]
    return called, defined


def _norm_route(route):
    route = re.sub(r"^https?://[^/]+", "", route or "")
    route = route.split("?")[0].rstrip("/") or "/"
    # /api/users/123 and /api/users/{id} and /api/users/:id all match.
    route = re.sub(r"/(\{[^}]+\}|:[A-Za-z_]\w*|\d+)(?=/|$)", "/{}", route)
    return route.lower()


def entity_document(item):
    """Nested document for one artifact/node-like object or dict."""
    if isinstance(item, dict):
        get = item.get
    else:
        get = lambda key, default="": getattr(item, key, default)
    kind = get("kind") or get("type") or "other"
    path, name, text = get("path", ""), get("name", ""), get("text", "")
    called, defined = routes_in(text)
    # Express mounts: const itemRoutes = require('./routes/api/items');
    # app.use('/api/items', itemRoutes) prefixes that router's routes.
    requires = dict(re.findall(
        r"(\w+)\s*=\s*require\(\s*['\"]([^'\"]+)['\"]\s*\)",
        text or ""))
    header = re.search(r"^requires (.+)$", text or "", flags=re.M)
    if header:
        for pair in header.group(1).split():
            if "=" in pair:
                var, hint = pair.split("=", 1)
                requires.setdefault(var, hint)
    mounts = [{"route": route, "hint": requires.get(var, var)}
              for route, var in re.findall(
                  r"\.use\s*\(\s*['\"]([^'\"]+)['\"]\s*,\s*(\w+)",
                  text or "")]
    return {
        "id": str(get("id")), "kind": str(kind), "name": str(name),
        "layer": classify_layer(str(kind).lower(), path, name, text),
        "path": path, "line": get("line", 0) or 0,
        "revision": get("revision", "working-tree"),
        "text_preview": (text or "")[:240],
        "routes_called": called, "routes_defined": defined,
        "mounts": mounts,
        "relations_out": [], "relations_in": [],
    }


def relation_document(edge):
    if isinstance(edge, dict):
        get = edge.get
    else:
        get = lambda key, default="": getattr(edge, key, default)
    return {"source": str(get("source")), "target": str(get("target")),
            "kind": str(get("kind")), "status": get("status", "promoted"),
            "provenance": get("provenance", "deterministic"),
            "confidence": get("confidence", 1.0),
            "evidence": get("evidence", "")}


def _entities_and_relations(artifacts, graph=None, edges=None):
    entities = {}
    for item in artifacts or []:
        doc = entity_document(item)
        entities[doc["id"]] = doc
    if graph is not None:
        edges = list(graph.edges) if edges is None else edges
        for node in graph.nodes.values():
            if node.id not in entities:
                doc = entity_document({
                    "id": node.id, "kind": node.type, "name": node.name,
                    "path": node.attrs.get("path", ""),
                    "line": node.attrs.get("line", 0),
                    "revision": node.revision})
                entities[node.id] = doc
    relations = [relation_document(e) for e in (edges or [])]
    # Heuristic route links: frontend calls /api/x, api defines /api/x.
    # Labelled heuristic, candidate status; never coverage evidence.
    defined = {}
    for doc in entities.values():
        for route in doc["routes_defined"]:
            defined.setdefault(_norm_route(route), []).append(doc["id"])
        # Class-level prefixes (Spring @RequestMapping("/api/users"))
        # combine with method routes already captured as defined.
    for doc in entities.values():
        for mount in doc.get("mounts", []):
            hint = mount["hint"].replace("\\", "/").lstrip("./")
            for other in entities.values():
                other_path = other["path"].replace("\\", "/")
                if hint and (other_path.startswith(hint)
                             or ("/" + hint) in ("/" + other_path)) \
                        and other["routes_defined"]:
                    for route in other["routes_defined"]:
                        combined = mount["route"].rstrip("/") + (
                            "" if route == "/" else route)
                        defined.setdefault(_norm_route(combined),
                                           []).append(other["id"])
    seen = {(r["source"], r["target"], r["kind"]) for r in relations}
    for doc in entities.values():
        for route in doc["routes_called"]:
            for target in defined.get(_norm_route(route), []):
                key = (doc["id"], target, "CALLS_API")
                if target != doc["id"] and key not in seen:
                    seen.add(key)
                    relations.append({
                        "source": doc["id"], "target": target,
                        "kind": "CALLS_API", "status": "candidate",
                        "provenance": "heuristic", "confidence": 0.8,
                        "evidence": f"route match {route}"})
    for rel in relations:
        for side, key in (("source", "relations_out"),
                          ("target", "relations_in")):
            doc = entities.get(rel[side])
            if doc is not None:
                doc[key].append({k: rel[k] for k in
                                 ("source", "target", "kind", "status",
                                  "provenance")})
    return entities, relations


def _chains(entities, relations, cap=50):
    """frontend -> api -> backend (-> data) and test coverage chains."""
    outgoing = defaultdict(list)
    for rel in relations:
        if rel["status"] == "stale":
            continue
        outgoing[rel["source"]].append(rel)
    chains = []
    # Test -> backend/api it verifies or covers.
    for rel in relations:
        src, dst = entities.get(rel["source"]), entities.get(rel["target"])
        if src and dst and src["layer"] == "test" \
                and rel["kind"] in ("VERIFIES", "COVERS", "CALLS"):
            chains.append({"kind": "test_coverage",
                           "path": [src["id"], dst["id"]],
                           "layers": [src["layer"], dst["layer"]]})
    # Walk from each frontend entity following calls/route links.
    # Enumerate simple paths (depth <= 5) and keep the best layer
    # progression: api + backend first, then data, then shortest.
    for start in entities.values():
        if start["layer"] != "frontend":
            continue
        best, best_score = None, None
        stack = [(start["id"], [start["id"]])]
        while stack:
            node, route = stack.pop()
            layers = [entities[n]["layer"] for n in route]
            if "api" in layers and ("backend" in layers
                                    or "data" in layers):
                score = ("backend" in layers, "data" in layers,
                         -len(route))
                if best_score is None or score > best_score:
                    best, best_score = route, score
            if len(route) >= 5:
                continue
            for rel in outgoing.get(node, []):
                nxt = rel["target"]
                if nxt in entities and nxt not in route and \
                        entities[nxt]["layer"] in ("api", "backend",
                                                   "data", "test"):
                    stack.append((nxt, route + [nxt]))
        if best:
            chains.append({"kind": "frontend_api_backend", "path": best,
                           "layers": [entities[n]["layer"] for n in best]})
    # Dedupe, cap.
    unique, out = set(), []
    for chain in chains:
        key = (chain["kind"], tuple(chain["path"]))
        if key not in unique:
            unique.add(key)
            out.append(chain)
    return out[:cap]


def build_overview(artifacts, graph=None, edges=None, project="project"):
    """Project overview document: entities, relations, layers, chains."""
    entities, relations = _entities_and_relations(artifacts, graph, edges)
    by_layer = Counter(d["layer"] for d in entities.values())
    by_kind = Counter(d["kind"] for d in entities.values())
    by_relation = Counter(r["kind"] for r in relations)
    overview = {
        "project": project,
        "store": "json-document (non-relational, local; not Neo4j/MongoDB)",
        "counts": {"entities": len(entities), "relations": len(relations),
                   "by_layer": dict(sorted(by_layer.items())),
                   "by_kind": dict(sorted(by_kind.items())),
                   "by_relation": dict(sorted(by_relation.items()))},
        "entities": sorted(entities.values(),
                           key=lambda d: (d["layer"], d["path"], d["id"])),
        "relations": relations,
        "chains": _chains(entities, relations),
    }
    overview["er_mermaid"] = er_diagram_mermaid(overview)
    overview["er_text"] = er_diagram_text(overview)
    overview["overview_text"] = overview_text(overview)
    return overview


def _mermaid_name(text):
    name = re.sub(r"[^A-Za-z0-9_]", "_", str(text)).strip("_").upper()
    return name or "ENTITY"


def er_diagram_mermaid(overview):
    """Mermaid erDiagram, schema level from relations actually present."""
    kinds = {}
    for doc in overview["entities"]:
        kinds.setdefault(_mermaid_name(doc["kind"]), Counter())[
            doc["layer"]] += 1
    lines = ["erDiagram"]
    for kind in sorted(kinds):
        lines.append(f"    {kind} {{")
        lines.append("        string id")
        lines.append("        string name")
        lines.append("        string layer")
        lines.append("        string path")
        lines.append("    }")
    seen = set()
    by_id = {d["id"]: d for d in overview["entities"]}
    for rel in overview["relations"]:
        src, dst = by_id.get(rel["source"]), by_id.get(rel["target"])
        if not src or not dst:
            continue
        left, right = _mermaid_name(src["kind"]), _mermaid_name(dst["kind"])
        label = _mermaid_name(rel["kind"]).lower()
        if (left, right, label) in seen:
            continue
        seen.add((left, right, label))
        lines.append(f'    {left} ||--o{{ {right} : "{label}"')
    if not seen:
        lines.append('    %% no relations yet')
    return "\n".join(lines)


def er_diagram_text(overview):
    """Plain-text ER view, instance level: every entity and relation."""
    lines = [f"ER diagram (plain text) - {overview['project']}", "",
             "Entities:"]
    for doc in overview["entities"]:
        where = f"{doc['path']}:{doc['line']}" if doc["path"] else "-"
        lines.append(f"  [{doc['layer']}] {doc['kind']} {doc['id']} "
                     f"({doc['name']}) {where}")
    lines += ["", "Relations:"]
    if overview["relations"]:
        for rel in overview["relations"]:
            lines.append(f"  {rel['source']} -{rel['kind']}-> "
                         f"{rel['target']} [{rel['status']}/"
                         f"{rel['provenance']}]")
    else:
        lines.append("  (none)")
    return "\n".join(lines)


def overview_text(overview):
    counts = overview["counts"]
    lines = [f"Project overview: {overview['project']}",
             f"Store: {overview['store']}",
             f"Entities: {counts['entities']}  "
             f"Relations: {counts['relations']}",
             "By layer: " + ", ".join(
                 f"{k}={v}" for k, v in counts["by_layer"].items()),
             "By kind: " + ", ".join(
                 f"{k}={v}" for k, v in counts["by_kind"].items()),
             "By relation: " + (", ".join(
                 f"{k}={v}" for k, v in counts["by_relation"].items())
                 or "none"),
             "", "Impact chains (frontend -> api -> backend/data, "
             "test coverage):"]
    if overview["chains"]:
        for chain in overview["chains"]:
            lines.append(f"  [{chain['kind']}] "
                         + " -> ".join(chain["path"])
                         + "  (" + " -> ".join(chain["layers"]) + ")")
    else:
        lines.append("  (none found from structural/route links)")
    return "\n".join(lines)


class DocumentStore:
    """JSON document database: collections of nested documents.

    One file (or memory) holding {"projects": {name: overview-doc}}.
    Each project document embeds its entity documents and relations,
    so a whole project is read/written as one document. Atomic save
    via temp file + replace. This complements, not replaces, SQLite.
    """

    def __init__(self, path=None):
        self.path = path
        self.data = {"projects": {}}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict) and "projects" in loaded:
                self.data = loaded

    def save(self):
        if not self.path:
            return None
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self.data, handle, indent=2, sort_keys=True)
        os.replace(tmp, self.path)
        return self.path

    def put_project(self, project, artifacts, graph=None, edges=None):
        overview = build_overview(artifacts, graph, edges, project)
        self.data["projects"][project] = overview
        self.save()
        return overview

    def get_project(self, project):
        return self.data["projects"].get(project)

    def list_projects(self):
        return sorted(self.data["projects"])

    def find_entities(self, project, layer=None, kind=None, query=""):
        doc = self.get_project(project) or {"entities": []}
        out = []
        for entity in doc["entities"]:
            if layer and entity["layer"] != layer:
                continue
            if kind and entity["kind"] != kind:
                continue
            if query and query.lower() not in (
                    entity["id"] + entity["name"] + entity["path"]).lower():
                continue
            out.append(entity)
        return out

    def relations_for(self, project, entity_id):
        doc = self.get_project(project) or {"relations": []}
        return [r for r in doc["relations"]
                if entity_id in (r["source"], r["target"])]

    def impact(self, project, entity_id, hops=3):
        """Entities reachable from entity_id either direction (impact)."""
        doc = self.get_project(project) or {"relations": []}
        neighbours = defaultdict(set)
        for rel in doc["relations"]:
            if rel["status"] == "stale":
                continue
            neighbours[rel["source"]].add(rel["target"])
            neighbours[rel["target"]].add(rel["source"])
        seen, queue = {entity_id}, deque([(entity_id, 0)])
        found = []
        while queue:
            node, depth = queue.popleft()
            if depth == hops:
                continue
            for nxt in sorted(neighbours.get(node, ())):
                if nxt not in seen:
                    seen.add(nxt)
                    found.append(nxt)
                    queue.append((nxt, depth + 1))
        return found
