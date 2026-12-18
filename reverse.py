"""Reverse engineering: project -> architecture + graph exports.

Concepts checked against Graphify-style tools (codebase knowledge
graph, interactive graph.html, GRAPH_REPORT, graph.json, edge
provenance EXTRACTED/INFERRED/AMBIGUOUS, god nodes, communities,
Mermaid/GraphML/Neo4j exports) and reimplemented clean-room here:
no Graphify code, no tree-sitter, no LLM semantic pass. Vigilant's
own declaration/AST parsers (Python, Java/Spring, C#/ASP.NET,
JS/TS MERN, HTML/CSS, SQL tables) feed the existing KG and
document overview; this module recovers architecture from them:

- structure: files, modules, layers (frontend/api/backend/data/
  test/requirement/file), entrypoints, API surface, data model;
- call graph: CALLS/VERIFIES/DEPENDS_ON edges, fan-in/fan-out,
  god nodes (most connected), import/call cycles, orphans;
- communities: deterministic label propagation (not Leiden),
  named by dominant layer/module, no LLM naming;
- provenance per edge: extracted (deterministic, promoted),
  inferred (heuristic), ambiguous (candidate or low confidence),
  listed for human review, never used as coverage proof;
- exports: Mermaid flowchart, Graphviz DOT, GraphML, JSON, and a
  standalone graph.html (inline SVG + search, no CDN, works
  offline), plus a Markdown architecture report;
- graph queries instead of grep: neighbours, shortest path,
  god nodes over the recovered graph.

Relational SQLite + non-relational JSON document store both stay;
exports are views, not new sources of truth. Nothing here decides
a finding; rules still decide.
"""
import html
import json
import os
import re
from collections import Counter, defaultdict, deque
from xml.sax.saxutils import escape as xml_escape

from documents import _norm_route, build_overview
from models import Artifact
from parser import parse_file, parse_requirements

SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", ".venv", "venv",
             "__pycache__", "target", "dist", "build", ".next",
             ".pytest_cache", ".mypy_cache", ".ruff_cache"}
SKIP_FILES = {".env", ".env.local", ".env.production"}
SOURCE_EXT = (".py", ".java", ".cs", ".js", ".jsx", ".ts", ".tsx",
              ".mjs", ".cjs", ".vue", ".html", ".htm", ".css",
              ".scss", ".sql", ".md", ".txt")
MAX_FILE_BYTES = 512 * 1024
ENTRY_NAMES = {"main", "app", "index", "server", "manage", "program",
               "startup", "wsgi", "asgi", "cli"}


def _sql_tables(path, text):
    """CREATE TABLE name (cols...) -> one data artifact per table."""
    items = []
    for match in re.finditer(
            r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
            r"[`\"\[]?(\w+)[`\"\]]?\s*\((.*?)\)\s*;",
            text, re.I | re.S):
        name, body = match.group(1), match.group(2)
        columns = [part.strip().split()[0].strip('`"[]')
                   for part in body.split(",") if part.strip()
                   and not part.strip().upper().startswith(
                       ("PRIMARY", "FOREIGN", "UNIQUE", "CHECK",
                        "CONSTRAINT", "KEY", "INDEX"))]
        line = text[:match.start()].count("\n") + 1
        items.append(Artifact(
            f"{path}:{name}", "code", name,
            f"symbol {name}\nCREATE TABLE {name} "
            f"columns {' '.join(columns)}", path, line))
    return items


def scan_project(root, max_files=2000):
    """Walk a project read-only; parse sources; return artifacts.

    Secrets (.env), binaries, vendored/build dirs and oversized
    files are skipped and counted, never read into the graph.
    """
    root = os.path.abspath(str(root))
    artifacts, problems, stats = [], [], Counter()
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(names):
            if stats["files_seen"] >= max_files:
                stats["truncated"] = 1
                break
            path = os.path.join(folder, name)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            stats["files_seen"] += 1
            if name in SKIP_FILES or name.startswith(".env."):
                stats["skipped_secret"] += 1
                continue
            if not name.lower().endswith(SOURCE_EXT):
                stats["skipped_other"] += 1
                continue
            try:
                if os.path.getsize(path) > MAX_FILE_BYTES:
                    stats["skipped_large"] += 1
                    continue
                with open(path, encoding="utf-8",
                          errors="replace") as handle:
                    text = handle.read()
            except OSError as error:
                problems.append(f"{rel}: {error}")
                continue
            stats["files_parsed"] += 1
            if rel.lower().endswith(".sql"):
                items = _sql_tables(rel, text)
            elif rel.lower().endswith((".md", ".txt")) \
                    and re.search(r"\bREQ[-_ ]?\d+", text):
                items = parse_requirements(rel, text)
            else:
                items, found = parse_file(rel, text)
                problems.extend(found)
            if not items:  # docs/config: one file entity, no symbols
                items = [Artifact(rel, "file", name, text[:600], rel, 1)]
                stats["files_as_entities"] += 1
            artifacts.extend(items)
    return {"root": root, "artifacts": artifacts,
            "problems": problems, "stats": dict(stats)}


def _provenance_label(rel):
    if rel.get("status") == "candidate" \
            or rel.get("confidence", 1.0) < 0.6:
        return "ambiguous"
    # Name-based call/test links are resolved, not written verbatim
    # in source, so they are inferred even when promoted.
    if rel.get("kind") in ("CALLS", "VERIFIES", "COVERS", "CALLS_API"):
        return "inferred"
    if rel.get("provenance") == "deterministic" \
            and rel.get("status") == "promoted":
        return "extracted"
    return "inferred"


def _cycles(relations, kinds=("CALLS", "DEPENDS_ON"), cap=20):
    """Simple cycles in the directed call/dependency graph (DFS)."""
    outgoing = defaultdict(list)
    for rel in relations:
        if rel["kind"] in kinds and rel["status"] != "stale":
            outgoing[rel["source"]].append(rel["target"])
    found, seen_keys = [], set()
    state, stack = {}, []

    def visit(node):
        state[node] = 1
        stack.append(node)
        for nxt in sorted(outgoing.get(node, ())):
            if len(found) >= cap:
                break
            if state.get(nxt) == 1:
                cycle = stack[stack.index(nxt):] + [nxt]
                key = frozenset(cycle)
                if key not in seen_keys:
                    seen_keys.add(key)
                    found.append(cycle)
            elif state.get(nxt, 0) == 0:
                visit(nxt)
        stack.pop()
        state[node] = 2

    for node in sorted(outgoing):
        if state.get(node, 0) == 0 and len(found) < cap:
            visit(node)
    return found


def _communities(entities, relations, rounds=12):
    """Deterministic label propagation; communities named by the
    dominant layer/module of their members. Not Leiden, no LLM."""
    neighbours = defaultdict(set)
    for rel in relations:
        if rel["status"] == "stale":
            continue
        neighbours[rel["source"]].add(rel["target"])
        neighbours[rel["target"]].add(rel["source"])
    labels = {doc["id"]: doc["id"] for doc in entities}
    for _ in range(rounds):
        changed = False
        for node in sorted(labels):
            votes = Counter(labels[n] for n in neighbours.get(node, ())
                            if n in labels)
            if not votes:
                continue
            best = sorted(votes.items(),
                          key=lambda item: (-item[1], item[0]))[0][0]
            if best != labels[node]:
                labels[node] = best
                changed = True
        if not changed:
            break
    groups = defaultdict(list)
    by_id = {doc["id"]: doc for doc in entities}
    for node, label in labels.items():
        groups[label].append(node)
    communities = []
    for members in sorted(groups.values(), key=lambda m: (-len(m), m)):
        layers = Counter(by_id[m]["layer"] for m in members)
        modules = Counter((by_id[m]["path"].split("/")[0]
                           if "/" in by_id[m]["path"] else "(root)")
                          for m in members)
        communities.append({
            "name": f"{layers.most_common(1)[0][0]} / "
                    f"{modules.most_common(1)[0][0]}",
            "size": len(members), "members": sorted(members),
            "layers": dict(sorted(layers.items()))})
    return communities


def analyze_project(root, project=None, max_files=2000):
    """Scan + KG + overview + architecture recovery in one dict."""
    from agents import call_graph
    scan = scan_project(root, max_files=max_files)
    artifacts = scan["artifacts"]
    requirements = [a for a in artifacts if a.kind == "requirement"]
    code = [a for a in artifacts if a.kind == "code"]
    tests = [a for a in artifacts if a.kind == "test"]
    graph = call_graph(code, tests)
    for req in requirements:
        graph.add_artifact(req)
    name = project or os.path.basename(scan["root"]) or "project"
    overview = build_overview(artifacts, graph, project=name)
    entities, relations = overview["entities"], overview["relations"]
    for rel in relations:
        rel["provenance_label"] = _provenance_label(rel)
    by_id = {doc["id"]: doc for doc in entities}
    degree = Counter()
    fan_in, fan_out = Counter(), Counter()
    for rel in relations:
        if rel["status"] == "stale" or rel["source"] not in by_id \
                or rel["target"] not in by_id \
                or rel["kind"] == "DERIVED_FROM":
            # DERIVED_FROM (symbol defined in file) would make every
            # symbol non-orphan and inflate god-node degree.
            continue  # unresolved import/call names are not god nodes
        degree[rel["source"]] += 1
        degree[rel["target"]] += 1
        fan_out[rel["source"]] += 1
        fan_in[rel["target"]] += 1
    god_nodes = [{"id": node, "degree": count,
                  "fan_in": fan_in[node], "fan_out": fan_out[node],
                  "layer": by_id.get(node, {}).get("layer", "other"),
                  "name": by_id.get(node, {}).get("name", node)}
                 for node, count in degree.most_common(60)
                 if by_id.get(node, {}).get('path')][:15]
    entrypoints = []
    for doc in entities:
        stem = os.path.splitext(
            os.path.basename(doc["path"] or doc["name"]))[0].lower()
        if (doc["kind"] == "file" and stem in ENTRY_NAMES) \
                or doc["name"].lower() in ("main", "app", "server", "program") \
                or (doc["routes_defined"] and doc["layer"] == "api") \
                or "__main__" in doc.get("text_preview", ""):
            entrypoints.append({"id": doc["id"], "path": doc["path"],
                                "layer": doc["layer"],
                                "routes": doc["routes_defined"]})
    api_surface = [{"route": route, "defined_by": doc["id"],
                    "path": doc["path"]}
                   for doc in entities for route in doc["routes_defined"]]
    api_calls = [{"route": route, "called_by": doc["id"],
                  "path": doc["path"]}
                 for doc in entities for route in doc["routes_called"]]
    modules = Counter((doc["path"].split("/")[0]
                       if "/" in doc["path"] else "(root)")
                      for doc in entities if doc["path"])
    # Frontend/backend contract check: a called route with no
    # definition is a likely break; a defined route nobody calls is
    # dead surface or an external API. Normalised like route matching
    # (/api/users/123 == /api/users/{id}); candidates for review,
    # never proof, since routes can be built dynamically.
    defined_routes = {_norm_route(r["route"]) for r in api_surface}
    called_routes = {_norm_route(r["route"]) for r in api_calls}
    unmatched_api_calls = sorted(
        {(r["route"], r["called_by"]): r for r in api_calls
         if _norm_route(r["route"]) not in defined_routes}.values(),
        key=lambda r: (r["route"], r["called_by"]))
    uncalled_routes = sorted(
        {(r["route"], r["defined_by"]): r for r in api_surface
         if _norm_route(r["route"]) not in called_routes}.values(),
        key=lambda r: (r["route"], r["defined_by"]))
    analysis = {
        "project": name, "root": scan["root"], "stats": scan["stats"],
        "problems": scan["problems"], "overview": overview,
        "architecture": {
            "layers": overview["counts"]["by_layer"],
            "kinds": overview["counts"]["by_kind"],
            "modules": dict(sorted(modules.items())),
            "entrypoints": entrypoints,
            "api_surface": sorted({(r["route"], r["defined_by"]): r
                                   for r in api_surface}.values(),
                                  key=lambda r: (r["route"],
                                                 r["defined_by"])),
            "api_calls": sorted({(r["route"], r["called_by"]): r
                                 for r in api_calls}.values(),
                                key=lambda r: (r["route"],
                                               r["called_by"])),
            "data_model": [doc["id"] for doc in entities
                           if doc["layer"] == "data"],
            "call_edges": sum(1 for r in relations
                              if r["kind"] == "CALLS"),
            "test_edges": sum(1 for r in relations
                              if r["kind"] in ("VERIFIES", "COVERS")),
            "god_nodes": god_nodes,
            "communities": _communities(entities, relations),
            "cycles": _cycles(relations),
            "orphans": sorted(doc["id"] for doc in entities
                              if degree[doc["id"]] == 0
                              and doc["kind"] != "file"),
            "provenance": dict(sorted(Counter(
                r["provenance_label"] for r in relations).items())),
            "ambiguous": [r for r in relations
                          if r["provenance_label"] == "ambiguous"],
            "unmatched_api_calls": unmatched_api_calls,
            "uncalled_routes": uncalled_routes,
            "chains": overview["chains"],
        },
    }
    return analysis


# --- graph queries (instead of grep) --------------------------------

def neighbours(analysis, node_id, hops=1):
    relations = analysis["overview"]["relations"]
    adjacency = defaultdict(set)
    for rel in relations:
        if rel["status"] == "stale":
            continue
        adjacency[rel["source"]].add(rel["target"])
        adjacency[rel["target"]].add(rel["source"])
    seen, queue, found = {node_id}, deque([(node_id, 0)]), []
    while queue:
        node, depth = queue.popleft()
        if depth == hops:
            continue
        for nxt in sorted(adjacency.get(node, ())):
            if nxt not in seen:
                seen.add(nxt)
                found.append(nxt)
                queue.append((nxt, depth + 1))
    return found


def shortest_path(analysis, start, goal):
    relations = analysis["overview"]["relations"]
    adjacency = defaultdict(set)
    for rel in relations:
        if rel["status"] == "stale":
            continue
        adjacency[rel["source"]].add(rel["target"])
        adjacency[rel["target"]].add(rel["source"])
    queue, parent = deque([start]), {start: None}
    while queue:
        node = queue.popleft()
        if node == goal:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return list(reversed(path))
        for nxt in sorted(adjacency.get(node, ())):
            if nxt not in parent:
                parent[nxt] = node
                queue.append(nxt)
    return []


# --- exports ---------------------------------------------------------

def _node_ids(entities, cap):
    """Stable short ids n0.. for Mermaid/DOT; cap keeps views sane."""
    ordered = sorted(entities, key=lambda d: (d["layer"], d["id"]))
    chosen = ordered[:cap]
    return chosen, {doc["id"]: f"n{index}"
                    for index, doc in enumerate(chosen)}


def to_mermaid(analysis, cap=120):
    overview = analysis["overview"]
    chosen, ids = _node_ids(overview["entities"], cap)
    lines = ["flowchart LR"]
    by_layer = defaultdict(list)
    for doc in chosen:
        by_layer[doc["layer"]].append(doc)
    for layer in sorted(by_layer):
        lines.append(f"  subgraph {layer}")
        for doc in by_layer[layer]:
            label = (doc["name"] or doc["id"]).replace('"', "'")
            lines.append(f'    {ids[doc["id"]]}["{label}"]')
        lines.append("  end")
    for rel in overview["relations"]:
        if rel["source"] in ids and rel["target"] in ids:
            style = "-.->" if rel.get("provenance_label") == \
                "ambiguous" else "-->"
            lines.append(f'  {ids[rel["source"]]} {style}|'
                         f'{rel["kind"].lower()}| {ids[rel["target"]]}')
    if len(overview["entities"]) > cap:
        lines.append(f"  %% truncated: {cap} of "
                     f"{len(overview['entities'])} entities shown")
    return "\n".join(lines) + "\n"


def to_dot(analysis, cap=300):
    overview = analysis["overview"]
    chosen, ids = _node_ids(overview["entities"], cap)
    lines = [f'digraph "{analysis["project"]}" {{',
             '  rankdir=LR; node [shape=box, style=rounded];']
    for doc in chosen:
        label = (f'{doc["name"]}\\n[{doc["layer"]}]'
                 .replace('"', "'"))
        lines.append(f'  {ids[doc["id"]]} [label="{label}"];')
    for rel in overview["relations"]:
        if rel["source"] in ids and rel["target"] in ids:
            style = ', style=dashed' if rel.get(
                "provenance_label") == "ambiguous" else ""
            lines.append(f'  {ids[rel["source"]]} -> '
                         f'{ids[rel["target"]]} '
                         f'[label="{rel["kind"].lower()}"{style}];')
    lines.append("}")
    return "\n".join(lines) + "\n"


def to_graphml(analysis):
    overview = analysis["overview"]
    _, ids = _node_ids(overview["entities"], len(overview["entities"]))
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
             '  <key id="name" for="node" attr.name="name" '
             'attr.type="string"/>',
             '  <key id="kind" for="node" attr.name="kind" '
             'attr.type="string"/>',
             '  <key id="layer" for="node" attr.name="layer" '
             'attr.type="string"/>',
             '  <key id="path" for="node" attr.name="path" '
             'attr.type="string"/>',
             '  <key id="relation" for="edge" attr.name="relation" '
             'attr.type="string"/>',
             '  <key id="provenance" for="edge" '
             'attr.name="provenance" attr.type="string"/>',
             f'  <graph id="{xml_escape(analysis["project"], {chr(34): "&quot;"})}" '
             'edgedefault="directed">']
    for doc in overview["entities"]:
        lines.append(f'    <node id="{ids[doc["id"]]}">')
        for key in ("name", "kind", "layer", "path"):
            lines.append(f'      <data key="{key}">'
                         f'{xml_escape(str(doc.get(key, "")))}</data>')
        lines.append("    </node>")
    for index, rel in enumerate(overview["relations"]):
        if rel["source"] not in ids or rel["target"] not in ids:
            continue
        lines.append(f'    <edge id="e{index}" '
                     f'source="{ids[rel["source"]]}" '
                     f'target="{ids[rel["target"]]}">')
        lines.append(f'      <data key="relation">'
                     f'{xml_escape(rel["kind"])}</data>')
        lines.append(f'      <data key="provenance">'
                     f'{xml_escape(rel.get("provenance_label", ""))}'
                     f'</data>')
        lines.append("    </edge>")
    lines += ["  </graph>", "</graphml>"]
    return "\n".join(lines) + "\n"


def to_json(analysis):
    """Queryable graph.json: nodes, edges, architecture, no source."""
    overview = analysis["overview"]
    return json.dumps({
        "project": analysis["project"], "stats": analysis["stats"],
        "nodes": [{key: doc.get(key) for key in
                   ("id", "kind", "name", "layer", "path", "line",
                    "routes_called", "routes_defined")}
                  for doc in overview["entities"]],
        "edges": overview["relations"],
        "architecture": analysis["architecture"],
        "er_mermaid": overview["er_mermaid"],
    }, indent=2, sort_keys=True) + "\n"


def to_html(analysis, cap=300):
    """Standalone graph.html: inline SVG by layer + search filter.

    No CDN, no external assets; opens offline. Nodes capped, the
    full graph stays in graph.json.
    """
    overview = analysis["overview"]
    chosen, ids = _node_ids(overview["entities"], cap)
    layers = sorted({doc["layer"] for doc in chosen})
    column = {layer: index for index, layer in enumerate(layers)}
    rows = Counter()
    pos = {}
    for doc in chosen:
        x = 30 + column[doc["layer"]] * 240
        y = 50 + rows[doc["layer"]] * 34
        rows[doc["layer"]] += 1
        pos[doc["id"]] = (x, y)
    width = max(640, 60 + len(layers) * 240)
    height = max(320, 90 + max(rows.values(), default=1) * 34)
    parts = [f'<svg width="{width}" height="{height}">']
    for layer in layers:
        parts.append(f'<text x="{30 + column[layer] * 240}" y="28" '
                     f'font-weight="bold">{html.escape(layer)}</text>')
    for rel in overview["relations"]:
        if rel["source"] in pos and rel["target"] in pos:
            x1, y1 = pos[rel["source"]]
            x2, y2 = pos[rel["target"]]
            dash = ' stroke-dasharray="4 3"' if rel.get(
                "provenance_label") == "ambiguous" else ""
            parts.append(f'<line x1="{x1 + 90}" y1="{y1}" x2="{x2}" '
                         f'y2="{y2}" stroke="#999"{dash}>'
                         f'<title>{html.escape(rel["kind"])}</title>'
                         f'</line>')
    for doc in chosen:
        x, y = pos[doc["id"]]
        label = html.escape((doc["name"] or doc["id"])[:26])
        parts.append(
            f'<g class="node" data-search="'
            f'{html.escape((doc["id"] + " " + doc["name"] + " " + doc["path"]).lower())}">'
            f'<rect x="{x}" y="{y - 12}" width="180" height="24" '
            f'rx="6" fill="#eef" stroke="#88a"/>'
            f'<text x="{x + 6}" y="{y + 4}" font-size="11">{label}'
            f'</text><title>{html.escape(doc["id"])}</title></g>')
    parts.append("</svg>")
    truncated = (f"<p>Showing {len(chosen)} of "
                 f"{len(overview['entities'])} entities; full graph "
                 "in graph.json.</p>"
                 if len(overview["entities"]) > cap else "")
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>{html.escape(analysis["project"])} graph</title></head>
<body><h1>{html.escape(analysis["project"])} - recovered graph</h1>
<p>Layers left to right; dashed edges are ambiguous/candidate.
Hover a node or edge for its id/relation.</p>{truncated}
<input id="q" placeholder="search nodes" oninput="
  var q=this.value.toLowerCase();
  document.querySelectorAll('.node').forEach(function(n){{
    n.style.opacity = n.dataset.search.includes(q) ? 1 : 0.15; }});">
<div style="overflow:auto">{''.join(parts)}</div>
<h2>ER diagram (Mermaid)</h2><pre>{html.escape(overview["er_mermaid"])}</pre>
</body></html>
"""


def report_markdown(analysis):
    arch, overview = analysis["architecture"], analysis["overview"]
    lines = [f"# Architecture report: {analysis['project']}", "",
             "Recovered by Vigilant reverse engineering (own parsers + "
             "KG; no LLM semantic pass, no source copied here).", "",
             f"- Files seen/parsed: {analysis['stats'].get('files_seen', 0)}"
             f"/{analysis['stats'].get('files_parsed', 0)} "
             f"(skipped secret={analysis['stats'].get('skipped_secret', 0)}, "
             f"large={analysis['stats'].get('skipped_large', 0)}, "
             f"other={analysis['stats'].get('skipped_other', 0)})",
             f"- Entities: {overview['counts']['entities']}, "
             f"relations: {overview['counts']['relations']}",
             "- Layers: " + ", ".join(
                 f"{k}={v}" for k, v in arch["layers"].items()),
             "- Modules: " + (", ".join(
                 f"{k}={v}" for k, v in arch["modules"].items())
                 or "none"),
             "- Edge provenance: " + ", ".join(
                 f"{k}={v}" for k, v in arch["provenance"].items()),
             "", "## Entrypoints"]
    lines += [f"- {e['id']} ({e['path']}, {e['layer']})"
              + (f" routes {', '.join(e['routes'])}" if e["routes"]
                 else "") for e in arch["entrypoints"]] or ["- none"]
    lines += ["", "## API surface (defined routes)"]
    lines += [f"- {r['route']} by {r['defined_by']}"
              for r in arch["api_surface"]] or ["- none found"]
    lines += ["", "## API calls (frontend/client)"]
    lines += [f"- {r['route']} called by {r['called_by']}"
              for r in arch["api_calls"]] or ["- none found"]
    lines += ["", "## Data model",
              ", ".join(arch["data_model"]) or "none found",
              "", "## God nodes (most connected, review first)"]
    lines += [f"- {g['id']} degree={g['degree']} "
              f"in={g['fan_in']} out={g['fan_out']} [{g['layer']}]"
              for g in arch["god_nodes"]] or ["- none"]
    lines += ["", "## Communities (label propagation)"]
    lines += [f"- {c['name']}: {c['size']} entities"
              for c in arch["communities"][:15]] or ["- none"]
    lines += ["", "## Cycles (call/dependency)"]
    lines += ["- " + " -> ".join(cycle)
              for cycle in arch["cycles"]] or ["- none found"]
    lines += ["", "## Ambiguous edges (human review)",
              f"{len(arch['ambiguous'])} candidate/low-confidence "
              "edges; see graph.json. Never coverage proof.",
              "", "## Orphans",
              f"{len(arch['orphans'])} entities with no relations.",
              "", "## Suggested questions",
              "- What breaks if a god node changes? (impact query)",
              "- Which API routes have no test coverage chain?",
              "- Are ambiguous edges real links or name collisions?",
              "", "## ER diagram (Mermaid)", "```mermaid",
              overview["er_mermaid"], "```"]
    if analysis["problems"]:
        lines += ["", "## Parse problems"] + \
            [f"- {p}" for p in analysis["problems"][:20]]
    return "\n".join(lines) + "\n"


def write_outputs(analysis, outdir):
    """graph.json/.mmd/.dot/.graphml/.html + report.md; returns paths."""
    os.makedirs(outdir, exist_ok=True)
    files = {"graph.json": to_json(analysis),
             "graph.mmd": to_mermaid(analysis),
             "graph.dot": to_dot(analysis),
             "graph.graphml": to_graphml(analysis),
             "graph.html": to_html(analysis),
             "report.md": report_markdown(analysis)}
    paths = {}
    for name, content in files.items():
        path = os.path.join(outdir, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content)
        paths[name] = path
    return paths
