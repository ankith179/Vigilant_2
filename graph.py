"""Knowledge graph: typed, provenance-tagged, revision-scoped links.

The KG is the core of Vigilant and is separate from retrieval: search
proposes candidates, the graph records what is structurally true.
Canonical directions:
  Symbol -IMPLEMENTS-> Requirement    Test -VERIFIES-> Symbol/Requirement
  Symbol -CALLS-> Symbol              Test -COVERS-> Symbol
  Symbol -DEPENDS_ON-> Symbol/File    Symbol/File -MODIFIED_IN-> Commit
  Clause -DERIVED_FROM-> Requirement  Symbol -DERIVED_FROM-> File
  Diagnostic -DERIVED_FROM-> Symbol
Only promoted, non-stale edges expand or prove anything. Candidate
(retrieval) and stale (invalidated) edges are kept for audit only.
"""
from collections import defaultdict, deque

from models import Edge, Node

NODE_TYPES = {"Requirement", "Clause", "Symbol", "Test", "File",
              "Commit", "Diagnostic"}
EDGE_TYPES = {"IMPLEMENTS", "VERIFIES", "CALLS", "DEPENDS_ON",
              "MODIFIED_IN", "COVERS", "DERIVED_FROM", "CANDIDATE", "CONTAINS"}
PROVENANCE = {"deterministic", "heuristic", "llm"}
ALIASES = {"implements": "IMPLEMENTS", "tests": "VERIFIES",
           "verifies": "VERIFIES", "calls": "CALLS", "covers": "COVERS",
           "depends_on": "DEPENDS_ON", "imports": "DEPENDS_ON",
           "modified_in": "MODIFIED_IN", "derived_from": "DERIVED_FROM",
           "candidate": "CANDIDATE", "contains": "CONTAINS"}
# Artifact.kind -> node type, for callers that pass parsed items.
KIND_NODE = {"requirement": "Requirement", "clause": "Clause",
             "code": "Symbol", "symbol": "Symbol", "test": "Test",
             "file": "File", "commit": "Commit", "diagnostic": "Diagnostic"}


def _infer_type(node_id):
    text = str(node_id)
    if text.startswith(("REQ", "req")):
        return "Requirement"
    if text.startswith(("test:", "test_")) or ":test_" in text:
        return "Test"
    if text.startswith(("commit:", "commit-")):
        return "Commit"
    if text.startswith(("diag:", "diagnostic:")):
        return "Diagnostic"
    if text.startswith("clause:"):
        return "Clause"
    if text.endswith((".py", ".md", ".txt", ".java", ".ts", ".js")):
        return "File"
    return "Symbol"


class Graph:
    __slots__ = ("nodes", "edges", "outgoing", "incoming",
                 "changed", "_edge_index", "compact_mode")

    def __init__(self, compact=False):
        # Compact mode (very-large memory ledger): adjacency only.
        # No edge list, no dedupe index, no retained evidence
        # strings. Duplicate edges, where a caller can create
        # them, do not change expansion (best score wins, seen
        # sets) or evidence picking (have set, first order kept).
        self.compact_mode = compact
        self.nodes = {}
        self.edges = []
        self.outgoing = defaultdict(list)
        self.incoming = defaultdict(list)
        self.changed = set()  # symbol ids changed in current revision
        self._edge_index = {}  # (source,target,kind,status) -> edge

    def add_node(self, node_id, node_type=None, name="", revision="working-tree",
                 **attrs):
        node = self.nodes.get(node_id)
        if node is not None and (node_type is None
                                 or node.type != "Symbol"
                                 or node_type == "Symbol"):
            if node_type is not None and node_type not in NODE_TYPES:
                raise ValueError(f"unknown node type {node_type!r}")
            return node
        node_type = node_type or _infer_type(node_id)
        if node_type not in NODE_TYPES:
            raise ValueError(f"unknown node type {node_type!r}")
        if node is None:
            node = Node(node_id, node_type, name or str(node_id), revision, attrs)
            self.nodes[node_id] = node
        elif node.type == "Symbol" and node_type != "Symbol":
            node.type = node_type  # explicit type beats inference
        return node

    def compact(self):
        """Drop build-only indexes; adjacency keeps every edge.

        Exact-preserving memory cut for very large repositories:
        expansion and neighbour walks read outgoing/incoming only.
        Callers that need graph.edges or dedupe-on-add must not
        compact. Returns self for chaining.
        """
        self.edges = []
        self._edge_index = {}
        return self

    def add_artifact(self, item, compact=False):
        if compact:
            # No per-node attrs dict and no DERIVED_FROM edge:
            # neither affects expansion (DERIVED_FROM is skipped
            # there) or evidence picking (file targets are not
            # artifacts). Node id/type/name are unchanged.
            return self.add_node(
                item.id, KIND_NODE.get(item.kind), item.name,
                getattr(item, "revision", "working-tree"))
        node = self.add_node(item.id, KIND_NODE.get(item.kind), item.name,
                             getattr(item, "revision", "working-tree"),
                             path=getattr(item, "path", ""),
                             line=getattr(item, "line", 0))
        if getattr(item, "path", "") and item.kind in ("code", "test"):
            self.add_node(item.path, "File", item.path, node.revision)
            self.add(item.id, item.path, "DERIVED_FROM", 1.0,
                      f"defined in {item.path}:{item.line}")
        return node

    def add(self, source, target, kind, confidence=1.0, evidence="",
            status="promoted", provenance=None, revision="working-tree",
            source_type=None, target_type=None):
        # Fast path (exact-preserving, large-repo ledger): canonical
        # kind, default provenance/status/revision, both nodes known
        # and no Requirement canonicalisation needed.
        if kind in EDGE_TYPES and status == "promoted" \
                and provenance is None and revision == "working-tree" \
                and source in self.nodes and target in self.nodes \
                and not (kind in ("IMPLEMENTS", "VERIFIES")
                         and self.nodes[source].type == "Requirement"):
            if not self.compact_mode:
                edge = self._edge_index.get(
                    (source, target, kind, status))
                if edge is not None:
                    if confidence > edge.confidence:
                        edge.confidence = confidence
                    return edge
            edge = Edge(source, target, kind, confidence,
                        "" if self.compact_mode else evidence,
                        status, "deterministic", revision)
            if not self.compact_mode:
                self.edges.append(edge)
                self._edge_index[(source, target, kind, status)] = edge
            self.outgoing[source].append(edge)
            self.incoming[target].append(edge)
            return edge
        kind = ALIASES.get(str(kind).lower(), str(kind).upper())
        if kind not in EDGE_TYPES:
            raise ValueError(f"unknown edge type {kind!r}")
        if provenance is None:
            provenance = "heuristic" if status == "candidate" else "deterministic"
        if provenance not in PROVENANCE:
            raise ValueError(f"unknown provenance {provenance!r}")
        src_node = self.nodes.get(source)
        if kind in ("IMPLEMENTS", "VERIFIES") and src_node is not None \
                and src_node.type == "Requirement":
            source, target = target, source
            source_type, target_type = target_type, source_type
        # Dedupe via index, keep strongest. Linear scan of outgoing
        # made full-repo graph builds quadratic (file/test hubs).
        if not self.compact_mode:
            edge = self._edge_index.get((source, target, kind, status))
            if edge is not None:
                edge.confidence = max(edge.confidence, confidence)
                return edge
        self.add_node(source, source_type, revision=revision)
        self.add_node(target, target_type, revision=revision)
        # Canonical direction for a not-yet-added Requirement source.
        if kind in ("IMPLEMENTS", "VERIFIES") \
                and self.nodes[source].type == "Requirement":
            source, target = target, source
            if not self.compact_mode:
                edge = self._edge_index.get(
                    (source, target, kind, status))
                if edge is not None:
                    edge.confidence = max(edge.confidence, confidence)
                    return edge
        edge = Edge(source, target, kind, confidence,
                    "" if self.compact_mode else evidence,
                    status, provenance, revision)
        if not self.compact_mode:
            self.edges.append(edge)
            self._edge_index[(source, target, kind, status)] = edge
        self.outgoing[source].append(edge)
        self.incoming[target].append(edge)
        return edge

    @staticmethod
    def _active(edge):
        return edge.status == "promoted"

    def active_edges(self, kind=None):
        return [e for e in self.edges if self._active(e)
                and (kind is None or e.kind == kind)]

    def invalidate(self, node_id=None, source=None, target=None, kind=None,
                   reason="invalidated"):
        """Mark matching promoted edges stale; they stop expanding/proving."""
        count = 0
        for edge in self.edges:
            if not self._active(edge):
                continue
            if node_id and node_id not in (edge.source, edge.target):
                continue
            if source and edge.source != source:
                continue
            if target and edge.target != target:
                continue
            if kind and edge.kind != ALIASES.get(kind.lower(), kind.upper()):
                continue
            edge.status = "stale"
            edge.evidence = f"{edge.evidence} [stale: {reason}]".strip()
            count += 1
        return count

    def mark_changed(self, changed_ids, commit="working-tree"):
        """Record changed symbols; their old links go stale for re-check.

        Adds Symbol -MODIFIED_IN-> Commit. Requirement links touching a
        changed symbol are invalidated, so a changed symbol with an
        unchanged requirement surfaces as stale drift, not as support.
        """
        self.add_node(commit, "Commit", commit, commit)
        stale = 0
        for node_id in changed_ids:
            self.changed.add(node_id)
            self.add_node(node_id)
            stale += self.invalidate(node_id, reason=f"changed in {commit}")
            self.add(node_id, commit, "MODIFIED_IN", 1.0,
                     f"changed in {commit}", revision=commit)
        return stale

    def neighbours(self, start, hops=2, cap=50):
        """Active artifacts reachable within hops, capped, for impact."""
        seen, found = {start}, []
        queue = deque([(start, 0)])
        while queue and len(found) < cap:
            node, depth = queue.popleft()
            if depth == hops:
                continue
            linked = [e.target for e in self.outgoing.get(node, ()) if self._active(e)]
            linked += [e.source for e in self.incoming.get(node, ()) if self._active(e)]
            for nxt in linked:
                if nxt not in seen:
                    seen.add(nxt)
                    found.append(nxt)
                    queue.append((nxt, depth + 1))
                    if len(found) >= cap:
                        break
        return found

    def expand(self, seeds, hops=2, cap=50, decay=0.5):
        """KG recall expansion: 1-2 hops from ranked seeds, capped.

        Neighbour at hop h scores seed * decay**h * edge confidence;
        best score wins. Candidate/stale edges never expand. Expanded
        items are recall only; rerank and rules still decide.
        """
        hops = max(1, min(2, hops))
        best, frontier, added = dict(seeds), dict(seeds), 0
        for hop in range(1, hops + 1):
            nxt = {}
            for node, score in frontier.items():
                # Relevance edges only: file/commit/clause provenance
                # hubs would connect everything and drown the ranking.
                skip = {"DERIVED_FROM", "MODIFIED_IN", "CANDIDATE"}
                edges = [(e.target, e.confidence) for e in self.outgoing.get(node, ())
                         if self._active(e) and e.kind not in skip]
                edges += [(e.source, e.confidence) for e in self.incoming.get(node, ())
                          if self._active(e) and e.kind not in skip]
                edges = [(o, c) for o, c in edges
                         if self.nodes.get(o) is None
                         or self.nodes[o].type in ("Symbol", "Test", "File")]
                for other, confidence in edges:
                    value = score * (decay ** hop) * confidence
                    if value > best.get(other, 0.0):
                        if other not in best:
                            is_file = (self.nodes.get(other) is not None
                                       and self.nodes[other].type == "File")
                            if not is_file and added >= cap:
                                continue
                            if not is_file:
                                added += 1
                        best[other] = value
                        nxt[other] = max(nxt.get(other, 0.0), value)
            frontier = nxt
            if not frontier:
                break
        return sorted(
            ((k, v) for k, v in best.items()
             if self.nodes.get(k) is None
             or self.nodes[k].type != "File"),
            key=lambda item: -item[1])

    def path(self, start, goal):
        """Shortest directed active path, used as evidence chain."""
        queue, seen = deque([(start, [start])]), {start}
        while queue:
            node, route = queue.popleft()
            if node == goal:
                return route
            for edge in self.outgoing.get(node, ()):
                if self._active(edge) and edge.target not in seen:
                    seen.add(edge.target)
                    queue.append((edge.target, route + [edge.target]))
        return []

    def structural_findings(self):
        """Deterministic KG rules over active edges.

        test_gap: implemented requirement with no VERIFIES/COVERS path
        from any test to its symbol or to the requirement itself.
        stale_drift: changed symbol whose requirement link went stale
        while the requirement itself did not change.
        """
        findings = []
        verified = {e.target for e in self.active_edges("VERIFIES")}
        covered = {e.target for e in self.active_edges("COVERS")}
        for edge in self.active_edges("IMPLEMENTS"):
            symbol, req = edge.source, edge.target
            if symbol not in verified and symbol not in covered \
                    and req not in verified:
                findings.append({"kind": "test_gap", "requirement": req,
                                 "symbol": symbol,
                                 "reason": "no VERIFIES path to test"})
        for edge in self.edges:
            if edge.status != "stale" or edge.kind != "IMPLEMENTS":
                continue
            if edge.source in self.changed and edge.target not in self.changed:
                findings.append({"kind": "stale_drift",
                                 "requirement": edge.target,
                                 "symbol": edge.source,
                                 "reason": "symbol changed, requirement unchanged"})
        # Dedupe identical findings from parallel edges.
        unique = {tuple(sorted(f.items())): f for f in findings}
        return list(unique.values())
