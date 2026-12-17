from collections import defaultdict, deque

from models import Edge


class Graph:
    """Knowledge graph: explicit typed links, separate from retrieval."""

    def __init__(self):
        self.edges = []
        self.outgoing = defaultdict(list)
        self.incoming = defaultdict(list)

    def add(self, source, target, kind, confidence=1.0, evidence=""):
        edge = Edge(source, target, kind, confidence, evidence)
        self.edges.append(edge)
        self.outgoing[source].append(edge)
        self.incoming[target].append(edge)
        return edge

    def neighbours(self, start, hops=2):
        """Artifacts reachable within hops, for change impact."""
        seen = {start}
        queue = deque([(start, 0)])
        found = []
        while queue:
            node, depth = queue.popleft()
            if depth == hops:
                continue
            linked = [e.target for e in self.outgoing[node]]
            linked += [e.source for e in self.incoming[node]]
            for nxt in linked:
                if nxt not in seen:
                    seen.add(nxt)
                    found.append(nxt)
                    queue.append((nxt, depth + 1))
        return found

    def path(self, start, goal):
        """Shortest directed path, used as evidence chain."""
        queue = deque([(start, [start])])
        seen = {start}
        while queue:
            node, route = queue.popleft()
            if node == goal:
                return route
            for edge in self.outgoing[node]:
                if edge.target not in seen:
                    seen.add(edge.target)
                    queue.append((edge.target, route + [edge.target]))
        return []
