from collections import defaultdict, deque

from models import Edge


class Graph:
    """Knowledge graph: explicit typed links, separate from retrieval."""

    def __init__(self):
        self.edges = []
        self.outgoing = defaultdict(list)
        self.incoming = defaultdict(list)

    def add(self, source, target, kind, confidence=1.0, evidence="",
            status="promoted"):
        edge = Edge(source, target, kind, confidence, evidence, status)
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

    def expand(self, seeds, hops=2, cap=50, decay=0.5):
        """KG expansion of ranked seeds: 1-2 hop neighbours, scored.

        seeds is a list of (id, score). A neighbour found at hop h gets
        seed_score * decay**h * edge confidence; the best score wins.
        At most cap new ids are added. Returns ranked (id, score) list
        including the seeds. This is recall expansion, not evidence by
        itself: expanded items still go through rerank and rules.
        """
        best = dict(seeds)
        frontier = dict(seeds)
        added = 0
        for hop in range(1, hops + 1):
            nxt = {}
            for node, score in frontier.items():
                # Candidate (retrieval) edges never expand as evidence.
                edges = [(e.target, e.confidence) for e in self.outgoing[node]
                         if e.status == "promoted"]
                edges += [(e.source, e.confidence) for e in self.incoming[node]
                          if e.status == "promoted"]
                for other, confidence in edges:
                    value = score * (decay ** hop) * confidence
                    if value > best.get(other, 0.0):
                        if other not in best:
                            if added >= cap:
                                continue
                            added += 1
                        best[other] = value
                        nxt[other] = max(nxt.get(other, 0.0), value)
            frontier = nxt
            if not frontier:
                break
        return sorted(best.items(), key=lambda item: -item[1])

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
