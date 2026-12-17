import sqlite3

from models import Artifact, Edge


class Store:
    """Small SQLite store for artifacts and graph edges."""

    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute(
            "create table if not exists artifacts "
            "(id text primary key, kind text, name text, text text, "
            "path text, line int, revision text)"
        )
        self.db.execute(
            "create table if not exists edges "
            "(source text, target text, kind text, confidence real, evidence text, "
            "status text, provenance text, revision text)"
        )
        for column in ("provenance", "revision"):  # older stores
            try:
                self.db.execute(f"alter table edges add column {column} text")
            except sqlite3.OperationalError:
                pass

    def add_artifact(self, item: Artifact):
        self.db.execute(
            "insert or replace into artifacts values (?, ?, ?, ?, ?, ?, ?)",
            (item.id, item.kind, item.name, item.text, item.path, item.line, item.revision),
        )
        self.db.commit()

    def add_edge(self, edge: Edge):
        self.db.execute(
            "insert into edges values (?, ?, ?, ?, ?, ?, ?, ?)",
            (edge.source, edge.target, edge.kind, edge.confidence,
             edge.evidence, edge.status, edge.provenance, edge.revision),
        )
        self.db.commit()

    def artifacts(self, kind=None):
        if kind:
            rows = self.db.execute(
                "select * from artifacts where kind = ?", (kind,)
            ).fetchall()
        else:
            rows = self.db.execute("select * from artifacts").fetchall()
        return [Artifact(*row) for row in rows]

    def edges(self):
        rows = self.db.execute(
            "select source, target, kind, confidence, evidence, status, "
            "coalesce(provenance, 'deterministic'), "
            "coalesce(revision, 'working-tree') from edges").fetchall()
        return [Edge(*row) for row in rows]
