"""Optional vector-DB and Neo4j adapters, with honest fallbacks.

Checked 2026-12-17: Vigilant had no vector database and no Neo4j.
Dense vectors lived in memory in `retrieval.py` (signed hash
embeddings, MiniLM only when configured), the relational store is
SQLite (`store.py`) and the non-relational store is a local JSON
document database (`documents.py`). Both of those stay, always.

This module adds optional adapters only, no heavy install:

- Vector store interface: `add(id, text, vector, metadata)` /
  `search(vector, limit)` / `count()` / `status()`.
  Backends: `memory` (default, in-process cosine, always works),
  `chroma` (only if the `chromadb` package is installed),
  `faiss` (only if `faiss` + `numpy` are installed).
  `open_vector_store()` falls back to memory and says why; it never
  downloads an embedding model, callers pass vectors explicitly
  (e.g. hash vectors or MiniLM rows from `retrieval.py`).
- Neo4j adapter: only if the `neo4j` driver is installed AND a
  server answers at NEO4J_URI (default bolt://127.0.0.1:7687).
  Otherwise `sync_or_fallback()` writes the same overview to the
  JSON document store (and the caller keeps SQLite), reporting
  `backend: fallback` with the reason. Password comes from
  NEO4J_PASSWORD env only and is never printed or stored.
- Cypher export: ER/KG overview -> deterministic `.cypher` text
  (constraints + MERGE nodes/relations) that can be pasted into
  Neo4j Browser later, server or no server.

Nothing here decides a finding; retrieval proposes, KG links,
rules decide, exactly as before.
"""
import json
import math
import os
import re


class AdapterUnavailable(RuntimeError):
    """Optional backend package missing or server not answering."""


def _dense(vector, dim=None):
    """Sparse dict or dense sequence -> dense list of floats."""
    if isinstance(vector, dict):
        size = dim or (max(vector) + 1 if vector else 0)
        out = [0.0] * size
        for index, value in vector.items():
            if 0 <= int(index) < size:
                out[int(index)] = float(value)
        return out
    return [float(value) for value in vector]


def _cosine(left, right):
    size = max(len(left), len(right))
    dot = sum((left[i] if i < len(left) else 0.0)
              * (right[i] if i < len(right) else 0.0)
              for i in range(size))
    norm = (math.sqrt(sum(v * v for v in left))
            * math.sqrt(sum(v * v for v in right)))
    return dot / norm if norm else 0.0


class MemoryVectorStore:
    """In-memory vector store; the always-available fallback."""

    backend = "memory"

    def __init__(self):
        self.rows = {}  # id -> (text, dense vector, metadata)

    def add(self, item_id, text, vector, metadata=None):
        self.rows[str(item_id)] = (text or "", _dense(vector),
                                   dict(metadata or {}))

    def add_many(self, rows):
        for row in rows:
            self.add(*row)

    def search(self, vector, limit=10):
        query = _dense(vector)
        scored = [(item_id, _cosine(query, row[1]), row[0], row[2])
                  for item_id, row in self.rows.items()]
        scored.sort(key=lambda item: -item[1])
        return [{"id": item_id, "score": score, "text": text,
                 "metadata": metadata}
                for item_id, score, text, metadata in scored[:limit]]

    def count(self):
        return len(self.rows)

    def status(self):
        return {"backend": self.backend, "available": True,
                "count": self.count(),
                "note": "in-memory cosine, no server, no persistence"}


class ChromaVectorStore:
    """Chroma adapter; needs `pip install chromadb`, nothing else.

    Embeddings are passed explicitly, so Chroma never downloads its
    default embedding model. Local persistent dir when path is set,
    ephemeral in-process client otherwise.
    """

    backend = "chroma"

    def __init__(self, path=None, collection="vigilant"):
        try:
            import chromadb
        except ImportError as error:
            raise AdapterUnavailable(
                "chromadb package not installed "
                "(optional: pip install chromadb)") from error
        client = (chromadb.PersistentClient(path=path) if path
                  else chromadb.EphemeralClient())
        self.collection = client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"})
        self.path = path

    def add(self, item_id, text, vector, metadata=None):
        self.collection.upsert(
            ids=[str(item_id)], documents=[text or ""],
            embeddings=[_dense(vector)],
            metadatas=[{k: str(v) for k, v in (metadata or {}).items()}
                       or {"id": str(item_id)}])

    def add_many(self, rows):
        for row in rows:
            self.add(*row)

    def search(self, vector, limit=10):
        if not self.count():
            return []
        result = self.collection.query(
            query_embeddings=[_dense(vector)],
            n_results=min(limit, self.count()))
        out = []
        for item_id, distance, text, metadata in zip(
                result["ids"][0], result["distances"][0],
                result["documents"][0], result["metadatas"][0]):
            out.append({"id": item_id, "score": 1.0 - distance,
                        "text": text, "metadata": metadata or {}})
        return out

    def count(self):
        return self.collection.count()

    def status(self):
        return {"backend": self.backend, "available": True,
                "count": self.count(), "path": self.path,
                "note": "chromadb installed, explicit embeddings"}


class FaissVectorStore:
    """FAISS adapter; needs `pip install faiss-cpu numpy`.

    IndexFlatIP over L2-normalised vectors = cosine search.
    Ids/text/metadata stay in Python lists beside the index.
    """

    backend = "faiss"

    def __init__(self, dim=None):
        try:
            import faiss
            import numpy
        except ImportError as error:
            raise AdapterUnavailable(
                "faiss package not installed "
                "(optional: pip install faiss-cpu)") from error
        self._faiss, self._numpy = faiss, numpy
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim) if dim else None
        self.rows = []  # (id, text, metadata) in index order

    def _normalised(self, vector):
        row = self._numpy.asarray([_dense(vector, self.dim)],
                                  dtype="float32")
        self._faiss.normalize_L2(row)
        return row

    def add(self, item_id, text, vector, metadata=None):
        dense = _dense(vector)
        if self.index is None:
            self.dim = len(dense)
            self.index = self._faiss.IndexFlatIP(self.dim)
        self.index.add(self._normalised(dense))
        self.rows.append((str(item_id), text or "",
                          dict(metadata or {})))

    def add_many(self, rows):
        for row in rows:
            self.add(*row)

    def search(self, vector, limit=10):
        if not self.rows:
            return []
        scores, indexes = self.index.search(
            self._normalised(vector), min(limit, len(self.rows)))
        out = []
        for score, index in zip(scores[0], indexes[0]):
            if index < 0:
                continue
            item_id, text, metadata = self.rows[index]
            out.append({"id": item_id, "score": float(score),
                        "text": text, "metadata": metadata})
        return out

    def count(self):
        return len(self.rows)

    def status(self):
        return {"backend": self.backend, "available": True,
                "count": self.count(), "dim": self.dim,
                "note": "faiss IndexFlatIP cosine, in-process"}


def open_vector_store(backend=None, path=None):
    """(store, status); falls back to memory, never raises for a
    missing optional package. Backend from argument or
    VIGILANT_VECTOR_DB (memory|chroma|faiss), path from argument or
    VIGILANT_VECTOR_PATH (Chroma persistence dir)."""
    backend = (backend or os.getenv("VIGILANT_VECTOR_DB")
               or "memory").strip().lower()
    path = path or os.getenv("VIGILANT_VECTOR_PATH") or None
    if backend in ("memory", "in-memory", "inmemory", ""):
        store = MemoryVectorStore()
        return store, store.status()
    try:
        if backend == "chroma":
            store = ChromaVectorStore(path=path)
        elif backend == "faiss":
            store = FaissVectorStore()
        else:
            raise AdapterUnavailable(
                f"unknown vector backend {backend!r} "
                "(use memory, chroma or faiss)")
    except Exception as error:  # missing package or bad config
        store = MemoryVectorStore()
        status = store.status()
        status.update({"requested": backend, "fallback": True,
                       "reason": str(error)})
        return store, status
    return store, store.status()


# --- Neo4j (optional) + Cypher export -------------------------------

def _label(text, fallback="Entity"):
    """Safe Cypher label/relation type from a kind string."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(text or "")).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = fallback + cleaned
    return cleaned[:1].upper() + cleaned[1:]


def _cypher_value(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return "'" + str(value).replace("\\", "\\\\") \
        .replace("'", "\\'").replace("\n", "\\n") + "'"


def cypher_export(overview):
    """Deterministic Cypher for an ER/KG overview document.

    Accepts the dict from documents.build_overview(). Labels come
    from entity kind, relation types from relation kind, both
    sanitised; all values are escaped string/number literals.
    Safe to paste into Neo4j Browser or cypher-shell later.
    """
    entities = sorted(overview.get("entities", []),
                      key=lambda doc: doc["id"])
    relations = sorted(overview.get("relations", []),
                       key=lambda rel: (rel["source"], rel["kind"],
                                        rel["target"]))
    project = overview.get("project", "project")
    lines = [f"// Vigilant ER/KG export: {project}",
             "// Relational SQLite + JSON document store remain the",
             "// local source of truth; this is an optional Neo4j copy.",
             "CREATE CONSTRAINT vigilant_entity_id IF NOT EXISTS "
             "FOR (n:Entity) REQUIRE n.id IS UNIQUE;"]
    for doc in entities:
        props = {"id": doc["id"], "kind": doc.get("kind", ""),
                 "name": doc.get("name", ""),
                 "layer": doc.get("layer", ""),
                 "path": doc.get("path", ""),
                 "line": doc.get("line", 0),
                 "text_preview": doc.get("text_preview", ""),
                 "project": project}
        rendered = ", ".join(f"{key}: {_cypher_value(value)}"
                             for key, value in props.items())
        lines.append(f"MERGE (n:Entity:{_label(doc.get('kind'))} "
                     f"{{id: {_cypher_value(doc['id'])}}}) "
                     f"SET n += {{{rendered}}};")
    known = {doc["id"] for doc in entities}
    for rel in relations:
        if rel["source"] not in known or rel["target"] not in known:
            continue
        props = {"status": rel.get("status", "promoted"),
                 "provenance": rel.get("provenance", "deterministic"),
                 "confidence": rel.get("confidence", 1.0),
                 "evidence": rel.get("evidence", "")}
        rendered = ", ".join(f"{key}: {_cypher_value(value)}"
                             for key, value in props.items())
        lines.append(
            f"MATCH (a:Entity {{id: {_cypher_value(rel['source'])}}}), "
            f"(b:Entity {{id: {_cypher_value(rel['target'])}}}) "
            f"MERGE (a)-[r:{_label(rel.get('kind'), 'RELATED').upper()}]"
            f"->(b) SET r += {{{rendered}}};")
    return "\n".join(lines) + "\n"


class Neo4jAdapter:
    """Optional Neo4j sync; driver + running server both required.

    Config from env: NEO4J_URI (default bolt://127.0.0.1:7687),
    NEO4J_USER (default neo4j), NEO4J_PASSWORD (no default, never
    printed). Any failure raises AdapterUnavailable with the reason;
    callers use sync_or_fallback() to keep working locally.
    """

    backend = "neo4j"

    def __init__(self, uri=None, user=None, password=None,
                 timeout=3.0):
        self.uri = uri or os.getenv("NEO4J_URI",
                                    "bolt://127.0.0.1:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self._password = (password if password is not None
                          else os.getenv("NEO4J_PASSWORD", ""))
        self.timeout = timeout
        self._driver = None

    def _connect(self):
        if self._driver is not None:
            return self._driver
        try:
            from neo4j import GraphDatabase
        except ImportError as error:
            raise AdapterUnavailable(
                "neo4j driver not installed "
                "(optional: pip install neo4j)") from error
        try:
            driver = GraphDatabase.driver(
                self.uri, auth=(self.user, self._password),
                connection_timeout=self.timeout)
            driver.verify_connectivity()
        except Exception as error:
            raise AdapterUnavailable(
                f"Neo4j server not answering at {self.uri}: "
                f"{type(error).__name__}") from error
        self._driver = driver
        return driver

    def status(self):
        try:
            self._connect()
        except AdapterUnavailable as error:
            return {"backend": self.backend, "available": False,
                    "uri": self.uri, "reason": str(error),
                    "fallback": "json-document + sqlite (both kept)"}
        return {"backend": self.backend, "available": True,
                "uri": self.uri, "user": self.user,
                "note": "server answering, sync available"}

    def sync(self, overview):
        """MERGE every entity/relation; returns counts written."""
        driver = self._connect()
        project = overview.get("project", "project")
        with driver.session() as session:
            session.run("CREATE CONSTRAINT vigilant_entity_id "
                        "IF NOT EXISTS FOR (n:Entity) "
                        "REQUIRE n.id IS UNIQUE")
            for doc in overview.get("entities", []):
                session.run(
                    f"MERGE (n:Entity:{_label(doc.get('kind'))} "
                    "{id: $id}) SET n += $props",
                    id=doc["id"],
                    props={"id": doc["id"], "kind": doc.get("kind", ""),
                           "name": doc.get("name", ""),
                           "layer": doc.get("layer", ""),
                           "path": doc.get("path", ""),
                           "line": doc.get("line", 0),
                           "text_preview": doc.get("text_preview", ""),
                           "project": project})
            written = 0
            known = {d["id"] for d in overview.get("entities", [])}
            for rel in overview.get("relations", []):
                if rel["source"] not in known \
                        or rel["target"] not in known:
                    continue
                session.run(
                    "MATCH (a:Entity {id: $source}), "
                    "(b:Entity {id: $target}) "
                    f"MERGE (a)-[r:"
                    f"{_label(rel.get('kind'), 'RELATED').upper()}]"
                    "->(b) SET r += $props",
                    source=rel["source"], target=rel["target"],
                    props={"status": rel.get("status", "promoted"),
                           "provenance": rel.get("provenance",
                                                 "deterministic"),
                           "confidence": rel.get("confidence", 1.0),
                           "evidence": rel.get("evidence", "")})
                written += 1
        return {"backend": self.backend, "available": True,
                "entities": len(overview.get("entities", [])),
                "relations": written, "project": project}

    def close(self):
        if self._driver is not None:
            self._driver.close()
            self._driver = None


def sync_graph(overview, document_store=None, neo4j=None):
    """Sync overview to Neo4j if truly available, else fallback.

    Fallback writes the overview document into the JSON document
    store (non-relational); SQLite relational rows are the caller's
    existing path and are never removed. Either way the result
    names the backend that actually stored the data.
    """
    adapter = neo4j or Neo4jAdapter()
    try:
        return adapter.sync(overview)
    except AdapterUnavailable as error:
        reason = str(error)
    finally:
        adapter.close()
    if document_store is not None:
        project = overview.get("project", "project")
        document_store.data["projects"][project] = overview
        document_store.save()
    return {"backend": "fallback", "available": False,
            "requested": "neo4j", "reason": reason,
            "stored_in": "json-document (non-relational); "
                         "sqlite relational store kept as-is",
            "entities": len(overview.get("entities", [])),
            "relations": len(overview.get("relations", [])),
            "project": overview.get("project", "project")}


def store_status():
    """Honest status of every store, optional ones included."""
    _, vector = open_vector_store()
    return {
        "relational": {"backend": "sqlite", "available": True,
                       "note": "store.py artifacts + edges, always kept"},
        "non_relational": {"backend": "json-document",
                           "available": True,
                           "note": "documents.py, always kept"},
        "vector": vector,
        "neo4j": Neo4jAdapter().status(),
    }


if __name__ == "__main__":
    print(json.dumps(store_status(), indent=2))
