# Vigilant

LLM and RAG enhanced agentic framework for continuous software
traceability and consistency assurance across requirements, code and tests.

Target: 95% decision exact-match on a frozen held-out test set.
Current honest result is not 95% yet. See evaluation notes in the repo plans.

## Idea

- Knowledge graph is the core: requirement to code to test links.
- Hybrid retrieval: BM25 plus dense embeddings later, fused and reranked.
- Deterministic rules give the final decision, LLM only helps judge clauses.
- Evidence for every finding: file, line, revision, related requirement and test.
- Editor use is local first: open a folder, index locally, see affected
  artifacts and possible errors on save. Python core, Rust indexer later.

## Run

```bash
python main.py demo
python main.py eval
python -m pytest -q
```

Optional API, if FastAPI is installed:

```bash
uvicorn app:app --reload
```

## Layout

Short human file names, Python only for code.

- `main.py` command line entry
- `app.py` small API
- `config.py` settings from environment
- `models.py` artifact and finding records
- `store.py` SQLite storage
- `parser.py` Python AST and requirement parsing
- `graph.py` knowledge graph
- `retrieval.py` BM25 search
- `rules.py` deterministic decision rules
- `agents.py` simple investigation flow
- `diagnostics.py` static check helpers
- `evaluation.py` exact match and recall metrics
