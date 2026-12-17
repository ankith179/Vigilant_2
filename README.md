# Vigilant

LLM and RAG enhanced agentic framework for continuous software
traceability and consistency assurance across requirements, code and tests.

Target: 95% decision exact-match on a frozen held-out test set.
Current honest result is not 95% yet. See "Measured so far" below.

## Idea

- Knowledge graph is the core: requirement to code to test links, plus
  code-to-code and test-to-code call edges used for 1-2 hop expansion.
- Retrieval: AST chunks (function/class/method, symbol + docstring +
  calls header), clause-level BM25 queries, KG expansion, then a
  deterministic lexical rerank. The rerank is NOT a cross-encoder
  model; it scores symbol overlap, clause coverage, phrase overlap,
  exact numbers and rare-word overlap. A real cross-encoder can
  replace it later behind the same function.
- Deterministic rules give the final decision (headline plus four
  axes: trace, consistency, test_obligation, contract_authority).
  LLM only helps judge clauses later; it never overrides rules alone.
- Confidence estimates P(all four axes correct). Below 0.55 the
  finding is marked abstained. Abstaining never changes the strict
  decision; it only feeds selective accuracy, reported separately.
- Evidence for every finding: file, line, revision, related
  requirement and test.
- Editor use is local first: open a folder, index locally, see
  affected artifacts and possible errors on save. Python core,
  Rust indexer later.

## Run

```bash
python main.py demo
python main.py eval                      # tiny synthetic ladder demo
python main.py eval path/to/cases.jsonl  # baseline ladder on cases
python -m pytest -q                      # or run test functions directly
```

Optional API, if FastAPI is installed:

```bash
uvicorn app:app --reload
```

## Measured so far

Baseline ladder on the freeze-100 candidate set (120 synthetic cases,
provisional labels, NOT gold, no two-reviewer adjudication yet).
Corpus is all 120 cases' code/test chunks, so retrieval beats
distractors from other cases. These numbers prove nothing about real
accuracy; they only show the ladder works and where it is weak.

```text
rung              R@10   R@50  compl@10  axis-exact  consist  selective  coverage  ECE
rules-only        0.000  0.000  0.000     0.083       0.417    0.000      0.000     0.539
bm25              0.237  1.000  0.000     0.275       0.417    0.225      0.592     0.379
bm25+kg           0.329  1.000  0.183     0.292       0.417    0.239      0.558     0.361
bm25+kg+rerank    0.908  1.000  0.900     0.250       0.425    0.198      0.842     0.471
oracle            1.000  1.000  1.000     0.250       0.500    0.250      0.667     0.358
```

Honest reading: rerank lifts complete-evidence Recall@10 to 0.900,
but strict four-axis exact-match is 0.250 even with oracle retrieval,
so the decision rules are the bottleneck, not retrieval. Selective
accuracy is not yet better than strict, so confidence is not yet
useful for abstention. Gap to 95% is about 70 points on this
provisional set. Next steps are in the 95% plan: two-reviewer gold
labels, real repository cases, a clause judge, and calibration fitted
on labelled dev data.

## Layout

Short human file names, Python only for code. No notebooks, no .env.

- `main.py` command line entry, demo and ladder eval
- `app.py` small API
- `config.py` settings from environment
- `models.py` artifact and finding records
- `store.py` SQLite storage
- `parser.py` AST chunking, clause splitting, requirement parsing
- `graph.py` knowledge graph and 1-2 hop expansion
- `retrieval.py` clause BM25 and deterministic lexical rerank
- `rules.py` deterministic decision rules, confidence, abstain
- `agents.py` retrieval flow: BM25, KG expansion, rerank, decide
- `diagnostics.py` static check helpers
- `evaluation.py` exact match, recall, selective, ECE, baseline ladder
- `tests/test_basic.py` tests
