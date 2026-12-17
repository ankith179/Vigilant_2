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
- Retrieval edges are candidate status only, never coverage evidence;
  promoted links need req-id mention, real calls, transitive
  req->code->test, or a criterion test calling subject-matching code.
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
python main.py bench                     # C01-C36 fixtures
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
rules-only        0.000  0.000  0.000     0.250       0.417    1.000      0.083     0.178
bm25              0.237  1.000  0.000     0.300       0.492    0.172      0.775     0.662
bm25+kg           0.338  1.000  0.200     0.425       0.600    0.310      0.833     0.568
bm25+kg+rerank    0.908  1.000  0.900     0.992       0.992    0.990      0.833     0.198
oracle            1.000  1.000  1.000     1.000       1.000    1.000      0.833     0.206
```

Honest reading: axis-exact rose from 0.250 to 0.992 on this
provisional synthetic set after structural rules landed (candidate-only
retrieval edges, identity deletion, signed polarity, criterion-test and
stale-limit checks). This is NOT 95% reached: labels are provisional,
templates are regular, and the rules were debugged against this same
set, so the score is inflated. It proves the mechanisms work on
template cases, nothing about held-out real repositories. Wilson 95%
for rerank axis-exact is [0.954, 0.999] on n=120 provisional cases.
Next steps stay: two-reviewer gold labels, real repository cases, a
clause judge, and calibration fitted on labelled dev data.

C01-C36 benchmark (`python main.py bench`): pass=24 partial=7 fail=5,
partial not counted as pass. Link precision/recall/F1 = 0.989.
Baseline decision match: rules-only 0.111, BM25 0.972, hybrid
(BM25+KG+rerank) 1.000, graph 1.000; dense and multi-agent are
not-run (not implemented), never scored. Fails are test execution,
runtime exception, performance regression, agent disagreement and
git commit detection; partials include stale-edge invalidation,
syntax/type, dependency, duplicate findings and tool failure.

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
- `evaluation.py` exact match, recall, P@k/MRR/nDCG, Wilson CI,
  SHA-256 manifest, leakage checks, selective, ECE, baseline ladder
- `benchmark.py` C01-C36 fixtures, link P/R/F1, baselines
- `tests/test_basic.py` tests
