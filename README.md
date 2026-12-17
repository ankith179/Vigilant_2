# Vigilant

LLM and RAG enhanced agentic framework for continuous software
traceability and consistency assurance across requirements, code and tests.

Target: 95% decision exact-match on a frozen held-out test set.
Current honest result is not 95% yet. See "Measured so far" below.

## Idea

- Knowledge graph is the core, typed and separate from retrieval:
  nodes Requirement, Clause, Symbol, Test, File, Commit, Diagnostic;
  edges IMPLEMENTS, VERIFIES, CALLS, DEPENDS_ON, MODIFIED_IN, COVERS,
  DERIVED_FROM, each with provenance (deterministic, heuristic or llm;
  llm edges are never upgraded) and revision. Stale edges are
  invalidated on change and never expand or prove. Structural rules:
  implemented requirement with no VERIFIES path is a test gap; changed
  symbol with unchanged requirement is stale drift. Expansion is
  1-2 hops, capped at 50.
- Retrieval: AST chunks (function/class/method, symbol + docstring +
  calls header), stemmed clause-level BM25 plus a small dense
  hash-embedding bonus (real embeddings only when
  VIGILANT_EMBED_MODEL is set and importable, hash fallback), KG
  expansion from top-20 seeds, code/test kind interleaving in the
  ranking head, then a deterministic lexical rerank. The rerank is
  NOT a cross-encoder model; it scores incoming rank, symbol overlap
  including compound substrings and acronyms, clause coverage,
  phrase overlap, exact numbers and rare-word overlap.
- Retrieval edges are candidate status only, never coverage evidence;
  promoted links need req-id mention, real calls, transitive
  req->code->test, or a criterion test calling subject-matching code.
- Deterministic rules give the final decision (headline plus four
  axes: trace, consistency, test_obligation, contract_authority).
  The LLM judge runs only when rules abstain, cites real evidence,
  and returns strict JSON; otherwise the finding stays unresolved.
- Confidence estimates P(all four axes correct). Below 0.55 the
  finding is marked abstained. Abstaining never changes the strict
  decision; it only feeds selective accuracy, reported separately.
- Evidence for every finding: file, line, revision, related
  requirement and test.
- Editor use is local first: open a folder, index locally, see
  affected artifacts and possible errors on save. Python core,
  Rust indexer later.

## Agents, RAG, LLM, evidence, human levels

11 agents, each one stage in `agents.py` (`AGENTS` registry):
requirement (clauses, obligation), code (AST symbols, calls, stubs),
test (criterion tests, missing tests), retrieval (RAG evidence),
graph (typed KG, expansion, stale edges), traceability (promoted vs
candidate links), consistency (four-axis rules), diagnostics (static,
type, dependency, safety), change impact (only on changed symbols),
evidence (verify spans, reconcile disagreement, optional LLM judge),
report (evidence, human level, notification, change preview).
Conditional routing: change impact only with changed symbols, LLM
only on unresolved or abstained findings, report always last.
Unsupported claims without evidence are rejected in reconciliation.

RAG in `retrieval.py`: AST chunks are searched by clause-level BM25
plus dense vectors (signed hash embeddings by default, real
embeddings only when VIGILANT_EMBED_MODEL is set and importable),
then KG counterparts complete code/test evidence in reserved slots,
then deterministic lexical rerank. Retrieval proposes candidates
only; promoted KG links and rules decide. RAG does not generate the
answer by itself.

LLM in `llm.py`: local Ollama, qwen3:8b default, qwen3:14b GPU
config, temperature 0, seed 0, context 16384 tokens, evidence budget
12000 chars, timeout 30s, strict JSON with four axes and cited
evidence ids. Enable with VIGILANT_USE_LLM=1. Timeout, invalid JSON
or unknown evidence id falls back to unresolved. No API key, no
secrets, no code execution from model output, no auto edit.

Evidence checked per finding (`report.py`, `models.py`): requirement,
code and test file, line, symbol, revision, KG path, decision axes,
confidence, diagnostics and agent trace. Human levels: L0 auto
proven supported high confidence, L1 notify information, L2 review
contradicted warning, L3 approve suggested test or fix before
anything runs or changes, L4 manual unresolved or conflict.
Notifications carry evidence, KG path, agents, suggested change
preview and auto_edit false. Suggested changes are previews only;
a human approves every test run and every code change.

## Run

```bash
python main.py demo
python main.py eval                      # tiny synthetic ladder demo
python main.py eval path/to/cases.jsonl  # baseline ladder on cases
python main.py bench                     # C01-C36 fixtures
python -m pytest -q                      # or run test functions directly
```

Local web page, standard library only, plain human UI:

```bash
python app.py
# open http://127.0.0.1:8000
```

Upload project zip or files, or paste requirement, code and test.
Choose qwen3:8b or qwen3:14b only. Results show evidence table,
agent list and status, human review buttons for L2 review, L3
approve change or test, and L4 manual unresolved. Download local
run instructions from the page. No auto edit.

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
bm25+rerank       0.908  1.000  0.900     0.992       0.992    0.990      0.833     0.198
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

KG ablation, matched arms on identical cases. Freeze-120: KG off
(bm25+rerank) and KG on (bm25+kg+rerank) tie at Recall@10 0.908,
complete@10 0.900, axis-exact 0.992; nDCG@10 0.741 off vs 0.743 on.
The rerank masks the KG on this synthetic set. Before rerank the KG
helps: bm25 to bm25+kg lifts Recall@10 0.237 to 0.338, complete@10
0.000 to 0.200, axis-exact 0.300 to 0.425. So KG value is shown
pre-rerank and in structure, not yet end-to-end after rerank, and
not on held-out gold.

KG expansion no longer re-sorts the ranking (that demoted gold the
rerank had placed: fresh-dev Recall@10 0.858 off vs 0.765 on). The
pre-expansion head is preserved verbatim for 6 slots and KG
counterparts of the top-4 head items enter 4 reserved, kind-balanced
slots, tuned on dev splits only. Dev after the fix: heldout-dev
Recall@10 0.607 to 0.714, complete@10 0.500 to 0.714; fresh-dev
0.858 to 0.926 and 0.778 to 0.889; freeze-120 tied, no demotion.
Fresh round-4 held-out (`python heldout.py round4`, 40 cases from
argparse/configparser/glob/random/tarfile, projects unused in
rounds 1-3, run once, provisional one-author labels, not gold):
KG off Recall@10 0.781, complete@10 0.688, axis-exact 0.500;
KG on 0.875, 0.875, 0.675. Delta +0.094 / +0.188 / +0.175.

C01-C36 benchmark (`python main.py bench`, KG on and off): KG on
pass=36 partial=0 fail=0, link precision/recall/F1 0.969/0.989/0.979
(TP 93, FP 3, FN 1). KG off pass=30 partial=4 fail=2, link F1 0.042
(TP 2, FP 0, FN 92; direct req-id links only). Delta: pass +6,
link F1 +0.937 on authored fixtures, several of them KG-specific
(indirect test, multi-hop, stale edge, dependency, invalidation),
so this localizes function, not field accuracy. Partial is not pass.
Baseline decision match: rules-only 0.111, BM25 0.972, hybrid 1.000,
graph 1.000; dense and multi-agent not-run, never scored. Runtime
cases run controlled fixtures in a subprocess with timeout, resource
limits, no inherited secrets and sockets disabled; that is a safety
net for verify clicks, not a container sandbox for untrusted code.

## Layout

Short human file names, Python only for code. No notebooks, no .env.

- `main.py` command line entry, demo and ladder eval
- `app.py` plain local web page, upload, evidence, human review
- `config.py` settings from environment
- `models.py` artifact and finding records
- `store.py` SQLite storage
- `parser.py` AST chunking, clause splitting, requirement parsing
- `graph.py` typed KG, provenance, stale invalidation, structural
  rules, 1-2 hop capped expansion
- `retrieval.py` clause BM25 and deterministic lexical rerank
- `rules.py` deterministic decision rules, confidence, abstain
- `agents.py` 11 agents, conditional routing, dedupe, reconciliation
- `llm.py` Ollama qwen3 judge, strict JSON, fallback unresolved
- `report.py` evidence, human levels L0-L4, notification, previews
- `heldout.py` held-out real-code evaluation rounds
- `diagnostics.py` static/type/dependency checks, sandboxed runner,
  performance timing, tool-failure fallback
- `reader.py` read-only git commits, diff and commit detection
- `evaluation.py` exact match, recall, P@k/MRR/nDCG, Wilson CI,
  SHA-256 manifest, leakage checks, selective, ECE, baseline ladder
- `benchmark.py` C01-C36 fixtures, link P/R/F1, baselines
- `tests/test_basic.py` tests
