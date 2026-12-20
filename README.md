# Vigilant

Local-first traceability and change-impact checker for
requirements, code and tests. Retrieval proposes, the knowledge
graph links, deterministic rules decide, a local LLM judges only
unresolved findings, and a human approves. Nothing is auto-edited.

Target: 95% decision exact-match on frozen held-out gold.
**Not reached yet.** See Accuracy.

## Download and run on your system

You need Python 3.11 or newer. No API key, no `.env` file.

1. Download the whole project: on GitHub open
   https://github.com/ankith179/Vigilant_2 , click **Code**,
   then **Download ZIP**, and unzip it.
   Or clone it:

   ```bash
   git clone https://github.com/ankith179/Vigilant_2.git
   cd Vigilant_2
   ```

2. Optional virtual environment and dependencies. The web page
   and CLI run on the Python standard library alone; these
   packages only add LangGraph wiring and serving options.

   Windows (PowerShell):

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   py -m pip install -r requirements.txt
   ```

   Linux / Mac:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python3 -m pip install -r requirements.txt
   ```

3. Run the web page, then open http://127.0.0.1:8000

   Windows: `py app.py`
   Linux / Mac: `python3 app.py`

   Upload a project zip or files, or paste requirement, code and
   test. Step 4 is the live change demo: pick a scenario, edit
   the after code or API, and see frontend and backend impact in
   both directions, decision before and after, and human level.

4. Or run the CLI:

   ```bash
   python3 main.py demo        # sample findings
   python3 main.py bench       # C01-C36 bench, KG on/off
   python3 main.py scenarios   # 196 scenario checks
   python3 main.py overview    # entities, chains, ER diagram
   python3 main.py reverse path/to/project --out graph-out
   python3 main.py stores      # database adapter status
   python3 main.py check .     # optional Ruff/mypy/Bandit
   ```

   On Windows use `py` instead of `python3`.

### Optional: local LLM (Ollama)

Rules decide without it. For the unresolved-only judge, install
Ollama from https://ollama.com , then:

```bash
ollama pull qwen3:8b     # default, CPU friendly
ollama pull qwen3:14b    # optional, GPU
```

Tick "Use local Ollama LLM judge only if unresolved" in the web
page, or set `VIGILANT_USE_LLM=1` for the CLI. Timeout or invalid
output falls back to unresolved. No cloud call is made.

### Optional: Rust indexer

Python is the main language. `indexer/` is a small std-only Rust
file indexer and is not required to run Vigilant. With Rust
installed: `cargo build --release --manifest-path indexer/Cargo.toml`

### Optional: vector DB and Neo4j

Defaults need neither. `requirements-optional.txt` lists Chroma,
FAISS and the Neo4j driver; `adapters.py` falls back to local
stores when a package or server is missing. Neo4j settings come
from `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` environment
variables only. Export Cypher with `python3 main.py cypher`.

### Optional: Docker, Postgres, diagnostics, auth, webhook

Ported selectively from the old Vigilant; all off by default and
none changes decisions.

- Docker: `docker build -t vigilant .` then
  `docker run --rm -p 8000:8000 vigilant`, or
  `docker compose up --build`. Plain Python run still works.
- Postgres: set `VIGILANT_POSTGRES_DSN` and install
  `psycopg[binary]` (in `requirements-optional.txt`). Without
  either, SQLite is used and kept. `docker compose --profile
  postgres up` starts a database; the app image itself has no
  psycopg, so it falls back to SQLite until you add the driver.
- Diagnostics: `python3 main.py check .` runs Ruff, mypy and
  Bandit only if already installed (`pip install ruff mypy
  bandit`); missing tools report unavailable, never pass.
  Config is in `pyproject.toml`.
- Auth: set `VIGILANT_API_TOKEN` to require header
  `X-Vigilant-Token` (or Bearer token) on POST endpoints.
  Unset means local open, as before.
- Webhook: set `VIGILANT_WEBHOOK_SECRET` to enable
  `POST /webhook/github` with GitHub HMAC signature checking.
  Events are recorded in memory for human review; nothing is
  auto-edited.

## System architecture

```text
Upload / paste / editor change
        |
        v
Parser + Reader          AST and declaration chunks, git, files
        |
        v
Store + Knowledge Graph  SQLite edges + JSON documents, typed
        |                links with provenance and revision
        v
Retrieval (RAG)          clause BM25 + dense hash/MiniLM vectors
        |                + KG expansion + deterministic rerank
        v
LangGraph, 11 agents     requirement, code, test, retrieval,
        |                graph, traceability, consistency,
        |                diagnostics, change impact, evidence,
        |                report
        v
Rules decide             four axes; LLM judge only if unresolved
        |
        v
Human levels             L0 auto, L1 notify, L2 review,
        |                L3 approve, L4 manual
        v
Report / web page        evidence, KG path, impact, ER diagram
```

Live change analysis (`live.py`) runs this flow on before and
after snapshots and diffs them: changed files and entities, KG
relations added or removed (changed links go stale), impact
upstream (who uses the changed thing: frontend, tests) and
downstream (what it calls: backend, data), route breaks, broken
references after a rename, ER before and after, decision and
human level before and after.

## Code flow

1. `parser.py` chunks code into artifacts with symbol, calls and
   route headers; `reader.py` walks folders and git.
2. `agents.py` builds the call graph, retrieves evidence per
   requirement, adds promoted or candidate links.
3. `workflow.py` runs the 11 agents as a LangGraph StateGraph
   when installed, identical sequential nodes otherwise.
4. `rules.py` decides supported, contradicted or unresolved on
   four axes. `llm.py` asks Ollama only when rules abstain.
5. `report.py` attaches evidence, KG path, human level and a
   change preview. `app.py` serves the local web page;
   `live.py` powers the live change demo.

## Components

| File | Work |
|---|---|
| `main.py`, `app.py`, `live.py` | CLI, web page, live change demo |
| `parser.py`, `reader.py` | Code/requirement parsing, file and git reading |
| `graph.py`, `store.py` | Typed knowledge graph, SQLite store |
| `documents.py` | JSON document store, layers, chains, ER diagrams |
| `retrieval.py` | BM25 + dense vectors + KG expansion + rerank |
| `agents.py`, `workflow.py` | 11 agents, LangGraph wiring |
| `rules.py`, `diagnostics.py` | Decision rules, static checks |
| `llm.py` | Optional Ollama judge, strict JSON, evidence cited |
| `report.py`, `models.py`, `config.py` | Evidence, human levels, types, settings |
| `reverse.py` | Reverse engineering: architecture, call graph, graph exports |
| `adapters.py` | Optional Chroma/FAISS vector and Neo4j adapters |
| `benchmark.py`, `evaluation.py`, `heldout.py`, `scenarios.py` | Bench, ladders, held-out and scenario evaluation |
| `indexer/` | Optional Rust indexer only |
| `tests/` | Unit and scenario tests |

## Databases

Both are kept, neither needs a server:

- Relational: SQLite (`vigilant.db`, `store.py`), artifacts and
  KG edges tables.
- Non-relational: JSON document store
  (`vigilant-documents.json`, `documents.py`), one document per
  project with nested entities and relations, ER diagram export.
  This is a local JSON store, not Neo4j or MongoDB.
- Vectors are in memory by default (hash embeddings; MiniLM only
  when configured). Chroma/FAISS and Neo4j are optional adapters
  with local fallback.

## Stacks tested

Parsing, KG links, ER and frontend to api to backend to data
impact chains are tested for Python, Java Spring, ASP.NET C#,
MERN (React, Express, Mongoose), HTML/CSS and portfolio sites,
including real GitHub projects (MERN shopping list, Spring REST
guide, ASP.NET RealWorld, React portfolio, MDN frontend,
psf/requests). Decision accuracy on Java, ASP.NET and MERN is
not benchmarked yet; parsers are declaration level, not full
compilers, and name-based linking can over-connect large
projects. Impact lists are review candidates, not proof.

## Accuracy, honest

As of 18 Dec 2026, after dev-only tuning (asserted-identity
bonus, coverage gate 0.70, header weight 0, KG preserve 4 /
reserve 8 / seeds 2, pick 4 per kind, retrieve limit 100;
hyperparameters swept on dev only, held-out never tuned on):

- Pooled dev exact-match: **199/222 = 89.6%** (round1 19/21,
  fresh 29/31, hard paraphrased 36/40, extra 30/30, round7-dev
  45/50, round8-dev 40/50, round9-dev 46/50; tuning set, not proof). By scenario:
  supported 39/40, missing-test 36/40, contradicted-code
  (stub) 31/40, missing-code 26/35, vague 37/37.
- Fresh round-8 held-out, run once after freeze, 60 cases from
  stdlib projects unused in rounds 1-7 (ftplib, inspect,
  nntplib, smtplib, symtable, telnetlib): **52/60 = 86.7%**
  exact, Recall@10 86.5%, Wilson95 [75.8%, 93.1%]; KG off
  66.7%, KG delta +20.0 points. Round-7 held-out was also
  86.7% (52/60). Fresh round-9 held-out, run once after the
  weak-identity scan freeze (gettext, mailbox, poplib, wave,
  xdrlib; shelve had no mined functions): **47/60 = 78.3%**
  exact, Recall@10 87.5%, Wilson95 [66.4%, 86.9%]; KG off
  71.7%, KG delta +6.7 points. Round-to-round variance is
  large; no single round is the 95% gate.
- Real GitHub full-repo corpus (`realworld.py`, requirement from
  docstring, whole repo as corpus, scenario mutations; labels
  provisional): dev repos requests 27/40, click 24/40, dateutil
  23/37, boltons 30/40, pooled 103/157 = 65.6% (18 Dec final run). Sealed round-1 held-out repos:
  more-itertools 31/50, attrs 27/47, flask 20/30, pooled
  78/127 = 61.4%. Fresh sealed round-2 held-out repos run once
  18 Dec: urllib3 26/40, httpx 24/40, itsdangerous 7/9, pooled
  **57/89 = 64.0%**. Missing/stub code in a full repo is the
  weak class (stub 2/18, missing 8/18 in round 2): the tiny
  stub/test chunk ranks below sibling implementations. This is
  the honest real-world gap.
- Scenario suite: dev 98/98, held-out **96/98**; scenario labels
  are provisional, not frozen gold
- Bench C01-C36: **36/36** with KG on, 30 pass / 4 partial /
  2 fail with KG off
- Fresh round-10 held-out, run once after freeze (typing,
  subprocess, mailcap, filecmp, modulefinder, compileall;
  disjoint from rounds 1-9): **48/60 = 80.0%** exact,
  Recall@10 85.4%, Wilson95 [68.2%, 88.2%]; KG off 76.7%,
  KG delta +3.3 points; oracle 96.7%. CONTAINS structure
  edges (file/class/test-file) plus stub-aware counterpart
  ordering were added on dev before this run: click dev
  25/40 to 26/40, requests dev unchanged 27/40, pooled dev
  snippet 228/255 = 89.4%. Fresh sealed GitHub round-3
  (jinja, werkzeug): 53/80 = 66.2%.
- Identity fixes 18 Dec (AST criterion symbols excluding
  locals/methods/strings/stdlib imports and ordinary assertion
  words, exact-symbol and duplicate-stub identity priority,
  identity states SAME/SIBLING/STUB/NOT_FOUND/AMBIGUOUS,
  multi-target alias ambiguity, threshold-test candidate union,
  per-case logging; dev tuning only, rerank kept because pooled
  dev BM25+KG 229/255 vs +rerank 234/255): pooled dev
  **234/255 = 91.8%**, scenarios dev 98/98, held-out 97/98.
  Fresh round-11 held-out run once after freeze (graphlib,
  threading, timeit, ssl, pydoc, zipimport): **55/60 = 91.7%**
  exact, Recall@10 81.2%, Wilson95 [81.9%, 96.4%], KG off
  75.0%. Fresh round-12 held-out run once after the Gemini
  identity additions (bdb, pdb, code, webbrowser, pstats,
  profile): **49/60 = 81.7%**, Recall@10 84.4%, Wilson95
  [70.1%, 89.4%], KG off 76.7%. Round variance remains large.
  Real GitHub full-repo at the identity freeze: dev repos
  pooled 102/157 = 65.0% (stub 4/31, missing-code 17/31,
  missing-test 25/32, supported 25/32, vague 31/31); fresh
  sealed repos packaging/pluggy/markupsafe run once:
  **49/75 = 65.3%** (stub 2/15, missing-code 2/14,
  missing-test 15/16, supported 16/16, vague 14/14).
  Stub/missing in a full repo remains the weak class.
- Identity scan 18 Dec (symbol-table stub lookup with
  prefix-aware symbol match plus asserting-test overlap,
  candidate union of full-match stubs and their tests in
  pick_evidence, full-repo weak-coverage missing gate with
  strong-real-chunk guard, parser-stack overflow fallback;
  dev tuning only): real GitHub dev repos pooled
  **113/157 = 72.0%** (stub 16/31, missing-code 20/31,
  missing-test 25/32, supported 21/32, vague 31/31), up from
  102/157 = 65.0%. Fresh sealed round-4 repos idna/blinker/
  tomli run once after freeze: **26/37 = 70.3%** (stub 2/8,
  missing-code 4/7, missing-test 7/8, supported 7/8,
  vague 6/6). Small sealed n; stub/missing remains weak and
  90% full-repo is not reached.
- Identity/missing scan 19 Dec (private helpers are not
  implementing symbols, exact-name stub in another module is
  STUB not missing, unique exact-name symbol in a full repo is
  identity, distractor asserted-missing gate, absent-symbol
  missing scan, stub protection tightened; dev tuning only):
  real GitHub dev repos pooled **119/157 = 75.8%**
  (requests 32/40, click 32/40, dateutil 26/37, boltons
  29/40), up from 113/157 = 72.0%. Fresh round-13 held-out
  run once after freeze (fileinput, getopt, keyword, reprlib,
  runpy, getpass; only 16 docstring cases mined):
  **12/16 = 75.0%** exact, Recall@10 84.6%, Wilson95
  [50.5%, 89.8%], KG off 68.8%. Small n, not tuned on.
  Fresh sealed round-5 repos humanize/tabulate/rich run once
  after freeze: **39/55 = 70.9%** (stub 7/11, missing-code
  5/11, missing-test 7/11, supported 10/12, vague 10/10).
- Qualified-name/alias fixes 19 Dec (dev tuning only): real GitHub dev **128/157 = 81.5%** (requests 34/40, click 32/40, dateutil 29/37, boltons 33/40). Fresh round-14 run once: **23/32 = 71.9%**. Sealed round-6 tomlkit/marshmallow/validators run once: **60/95 = 63.2%** (missing-test 4/19 weak). Dev gain did not transfer; stable 90 not reached.
- Exact-symbol gating + stage stress 19 Dec (dev repos only,
  paired, `python3 realworld.py dev-stress`): gate on
  **125/157 = 79.6%** at every tau/gamma swept, gate off
  **128/157 = 81.5%**, BM25+KG no-rerank/no-gate 126/157,
  BM25 alone 127/157, no-KG 124/157, no-expand 119/157.
  Harmful gate pruned to opt-in (`VIGILANT_EXACT_GATE=1`).
  Frozen after: fresh round-15 **48/60 = 80.0%**, sealed
  round-7 python-dotenv/tenacity/colorama **21/31 = 67.7%**,
  each run once. Stable 90 and 95 not reached.
- Error-ledger identity fixes 19 Dec (dev tuning only, largest
  bucket first, no mixing): test-named stub identity scan plus
  docstring identity scan raised real GitHub dev to
  **144/157 = 91.7%** (tuning data). Frozen after: fresh
  round-16 **5/6** (small n), sealed round-8
  cachetools/sortedcontainers/diskcache **41/52 = 78.8%**
  (stub 11/11, missing-code 1/10), fresh round-17 **28/34 =
  82.4%**, sealed round-9 toolz/wrapt/parse same frozen code
  **41/53 = 77.4%** (missing-code 5/10). Exercised-symbol
  absent-candidate fix tried on dev, dropped dev to 124/157,
  fully reverted (hash verified). Stable 90 and 95 not reached
  on sealed real-world data; missing-code sibling confusion
  is the weak class.
- Tests: **90 passed, 10 fixture-skipped** by manual runner
  (pytest not installed in the checking environment; 88 test
  functions total, includes identity regression tests in
  tests/test_identity.py)
- **95% target: not reached.** 90% was reached on one fresh
  snippet round (round 11, 91.7%) but not round 12 (81.7%)
  and not full-repo GitHub (75.8% dev, sealed round-4 70.3%).
  Round 13 fresh was 75.0% on n=16, so stable 90% is not reached. The 95% gate
  needs a frozen set of 300+ cases, two reviewers and held-out
  projects. MiniLM embeddings were tested on dev and rejected
  for the default: slower locally, no clean exact win.
  Counterpart candidate generation was tried on dev 18 Dec and
  rejected (lowered pooled dev exact). A relevance-gated
  weak-identity scan over known criterion tests was kept: pooled
  dev unchanged at 199/222, round9-dev +1 case, realworld dev
  -1 case.

## Test

```bash
python3 -m pip install pytest
python3 -m pytest tests -q
python3 main.py bench
python3 main.py scenarios
```

On Windows use `py` instead of `python3`.

- Missing-code phrase identity (19 Dec 2026, dev tuning only;
  fresh18/sealed10 defined before tuning): sibling docstring
  word coverage is not identity, phrase sequence is. Dev
  144/157 to **152/157 = 96.8%** (tuning, missing-code 30/31).
  Fresh round 18 run once: **23/28 = 82.1%**. Sealed round 10
  (arrow/babel/phonenumbers) run once: **109/120 = 90.8%**
  (missing-code 19/24). One sealed round above 90, provisional
  protocol labels; stable 90 and 95 gold not reached.
- Stable-90 validation (19 Dec 2026, no tuning; sealed11 and
  fresh19 defined before the run, frozen sealed10 code, each
  run once): sealed round 11 (markdown 37/40, mistune 31/32,
  sqlparse 29/37) **97/109 = 89.0%** (Wilson 81.7 to 93.6;
  missing-code 15/21 weak). Fresh round 19 **46/60 = 76.7%**
  (Wilson 64.6 to 85.6; only nturl2path/stat/trace/turtle
  mined cases). Pooled sealed10+11 is 206/229 = 90.0%, but
  that pooling is post hoc. Stable 90 does not hold; one
  sealed round above 90 remains the honest claim. No tuning
  on sealed10, sealed11, or fresh19.
- Missing-code exact-phrase widening (19 Dec 2026, dev only;
  sealed12/fresh20 defined before tuning): present dev
  phrase 1.0 on all 64 supported/missing-test cases,
  missing-code at most 0.889 except identical sibling, so
  exact-phrase absence replaces phrase below 0.8 and an
  asserted sibling no longer blocks. Dev unchanged
  152/157 = 96.8% (tuning). Sealed round 12
  (funcy/jsonpickle/pyparsing) run once: **98/111 = 88.3%**
  (missing-code 19/22). Fresh round 20 run once:
  **13/14 = 92.9%**, small n, only os/crypt mined. Stable
  90 across sealed rounds (90.8, 89.0, 88.3) and 95 gold
  still not reached.
- Docstring identity full-text + phrase (19 Dec 2026, dev
  only; sealed13/fresh21 defined before tuning): first-line
  docstring reading diluted multi-line docstrings and word
  coverage tied siblings; full docstring, score
  (coverage+phrase)/2. Dev **154/157 = 98.1%** (tuning,
  missing-test 32/32). Distractor harness pre-fix: full
  152/157, BM25 alone 153/157 (one case, no prune), no
  expand/union 150/157. Fresh round 21 run once:
  **48/60 = 80.0%**. Sealed round 13
  (inflection/pathspec/charset-normalizer) run once:
  **70/84 = 83.3%** (parser unicode crash on
  charset-normalizer fixed generically, that repo then run
  once, others not rerun). Stable 90 across sealed rounds
  (90.8, 89.0, 88.3, 83.3) and 95 gold still not reached.
- Paraphrase robustness + MiniLM (19 Dec 2026, dev only;
  sealed14/fresh22 defined before tuning): strong generic
  synonym paraphrase dropped dev to **111/157 = 70.7%**
  (supported 13/32, missing-test 13/32), phrase identity
  false-fired missing on present gold. Synonym-canonical
  phrase/content/symbol matching raised paraphrase dev to
  **133/157 = 84.7%** (supported 28/32, missing-test
  22/32), verbatim dev unchanged **154/157**. MiniLM
  separation on paraphrased dev: present best-docstring
  cosine median 0.66, missing-code median 0.38; semantic
  guard at 0.5 in missing-phrase scan, only when an
  embedder is configured, not default. Sealed round 14
  (cerberus/voluptuous/cattrs) run once: **77/87 = 88.5%**.
  Fresh round 22 run once: **41/60 = 68.3%**, KG delta 0.
  Stable 90 across sealed rounds (90.8, 89.0, 88.3, 83.3,
  88.5) and 95 gold still not reached.
- Leave-one-rule audit + paraphrase missing-test (19 Dec 2026,
  dev only; sealed15/fresh23 defined before tuning): paired
  rule ablation on verbatim dev 154/157 showed vague,
  stub_candidate, missing_phrase_identity and doc_identity
  load-bearing, most other rules neutral on this cohort.
  Strong paraphrase dev was 127/157 (missing-test 19/32) and
  removing missing_phrase_identity gained +5 there. Root
  cause: synonym lookup used unstemmed keys on stemmed tokens
  (provided -> provid, never canonicalised to given).
  Stem-aware canonicalisation raised strong paraphrase dev to
  **145/157 = 92.4%** (missing-test 31/32), verbatim dev
  unchanged 154/157, tests 99 passed. Sealed round 15 run
  once: **20/24 = 83.3%** (small n, missing-code 1/4). Fresh
  round 23 run once: **46/60 = 76.7%**, KG delta -1 case.
  Stable 90 and 95 gold still not reached.
- Paraphrase action-verb canonicalisation (19 Dec 2026 night,
  dev ledger only; sealed16/fresh24 defined before tuning,
  not run in this pass): paraphrase errors classified,
  largest tied buckets action-verb synonym false-fire and
  deleted distractor hijack, 3 each of 12. The action gate
  looked up raw "record" (paraphrase of write) in
  synonym-canonical code content, so format_help,
  write_heading and write_text false-fired unresolved.
  Canonicalising the action verb and synonyms through the
  stem-aware synonym map raised strong paraphrase dev
  **145/157 to 148/157 = 94.3%**, verbatim dev unchanged
  **154/157**, tests 101 passed, bench KG on 36/36,
  scenarios 195/196. A docstring-header identity candidate
  was screened and reverted (verbatim cached 153/157).
  Stable 90 and 95 gold still not reached.
- Larger sealed16 + fresh24 (19 Dec 2026 night): sealed16
  (pydantic/fastapi/redis-py, limit 40/repo) run after freeze:
  **68/99 = 68.7%** (pydantic 24/40, fastapi 18/19, redis-py
  26/40; missing-code 6/20, missing-test 11/20). Fastapi
  yielded 19 candidates, so n=99, one below the n>=100 target.
  First attempt timed out with no scores; exact-preserving
  graph/cache optimisation (dev identical 154/157) completed it,
  no tuning on sealed. Fresh24 run once: **43/56 = 76.8%**,
  KG delta +4 cases. Stable 90 and 95 gold still not reached.
- Large-corpus definition table (19 Dec 2026 night; sealed17/
  fresh25 defined before tuning): cached definition table with
  executable function definitions only, asserted-by and
  test-named indexes; class chunks/stubs/references do not count
  as implementations; exact-docstring executable definition
  decides supported vs missing-test with relaxed margin, and an
  asserted/test-named symbol with no executable definition is
  missing-code. Dev 154/157 unchanged, dev-large (limit
  200/repo, n=386) 368/386 to 370/386 (missing-code 72/76).
  Tests 104 passed. Fresh round 25 run once: 40/48 = 83.3%,
  KG delta +4 cases, Recall@10 91.0%. Sealed17 result in ledger.
- Sealed17 (aiohttp/tornado/sqlalchemy, defined before
  tuning): 96/120 = 80.0% (missing-code 20/24, missing-test
  16/24, supported 15/24); timeout/restart run history in
  ERROR_LEDGER.md. Stable 90 and 95 gold not reached.
- Supported/missing-test exact-definition guard (20 Dec 2026,
  dev only; sealed18/fresh26 defined before tuning):
  dev-large (limit 200/repo, n=386) supported/missing-test
  errors all had a clear exact-docstring gold definition
  hijacked by absent/stub scans on a test local variable
  (prep_req, stream) or protocol stub (read). A scan symbol
  that is not test-named no longer preempts a clear
  exact-docstring executable definition; a test-named stub
  still wins. Dev-large 370/386 to 374/386 (supported
  80/80, missing-test 77/78), dev 154/157 unchanged, tests
  107 passed. Fresh round 26 run once: 45/60 = 75.0%
  (KG delta +2 cases, Recall@10 91.7%). Sealed round 18
  (starlette/uvicorn/sanic) run once: 71/78 = 91.0%
  (Wilson 82.6 to 95.6; supported 15/17, missing-test
  16/16). Second sealed round above 90, smaller n;
  stable 90 and 95 gold still not reached.
- Contradicted/missing-code stub-before-deleted (20 Dec
  2026, dev only; sealed19/fresh27 defined before tuning):
  dev-large contradicted errors (7) were all judged
  missing axes; 5 were deleted-scan hijacks on a test
  local/attribute while a clear test-named stub candidate
  sat in the corpus. Present stub identity now outranks
  the absent distractor (same score/margin gates, scan
  order only). Dev-large 374/386 to 379/386 (contradicted
  74/76, missing-code 72/76), dev 154/157 unchanged,
  tests 109 passed. Fresh round 27 run once: 45/60 =
  75.0% (KG delta +2 cases, Recall@10 90.6%). Sealed
  round 19 (celery/scrapy/paramiko, limit 40/repo) run
  once: 95/120 = 79.2% (Wilson 71.1 to 85.5; celery
  21/40, scrapy 35/40, paramiko 39/40; contradicted
  22/24, missing-code 15/24, missing-test 16/24,
  supported 18/24). Stable 90 and 95 gold still not
  reached.
- Missing-code asserted-only absent pool (20 Dec 2026, dev
  only; sealed20/fresh28 defined before tuning): descriptive
  test names no longer enter the definition-table absent
  pool as symbols, only criterion-asserted symbols do, and
  a strong absent candidate (test-named and asserted, clear
  margin) outranks an exact-symbol asserted sibling.
  Dev-large 379/386 to 380/386 (missing-code 73/76), dev
  154/157 unchanged, tests 111 passed. Fresh round 28 run
  once: 23/28 = 82.1% (small n, KG delta 0, Recall@10
  97.8%). Sealed round 20 (gunicorn/gevent/eventlet, limit
  40/repo) run once: 107/120 = 89.2% (Wilson 82.3 to 93.6;
  gunicorn 30/40, gevent 39/40, eventlet 38/40;
  missing-code 17/24). Stable 90 and 95 gold still not
  reached.
- Remaining dev-large errors, unasserted stub sibling
  (20 Dec 2026, dev only; sealed21/fresh29 defined before
  tuning): dev-large remaining 6 errors are mostly
  indistinguishable sibling docstrings (identical or
  exact-phrase tie, including lstrip/lstrip_iter with the
  same requirement text) and weak stub identity below gate
  (slugify, ordinalize; sole asserted-stub uniqueness is a
  protocol artifact, not used). One error was separable:
  unasserted stub sibling add_header claimed for missing
  add_headers on word match alone, while every
  stub_identity candidate with an asserting test on
  dev-large was gold and every unasserted candidate
  (add_header, protocol stub read) was a sibling. A stub
  no criterion test asserts is no longer linked identity.
  Dev-large 380/386 to 381/386 (missing-code 74/76), dev
  154/157 unchanged, tests 113 passed. Fresh round 29 run
  once: 38/50 = 76.0% (KG delta +2 cases, Recall@10
  91.2%). Sealed round 21 (dnspython/pyflakes/
  pycodestyle, limit 40/repo; pyflakes yielded 18, n=98)
  run once: 91/98 = 92.9% (Wilson 86.0 to 96.5;
  dnspython 36/40, pyflakes 18/18, pycodestyle 37/40;
  missing-code 16/19). Third sealed round above 90;
  stable 90 and 95 gold still not reached.
- Prefix test-naming stub identity (20 Dec 2026, dev-ledger
  tuning): slugify (score 0.308, test_slugify_backslash) and
  ordinalize (0.786) were below the stub-candidate gate
  because the requirement names neither symbol.
  Prefix-named asserted stub was gold in 66/76 contradicted
  dev-large cases and present in no other scenario, so exact
  and prefix test naming now earn the same 0.6 bonus, gates
  unchanged. Dev 156/157, dev-large 383/386 (contradicted
  76/76), tests 115 passed. Fresh round 30 run once:
  37/48 = 77.1% (KG delta -2, Recall@10 93.6%). Sealed
  round 22 (twisted/sphinx/ipython, large repos, limit
  40/repo) run once: 112/120 = 93.3% (Wilson 87.4 to 96.6;
  twisted 33/40, sphinx 39/40, ipython 40/40; missing-code
  19/24). Fourth sealed round above 90; stable 90 and 95
  gold still not reached.
- Large sealed23 validation (20 Dec 2026, no rule change):
  dev-large remaining 3 errors are indistinguishable sibling
  docstrings (from_key_val_list, rstrip, lstrip_iter), no
  honest gate separates them. Exact-preserving runtime
  optimisations only, dev-large identical 383/386. Fresh
  round 31 run once: 20/24 = 83.3% (small n, KG delta 0).
  Sealed round 23 (django/pytest/black, large repos, limit
  40/repo) run once: 86/120 = 71.7% (Wilson 63.0 to 79.0;
  django 23/40, pytest 23/40, black 40/40; supported
  14/24, missing-code 11/24, missing-test 13/24). Stable
  90 and 95 gold still not reached.
- Very-large dev stress, clear exact verdict first (20 Dec
  2026, dev-ledger tuning): burned sealed23 repos showed all
  48 supported/missing-test cases had a clear exact-docstring
  gold definition yet only 27/48 were exact, because
  deleted/stub scans ran first and some unrelated stub is
  always test-named in a 43k-chunk corpus (dummy hijacked
  get_registered_model). A clear exact definition now decides
  before those scans unless a strong picked-evidence stub or
  named-missing identity exists. Dev 156/157 and dev-large
  383/386 unchanged (identical verdict sha), tests 117
  passed, bench 36/36, scenarios 195/196. Fresh round 32 run
  once: 44/60 = 73.3% (KG delta +2, Recall@10 87.5%).
  Sealed round 24 (ansible/moto/prefect, very large repos,
  limit 40/repo; airflow replaced by moto before any run
  after its clone filled the /tmp cache; a parallel attempt
  was OOM-killed with no scores, then run sequential once):
  82/120 = 68.3% (Wilson 59.6 to 76.0; ansible 30/40, moto
  26/40, prefect 26/40; supported 23/24, missing-test
  19/24, missing-code 5/24, contradicted 11/24). Stable 90
  and 95 gold still not reached.

- Very-large missing-code/contradicted, ambiguous stub name
  (20 Dec 2026, dev-ledger tuning): burned sealed23 repos,
  black missing/contradicted 16/16, pytest 9/16; generic stub
  name func (22 copies) hijacked 5 missing-code cases.
  Placeholder or many-copy cross-module stub names are no
  longer identity unless the requirement names the symbol or
  the test shares its module. Dev 156/157 unchanged, tests
  119 passed, bench 36/36, scenarios 195/196. Fresh round 33
  run once: 30/34 = 88.2% (KG delta 0). Sealed round 25
  (zulip/wagtail/frappe, very large repos, limit 40/repo;
  timeout attempts with no scores disclosed in ledger) run
  once: 110/120 = 91.7% (Wilson 85.3 to 95.4; zulip 33/40,
  wagtail 39/40, frappe 38/40; missing-code 18/24). Stable
  90 and 95 gold still not reached.
- Sealed26 very-large partial, no rule change (20 Dec 2026,
  dev ledger only; sealed26/fresh34 defined before tuning):
  burned sealed23 dev black 40/40, pytest 38/40, both errors
  exact-docstring siblings with no honest separating gate; a
  widened absent-symbol guard screened on dev fixed neither
  and was reverted. Tests 119 passed, bench 36/36 KG on,
  scenarios 195/196. Fresh round 34 run once: 30/37 = 81.1%
  (KG delta 0, Recall@10 86.7%). Sealed round 26
  (homeassistant/superset/saleor, very large repos, limit
  40/repo) run once sequentially: saleor 38/40, superset
  32/40 (missing-code 1/8), homeassistant (79676 code and
  86221 test chunks) OOM-killed in graph build with no score,
  including after exact-preserving cache-cap reductions
  validated identical on dev. Partial total 70/80 = 87.5%
  (Wilson 78.5 to 93.1; missing-code 8/16), not a 120-case
  round. Stable 90 and 95 gold still not reached.
- Memory-scale missing-code dev, sealed27 (20 Dec 2026,
  sealed27/fresh35 defined before tuning): dev 156/157
  reproduced, sole missing-code error identical sibling
  docstring, no decision rule changed. Exact-preserving
  memory cuts: slots dataclasses, compact sparse vector
  arrays, streaming Search build, lower cache caps;
  synthetic 80k-chunk peak RSS 831 MB to 551 MB. A linear
  vector lookup from compacting made dense retrieval
  quadratic; bisect fix validated identical dev verdict
  hash. Tests 121 passed. Fresh round 35 run once: 2/3
  (tiny n, only two modules mined). Sealed round 27
  (netbox/paperless/indico, limit 40/repo; restart and
  timeout attempts with no scores disclosed in ledger)
  run once sequentially: 116/120 = 96.7% (Wilson 91.7 to
  98.7; netbox 39/40, paperless 40/40, indico 37/40;
  missing-code 21/24). One round above 95 on provisional
  protocol labels is not the 95 gold target and stable 90
  across rounds is still not claimed.
- Sealed28 very large + fresh36 (20 Dec 2026, defined
  before tuning, no decision-rule change): fresh round 36
  run once 45/60 = 75.0% (KG delta +3 cases). Sealed
  round 28 (airflow/nova/sentry, limit 40/repo) is
  partial: nova completed 39/40 = 97.5% (Wilson 87.1 to
  99.6; contradicted 7/8, other scenarios 8/8). Airflow
  (33,948 code / 69,467 test chunks) OOM-killed full and
  batch attempts with no complete score; exact-preserving
  compact-graph/compact-counter/token-intern/cache-clear
  cuts validated identical on dev (156/157, same verdict
  hash, 122 tests passed) let it run in resumable
  per-case batches (batch_run.py), still incomplete at
  writing, so no airflow score is pooled. Sentry was
  load-counted only. Round 28 is nova only, not a
  120-case round. Descriptive sealed average over 26
  reported cohorts: 1920/2340 = 82.1% case-weighted,
  81.6% unweighted. Stable 90 and 95 gold not reached.
- Small/medium stratum round 29 + fresh37 (20 Dec 2026,
  defined before tuning, no rule change): fresh37 run
  once 8/8 (tiny n, only three modules mined). Sealed29
  (typer/falcon/flake8, pre-declared small/medium stratum,
  limit 40/repo) run once: 118/120 = 98.3% (Wilson 94.1
  to 99.5; typer 40/40, falcon 40/40, flake8 38/40).
  Stratum result only, not an overall average and not
  stable 90 across strata. Monitoring average over 27
  reported cohorts: 2038/2460 = 82.8% case-weighted,
  82.2% unweighted. Stable 90 and 95 gold not reached.
