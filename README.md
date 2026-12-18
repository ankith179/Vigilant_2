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

As of 17 Dec 2026 late, after dev-only tuning (coverage gate,
char-trigram dense, symbol candidates, KG reserve 2/8/4, identity
and deletion gating; hyperparameters swept on dev only):

- Pooled dev exact-match: **152/172 = 88.4%** (round1 18/21,
  fresh 27/31, hard paraphrased 36/40, extra 30/30, round7-dev
  41/50; tuning set, not proof)
- Fresh round-7 held-out, run once after freeze, 60 cases from
  stdlib projects unused in rounds 1-6 (ast, dis, doctest,
  optparse, pathlib, platform, sysconfig, tempfile):
  **52/60 = 86.7%** exact, Recall@10 86.5%, Wilson95
  [75.8%, 93.1%]; KG off 71.7%, KG delta +15.0 points.
  Previous round-6 held-out was 72.5%.
- Real GitHub full-repo corpus (`realworld.py`, requirement from
  docstring, whole repo as corpus, scenario mutations; labels
  provisional): dev repos requests 26/40, click 24/40, dateutil
  23/37, boltons 18/25. Sealed held-out repos run once:
  more-itertools 31/50, attrs 27/47, flask 20/30, pooled
  **78/127 = 61.4%**. Missing/stub code in a full repo is the
  weak class (0-4/10 per repo): sibling implementations satisfy
  the requirement textually. This is the honest real-world gap.
- Scenario suite: dev 98/98, held-out **96/98**; scenario labels
  are provisional, not frozen gold
- Bench C01-C36: **36/36** with KG on
- **90% and 95% targets: not reached** on fresh held-out
  (86.7% snippet corpus, 61.4% full-repo GitHub). The 95% gate
  needs a frozen set of 300+ cases, two reviewers and held-out
  projects. Tuning happens on dev only; held-out is never
  tuned on. MiniLM embeddings were tested on dev and rejected
  for the default: slower locally, no clean exact win.

## Test

```bash
python3 -m pip install pytest
python3 -m pytest tests -q
python3 main.py bench
python3 main.py scenarios
```

On Windows use `py` instead of `python3`.
