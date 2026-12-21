# Vigilant

Local-first traceability and change-impact checker for
requirements, code and tests. Retrieval proposes, the knowledge
graph links, deterministic rules decide, a local LLM judges only
unresolved findings, and a human approves. Nothing is auto-edited.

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
   test. Step 4 is the live change demo: pick an example, edit
   the after code or API, and see frontend and backend impact in
   both directions, decision before and after, and human level.

4. Or run the CLI:

   ```bash
   python3 main.py demo        # sample findings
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
| `indexer/` | Optional Rust indexer only |
| `tests/` | Unit tests |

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

## Supported stacks

Parsing, KG links, ER diagrams and frontend to api to backend to
data impact chains cover Python, Java Spring, ASP.NET C#, MERN
(React, Express, Mongoose), HTML/CSS and portfolio sites.
Parsers are declaration level, not full compilers, and
name-based linking can over-connect large projects. Impact lists
are review candidates, not proof.

## Agents

Eleven agents run with conditional routing: requirement, code,
test, retrieval, graph, traceability, consistency, diagnostics,
change impact, evidence and report. Retrieval proposes candidate
evidence, the knowledge graph links it, deterministic rules
decide, and the optional local LLM judges only unresolved
findings. Unsupported claims without evidence are rejected.

## RAG and knowledge graph

Retrieval is hybrid: clause-level BM25 plus dense vectors,
knowledge-graph expansion in reserved slots, and deterministic
reranking. Retrieval output is candidate evidence only. The
typed knowledge graph is the core structure: requirement, clause,
symbol, test, file, commit and diagnostic nodes with typed edges,
provenance and revision. Changed links are marked stale.

## LLM

Optional and local only: Ollama Qwen3 8B by default, Qwen3 14B
for GPU systems, selected in the web page. Temperature is fixed,
output must be strict JSON citing evidence ids, and timeout or
invalid output falls back to unresolved. Rules decide without
the LLM. No cloud call is made.

## Evidence

Every finding carries its decision axes, confidence, requirement,
code and test evidence with file, line and symbol, revision,
knowledge-graph path, diagnostics and agent trace. Missing
evidence is reported as unresolved, not filled in.

## Human levels

- L0: automatic, proven finding, no action needed.
- L1: notify, information only.
- L2: review the warning and its evidence.
- L3: approve a suggested change or test run before anything
  runs or changes.
- L4: manual decision on an unresolved finding.

Notifications carry the requirement, decision, confidence, human
level, evidence, KG path and a suggested change preview.
Nothing is auto-edited.

## Editor and local use

Run `python3 app.py` and open http://127.0.0.1:8000 . Upload a
project zip or files, or paste requirement, code and test, then
run the analysis and review evidence and human level in the
page. The live change demo compares before and after snapshots
and shows frontend and backend impact in both directions. The
same flow runs from the CLI with `python3 main.py demo`. The
whole project downloads as a zip or clone and runs locally; no
account, API key or `.env` file is needed.

## Requirements

- Python 3.11 or newer for the web page and CLI, standard
  library only.
- `requirements.txt` adds optional LangGraph wiring and serving
  options.
- `requirements-optional.txt` adds optional Chroma, FAISS,
  Neo4j and Postgres drivers, all with local fallback.
- Optional Ollama with Qwen3 8B or 14B for the unresolved-only
  judge.
- Optional Rust toolchain for the `indexer/` file indexer.

## File structure

```text
main.py        CLI entry point
app.py         local web page
live.py        live change-impact demo
parser.py      code and requirement parsing
reader.py      file and git reading
graph.py       typed knowledge graph
store.py       SQLite store
documents.py   JSON document store and ER diagrams
retrieval.py   hybrid RAG retrieval and reranking
agents.py      eleven agents and routing
workflow.py    LangGraph wiring, sequential fallback
rules.py       deterministic decision rules
diagnostics.py static and runtime checks
llm.py         optional Ollama judge
report.py      evidence and human-level reporting
models.py      shared types
config.py      settings
reverse.py     reverse engineering and graph exports
adapters.py    optional vector and Neo4j adapters
indexer/       optional Rust indexer
tests/         unit tests
```
