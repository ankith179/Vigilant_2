"""Simple local web page for Vigilant. Plain HTML, no fancy design.

Run locally:
    python app.py
Then open http://127.0.0.1:8000

Upload a project zip or files, or paste requirement, code and test.
Results show evidence, agents, and human levels. L2 means review,
L3 means approve a change or test before anything runs, L4 means
manual decision for unresolved findings. Nothing is auto edited.
"""
import base64
import html
import io
import json
import zipfile

from agents import AGENTS, investigate
from parser import parse_python, parse_requirements

MODELS = ("qwen3:8b", "qwen3:14b")
REVIEWS = {}


def page():
    agents = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{html.escape(role)}</td>"
        f"<td>{html.escape(where)}</td><td class='status'>ready</td></tr>"
        for name, role, where in AGENTS)
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Vigilant</title>
<style>
body{{font-family:Arial,sans-serif;margin:24px;color:#222;max-width:1100px}}
h1{{font-size:24px}} h2{{font-size:17px;margin-top:26px}}
textarea{{width:100%;height:110px}} input,select,button{{margin:4px 0;padding:6px}}
table{{border-collapse:collapse;width:100%;margin:8px 0}}
th,td{{border:1px solid #bbb;padding:6px;text-align:left;vertical-align:top}}
th{{background:#eee}} .box{{border:1px solid #bbb;padding:12px;margin:12px 0}}
.small{{color:#555;font-size:13px}} button{{cursor:pointer}}
</style></head><body>
<h1>Vigilant</h1>
<p>Check requirements, code and tests. Evidence first, human decides.</p>
<p><a href="/local.txt">Download local run instructions</a> |
<a href="/package.json">Package info</a></p>

<div class="box"><h2>1. Project</h2>
<label>Upload project zip <input id="zip" type="file" accept=".zip"></label><br>
<label>Or upload files <input id="files" type="file" multiple></label>
<p class="small">Python, Markdown and text files are read locally.
.env files are skipped. Nothing is uploaded to a server outside this machine.</p>
</div>

<div class="box"><h2>2. Or paste</h2>
<label>Requirement<textarea id="requirement">REQ-001 The system must validate payment request and record audit</textarea></label>
<label>Code<textarea id="code">def handle_payment(request):
    validate_payment(request)
    record_audit(request)
    return True</textarea></label>
<label>Test<textarea id="test">def test_handle_payment():
    assert handle_payment("ok") is True</textarea></label>
</div>

<div class="box"><h2>3. Run</h2>
<label>Model
<select id="model"><option>qwen3:8b</option><option>qwen3:14b</option></select>
</label>
<label><input id="use_llm" type="checkbox"> Use local Ollama LLM judge
only if unresolved</label><br>
<button onclick="runAnalysis()">Run analysis</button>
<span id="message"></span>
</div>

<h2>Results</h2><div id="results">No results yet.</div>

<h2>Agents</h2>
<table><tr><th>Agent</th><th>Work</th><th>Where it works</th><th>Status</th></tr>
{agents}</table>

<h2>Human levels</h2>
<table><tr><th>Level</th><th>Meaning</th><th>Human action</th></tr>
<tr><td>L0</td><td>Auto proven</td><td>No action</td></tr>
<tr><td>L1</td><td>Notify</td><td>Read information</td></tr>
<tr><td>L2</td><td>Review</td><td>Review warning and evidence</td></tr>
<tr><td>L3</td><td>Approve</td><td>Approve change or test before it runs</td></tr>
<tr><td>L4</td><td>Manual</td><td>Decide unresolved finding yourself</td></tr>
</table>

<script>
async function readFiles() {{
  let out = [];
  for (const file of document.getElementById('files').files) {{
    out.push({{name: file.name, text: await file.text()}});
  }}
  return out;
}}
async function readZip() {{
  const file = document.getElementById('zip').files[0];
  if (!file) return "";
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  bytes.forEach(b => binary += String.fromCharCode(b));
  return btoa(binary);
}}
function esc(text) {{
  return String(text ?? "").replace(/[&<>"]/g,
    c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));
}}
async function review(id, action) {{
  const reply = await fetch('/review', {{method:'POST',
    headers:{{'Content-Type':'application/json'}},
    body: JSON.stringify({{id:id, action:action}})}});
  const data = await reply.json();
  document.getElementById('review-' + id).textContent =
    'Human decision saved: ' + data.action;
}}
async function runAnalysis() {{
  document.getElementById('message').textContent = 'Running...';
  const payload = {{
    requirement: document.getElementById('requirement').value,
    code: document.getElementById('code').value,
    test: document.getElementById('test').value,
    model: document.getElementById('model').value,
    use_llm: document.getElementById('use_llm').checked,
    files: await readFiles(), zip_base64: await readZip()
  }};
  const reply = await fetch('/analyze', {{method:'POST',
    headers:{{'Content-Type':'application/json'}},
    body: JSON.stringify(payload)}});
  const data = await reply.json();
  document.getElementById('message').textContent = data.error || 'Done';
  if (data.error) return;
  let rows = data.findings.map(f => {{
    const evidence = f.evidence.map(e =>
      esc(e.path) + ':' + e.line + ' ' + esc(e.symbol) +
      ' (' + esc(e.revision) + ')').join('<br>');
    let buttons = '';
    if (f.human_level === 'L2') buttons =
      `<button onclick="review('${{f.requirement_id}}','reviewed')">Mark reviewed</button>`;
    if (f.human_level === 'L3') buttons =
      `<button onclick="review('${{f.requirement_id}}','approved')">Approve change/test</button>
       <button onclick="review('${{f.requirement_id}}','rejected')">Reject</button>`;
    if (f.human_level === 'L4') buttons =
      `<button onclick="review('${{f.requirement_id}}','manual')">Take manual decision</button>`;
    return `<tr><td>${{esc(f.requirement_id)}}</td><td>${{esc(f.decision)}}</td>
      <td>${{f.confidence}}</td><td>${{esc(f.human_level)}}<br>${{esc(f.action)}}</td>
      <td>${{evidence}}<br>KG: ${{esc(f.kg_path.join(' -> '))}}</td>
      <td>${{esc(f.reason)}}<br>${{esc(f.suggested_change)}}</td>
      <td>${{buttons}}<div id="review-${{f.requirement_id}}"></div></td></tr>`;
  }}).join('');
  document.getElementById('results').innerHTML =
    `<p>Model: ${{esc(data.model)}} | Files read: ${{data.files_read}} |
     Graph edges: ${{data.graph_edges}}</p>
     <table><tr><th>Requirement</th><th>Decision</th><th>Confidence</th>
     <th>Human</th><th>Evidence</th><th>Reason and change preview</th>
     <th>Review</th></tr>${{rows}}</table>`;
}}
</script></body></html>"""


def _safe_name(name):
    parts = name.replace("\\", "/").split("/")
    return ".." not in parts and not name.startswith("/") \
        and not parts[-1].startswith(".env")


def _items(files):
    requirements, code, tests = [], [], []
    for name, text in files:
        if not _safe_name(name):
            continue
        lower = name.lower()
        if lower.endswith((".md", ".txt")) and "req" in lower:
            requirements += parse_requirements(name, text)
        elif lower.endswith(".py"):
            for item in parse_python(name, text):
                (tests if item.kind == "test" else code).append(item)
    return requirements, code, tests


def analyze(payload):
    model = payload.get("model", MODELS[0])
    if model not in MODELS:
        return {"error": "model must be qwen3:8b or qwen3:14b"}
    files = []
    for entry in payload.get("files") or []:
        files.append((str(entry.get("name", "")), str(entry.get("text", ""))))
    if payload.get("zip_base64"):
        try:
            raw = base64.b64decode(payload["zip_base64"], validate=True)
            if len(raw) > 20 * 1024 * 1024:
                return {"error": "zip too large, limit 20 MB"}
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                names = archive.namelist()[:500]
                for name in names:
                    if name.lower().endswith((".py", ".md", ".txt")):
                        files.append((name, archive.read(name).decode(
                            "utf-8", "replace")))
        except (ValueError, zipfile.BadZipFile, RuntimeError):
            return {"error": "could not read zip file"}
    requirements, code, tests = _items(files)
    if payload.get("requirement"):
        requirements += parse_requirements(
            "requirements.md", payload["requirement"])
    if payload.get("code"):
        code += [i for i in parse_python("code.py", payload["code"])
                 if i.kind == "code"]
    if payload.get("test"):
        tests += [i for i in parse_python("test_code.py", payload["test"])
                  if i.kind == "test"]
    if not requirements:
        return {"error": "add a requirement or upload requirements file"}
    client = None
    if payload.get("use_llm"):
        from llm import OllamaClient
        client = OllamaClient(model=model)
    findings, graph = investigate(
        requirements, code, tests, llm_client=client,
        use_llm=bool(payload.get("use_llm")))
    return {"model": model, "files_read": len(files),
            "graph_edges": len(graph.edges),
            "agents": [{"name": n, "role": r, "where": w, "status": "done"}
                       for n, r, w in AGENTS],
            "findings": [f.notification for f in findings]}


def review(payload):
    action = payload.get("action")
    if action not in ("reviewed", "approved", "rejected", "manual"):
        return {"error": "unknown review action"}
    item = {"id": str(payload.get("id", "")), "action": action,
            "auto_edit": False}
    REVIEWS[item["id"]] = item
    return item


LOCAL_TEXT = """Vigilant local run

1. Install Python 3.11 or newer.
2. Download or clone Vigilant_2.
3. Open terminal in the project folder.
4. Run: python app.py
5. Open: http://127.0.0.1:8000
6. Upload project zip/files or paste requirement, code and test.
7. Optional LLM: install Ollama, run ollama pull qwen3:8b
   GPU model: ollama pull qwen3:14b
8. Human levels: L2 review, L3 approve change/test, L4 manual.
No code is changed automatically. No .env file is needed.
"""

PACKAGE = {"name": "Vigilant", "python": "3.11+", "models": list(MODELS),
           "run": "python app.py", "url": "http://127.0.0.1:8000",
           "agents": [name for name, _, _ in AGENTS],
           "human_levels": ["L0", "L1", "L2", "L3", "L4"]}


def application(environ, start_response):
    """WSGI app, works with standard library only."""
    path, method = environ.get("PATH_INFO", "/"), environ.get(
        "REQUEST_METHOD", "GET")
    if path == "/" and method == "GET":
        body, kind = page().encode(), "text/html; charset=utf-8"
    elif path == "/local.txt":
        body, kind = LOCAL_TEXT.encode(), "text/plain; charset=utf-8"
    elif path == "/package.json":
        body, kind = json.dumps(PACKAGE).encode(), "application/json"
    elif path == "/health":
        body = json.dumps({"status": "ok"}).encode()
        kind = "application/json"
    elif path in ("/analyze", "/review") and method == "POST":
        length = int(environ.get("CONTENT_LENGTH") or 0)
        try:
            payload = json.loads(environ["wsgi.input"].read(length) or b"{}")
            result = analyze(payload) if path == "/analyze" else review(payload)
        except (ValueError, TypeError):
            result = {"error": "invalid request"}
        body, kind = json.dumps(result).encode(), "application/json"
    else:
        start_response("404 Not Found", [("Content-Type", "text/plain")])
        return [b"not found"]
    start_response("200 OK", [("Content-Type", kind),
                              ("Content-Length", str(len(body)))])
    return [body]


app = application  # uvicorn/gunicorn can serve the WSGI app too

if __name__ == "__main__":
    from wsgiref.simple_server import make_server
    print("Vigilant at http://127.0.0.1:8000")
    make_server("127.0.0.1", 8000, application).serve_forever()
