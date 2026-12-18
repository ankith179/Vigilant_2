"""Local web page for Vigilant.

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
from documents import build_overview
from live import DEMOS, live_change
from parser import SUPPORTED_EXTENSIONS, parse_python, parse_requirements, parse_source

MODELS = ("qwen3:8b", "qwen3:14b")
REVIEWS = {}

LIVE_SECTION = """
<style>
.demo-buttons{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
.demo-buttons button{background:#fff;color:var(--navy);
border:1px solid #b9c9d6;padding:8px 13px;font-size:13.5px}
.demo-buttons button:hover{background:var(--soft)}
.demo-buttons button.active{background:var(--navy);color:#fff;
border-color:var(--navy)}
.live-file{border:1px solid var(--line);border-radius:12px;
padding:14px;margin:14px 0;background:#fbfcfd}
.live-file h4{margin:0 0 10px;font-size:14px;color:var(--navy);
font-family:ui-monospace,Menlo,Consolas,monospace}
.live-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.live-grid label{margin-top:0}
.live-grid textarea{min-height:128px}
textarea.after{border-color:#7fc4c3;background:#f4fbfb}
pre.diff{background:#fff;color:var(--ink);border:1px solid var(--line);
white-space:pre-wrap;word-break:break-word}
.effect{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
gap:10px;margin:12px 0}
.effect div{border:1px solid var(--line);border-radius:10px;
padding:11px;background:#fbfcfd;font-size:13.5px}
.effect strong{display:block;color:var(--navy);margin-bottom:5px}
.alert{border-radius:10px;padding:11px 14px;margin:10px 0;
font-size:14px;background:#fdf0d8;color:#6b4e12}
.alert.ok{background:#e3f2e8;color:#17663a}
@media (max-width:820px){.live-grid{grid-template-columns:1fr}}
</style>
<section class="card" id="live-demo">
<h2><span class="step">4</span>Live change analysis
<span class="badge info">prototype demo</span></h2>
<p class="hint" style="margin-left:0">For guide or coordinator:
pick a scenario, edit the <strong>after</strong> code or API, and
Vigilant shows the effect in both directions. Upstream is who
uses the changed thing (frontend, tests). Downstream is what it
calls or depends on (backend, data). Analysis runs as you type,
rules only, nothing is edited on disk.</p>
<div class="demo-buttons" id="demo-buttons"></div>
<p class="hint" style="margin-left:0" id="demo-note"></p>
<label for="live-requirement">Requirement</label>
<textarea id="live-requirement" style="min-height:56px"></textarea>
<div id="live-editors"></div>
<div class="run-row">
<button id="live-btn" onclick="runLive()">Analyze change</button>
<span id="live-message" role="status"></span>
</div>
<div id="live-results" style="margin-top:16px">
<div class="empty">Pick a scenario above to start the live demo.</div>
</div>
</section>
<script>
const LIVE_DEMOS = __DEMOS_JSON__;
let liveDemo = null;
let liveTimer = null;
function loadDemo(id) {
  liveDemo = JSON.parse(JSON.stringify(
    LIVE_DEMOS.find(d => d.id === id) || LIVE_DEMOS[0]));
  document.querySelectorAll('#demo-buttons button').forEach(b =>
    b.classList.toggle('active', b.dataset.id === liveDemo.id));
  document.getElementById('demo-note').textContent =
    liveDemo.guide_note;
  document.getElementById('live-requirement').value =
    liveDemo.requirement;
  document.getElementById('live-editors').innerHTML =
    liveDemo.files.map((file, i) => `
    <div class="live-file"><h4>${esc(file.name)}</h4>
    <div class="live-grid">
    <div><label>Before</label>
    <textarea data-file="${i}" data-side="before"
      oninput="liveEdit(this)">${esc(file.before)}</textarea></div>
    <div><label>After (edit this)</label>
    <textarea class="after" data-file="${i}" data-side="after"
      oninput="liveEdit(this)">${esc(file.after)}</textarea></div>
    </div></div>`).join('');
  runLive();
}
function liveEdit(box) {
  liveDemo.files[Number(box.dataset.file)][box.dataset.side] =
    box.value;
  clearTimeout(liveTimer);
  document.getElementById('live-message').textContent =
    'Editing, analysis will run...';
  liveTimer = setTimeout(runLive, 700);
}
function layerList(title, ids) {
  return `<div><strong>${esc(title)}</strong>` +
    (ids && ids.length ? ids.map(esc).join('<br>') : 'none') +
    '</div>';
}
function relationRows(rows) {
  return rows.map(r => `<tr><td>${esc(r.source)}</td>
    <td>${esc(r.kind)}</td><td>${esc(r.target)}</td>
    <td>${esc(r.status)}</td></tr>`).join('');
}
async function runLive() {
  if (!liveDemo) return;
  const btn = document.getElementById('live-btn');
  btn.disabled = true;
  document.getElementById('live-message').textContent =
    'Analyzing change...';
  try {
    const reply = await fetch('/live', {method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({demo: liveDemo.id,
        requirement:
          document.getElementById('live-requirement').value,
        files: liveDemo.files})});
    const data = await reply.json();
    if (data.error) {
      document.getElementById('live-message').textContent =
        data.error;
      return;
    }
    document.getElementById('live-message').textContent = 'Done';
    const fb = data.frontend_backend;
    const impact = data.impact.map(r => `<tr>
      <td><span class="badge ${r.direction === 'upstream'
        ? 'warn' : 'info'}">${esc(r.direction)}</span></td>
      <td>${esc(r.layer)}</td>
      <td>${esc(r.path.join(' -> '))}</td>
      <td>${esc(r.via.join(', '))}</td></tr>`).join('');
    const diffs = data.diffs.map(d =>
      `<h3>Diff: ${esc(d.file)}</h3>
       <pre class="diff">${esc(d.diff)}</pre>`).join('');
    const chains = rows => rows.length ? rows.map(c =>
      `<li>[${esc(c.kind)}] ${esc(c.path.join(' -> '))}</li>`
      ).join('') : '<li>none (stale links excluded)</li>';
    const breaks = []
      .concat(fb.route_breaks.map(r => 'Route break: ' + r))
      .concat(fb.broken_references.map(b =>
        'Broken reference: ' + b.name + ' removed from ' +
        b.removed_from.join(', ') + ', still used in ' +
        b.still_used_in.join(', ')));
    document.getElementById('live-results').innerHTML = `
    <div class="alert ${breaks.length ? '' : 'ok'}">
      <strong>${esc(data.summary)}</strong></div>
    <h3>Frontend and backend effect</h3>
    <div class="effect">
      ${layerList('Frontend', fb.frontend_affected)}
      ${layerList('API', fb.api_affected)}
      ${layerList('Backend', fb.backend_affected)}
      ${layerList('Data', fb.data_affected)}
      ${layerList('Tests', fb.test_affected)}
      ${layerList('Requirement', fb.requirement_affected)}
    </div>
    ${breaks.length ? '<div class="alert">' +
      breaks.map(esc).join('<br>') + '</div>' : ''}
    <h3>Impact in both directions</h3>
    <p class="hint" style="margin-left:0">Upstream: who uses the
    changed thing. Downstream: what the changed thing calls or
    depends on.</p>
    <div class="table-wrap"><table><thead><tr><th>Direction</th>
    <th>Layer</th><th>Path</th><th>Via</th></tr></thead>
    <tbody>${impact || '<tr><td colspan="4">No impact found</td></tr>'}
    </tbody></table></div>
    <h3>Decision before and after</h3>
    <div class="table-wrap"><table><thead><tr><th></th>
    <th>Decision</th><th>Confidence</th><th>Human level</th>
    <th>Reason</th></tr></thead><tbody>
    <tr><td><strong>Before</strong></td>
    <td>${decisionBadge(data.finding_before.decision)}</td>
    <td>${data.finding_before.confidence}</td>
    <td><span class="badge info">
      ${esc(data.finding_before.human_level)}</span></td>
    <td>${esc(data.finding_before.reason)}</td></tr>
    <tr><td><strong>After</strong></td>
    <td>${decisionBadge(data.finding_after.decision)}</td>
    <td>${data.finding_after.confidence}</td>
    <td><span class="badge warn">${esc(data.human_level)}</span>
      ${esc(data.finding_after.action)}</td>
    <td>${esc(data.finding_after.reason)}</td></tr>
    </tbody></table></div>
    ${diffs || '<p class="hint" style="margin-left:0">' +
      'No file changed yet. Edit an after box.</p>'}
    <h3>Knowledge graph relations</h3>
    <p class="hint" style="margin-left:0">Relations
    ${data.kg.relations_before} before,
    ${data.kg.relations_after} after. Changed symbols mark their
    old links stale until a human re-verifies them.</p>
    <div class="table-wrap"><table><thead><tr><th>Source</th>
    <th>Relation</th><th>Target</th><th>Status</th></tr></thead>
    <tbody>${relationRows(data.kg.relations_added) ||
      '<tr><td colspan="4">none added</td></tr>'}</tbody>
    </table></div>
    <h3>Impact chains before</h3>
    <ul class="chains">${chains(fb.chains_before)}</ul>
    <h3>Impact chains after</h3>
    <ul class="chains">${chains(fb.chains_after)}</ul>
    <div class="live-grid">
    <div><h3>ER diagram before</h3>
    <pre>${esc(data.er_before)}</pre></div>
    <div><h3>ER diagram after</h3>
    <pre>${esc(data.er_after)}</pre></div>
    </div>
    <p class="hint" style="margin-left:0">${esc(data.note)}</p>`;
  } catch (err) {
    document.getElementById('live-message').textContent =
      'Could not run live analysis. Check the local server.';
  } finally {
    btn.disabled = false;
  }
}
// esc() and decisionBadge() are defined in the main script below,
// so start only after the whole page is parsed.
window.addEventListener('DOMContentLoaded', () => {
document.getElementById('demo-buttons').innerHTML =
  LIVE_DEMOS.map(d =>
    `<button data-id="${esc(d.id)}"
      onclick="loadDemo('${esc(d.id)}')">${esc(d.title)}</button>`
  ).join('');
document.getElementById('live-requirement')
  .addEventListener('input', () => {
    clearTimeout(liveTimer);
    liveTimer = setTimeout(runLive, 700);
  });
loadDemo(LIVE_DEMOS[0].id);
});
</script>
"""


def page():
    live_section = LIVE_SECTION.replace(
        "__DEMOS_JSON__", json.dumps(DEMOS).replace("</", "<\\/"))
    agents = "".join(
        f"<tr><td><strong>{html.escape(name)}</strong></td>"
        f"<td>{html.escape(role)}</td><td>{html.escape(where)}</td>"
        f"<td><span class='badge ok'>ready</span></td></tr>"
        for name, role, where in AGENTS)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vigilant</title>
<style>
:root{{--ink:#17202a;--muted:#5d6b7a;--line:#d8e0e8;--bg:#f2f5f7;
--card:#fff;--navy:#12314a;--teal:#0e7c7b;--teal-dark:#0a5f5e;
--amber:#b7791f;--red:#b42318;--soft:#e8f2f2}}
*{{box-sizing:border-box}}
body{{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",
Roboto,Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg);
line-height:1.5}}
header{{background:var(--navy);color:#fff;padding:28px 20px 24px}}
.wrap{{max-width:1120px;margin:0 auto;padding:0 20px}}
header .wrap{{padding:0}}
.brand{{display:flex;align-items:center;gap:14px;flex-wrap:wrap}}
.mark{{width:42px;height:42px;border-radius:10px;background:var(--teal);
display:flex;align-items:center;justify-content:center;font-weight:700;
font-size:22px;color:#fff;flex:none}}
h1{{font-size:30px;margin:0;letter-spacing:.2px}}
.tagline{{color:#c7d6e2;margin:6px 0 0;font-size:15px}}
.header-links{{margin-left:auto;display:flex;gap:10px;flex-wrap:wrap}}
.header-links a{{color:#fff;text-decoration:none;border:1px solid #3d5a73;
padding:7px 12px;border-radius:8px;font-size:14px;background:#1a3f5c}}
.header-links a:hover{{background:#234e70}}
main{{padding:24px 0 48px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
.card{{background:var(--card);border:1px solid var(--line);
border-radius:14px;padding:20px;box-shadow:0 1px 3px rgba(18,49,74,.06);
margin-bottom:18px}}
.card h2{{font-size:17px;margin:0 0 4px;display:flex;align-items:center;gap:10px}}
.step{{width:26px;height:26px;border-radius:50%;background:var(--soft);
color:var(--teal-dark);font-size:14px;font-weight:700;display:inline-flex;
align-items:center;justify-content:center;flex:none}}
.hint{{color:var(--muted);font-size:13.5px;margin:0 0 14px 36px}}
label{{display:block;font-weight:600;font-size:14px;margin:14px 0 6px}}
input[type=file]{{display:block;width:100%;padding:10px;border:1px dashed
#9fb3c4;border-radius:10px;background:#f8fbfc;font-size:14px}}
textarea{{width:100%;min-height:104px;padding:11px 12px;border:1px solid
var(--line);border-radius:10px;font-family:ui-monospace,SFMono-Regular,
Menlo,Consolas,monospace;font-size:13.5px;background:#fcfdfe;color:var(--ink);
resize:vertical}}
textarea:focus,select:focus,input:focus{{outline:2px solid #7fc4c3;
outline-offset:1px;border-color:var(--teal)}}
select{{padding:9px 10px;border:1px solid var(--line);border-radius:9px;
font-size:14px;background:#fff}}
.run-row{{display:flex;align-items:center;gap:16px;flex-wrap:wrap}}
.check{{display:flex;align-items:center;gap:8px;font-weight:500;margin:0}}
.check input{{width:17px;height:17px;accent-color:var(--teal)}}
button{{background:var(--teal);color:#fff;border:0;border-radius:10px;
padding:11px 22px;font-size:15px;font-weight:600;cursor:pointer}}
button:hover{{background:var(--teal-dark)}}
button:disabled{{opacity:.6;cursor:wait}}
button.small-btn{{padding:6px 12px;font-size:13px;margin:2px 4px 2px 0}}
button.ghost{{background:#fff;color:var(--red);border:1px solid #e3b3ae}}
button.ghost:hover{{background:#fdf1f0}}
#message{{color:var(--muted);font-size:14px}}
.empty{{color:var(--muted);border:1px dashed var(--line);border-radius:10px;
padding:22px;text-align:center;background:#fbfcfd}}
.meta{{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:14px}}
.meta span{{background:var(--soft);color:var(--teal-dark);border-radius:999px;
padding:4px 12px;font-size:13px;font-weight:600}}
.table-wrap{{overflow-x:auto;border:1px solid var(--line);border-radius:10px}}
table{{border-collapse:collapse;width:100%;font-size:14px;background:#fff}}
th,td{{padding:10px 12px;text-align:left;vertical-align:top;
border-bottom:1px solid var(--line)}}
th{{background:#eef3f6;color:#33475c;font-size:12.5px;text-transform:uppercase;
letter-spacing:.4px;white-space:nowrap}}
tr:last-child td{{border-bottom:0}}
tbody tr:hover{{background:#f7fafb}}
.badge{{display:inline-block;border-radius:999px;padding:2px 10px;
font-size:12.5px;font-weight:600;white-space:nowrap}}
.badge.ok{{background:#e3f2e8;color:#17663a}}
.badge.warn{{background:#fdf0d8;color:var(--amber)}}
.badge.bad{{background:#fde8e6;color:var(--red)}}
.badge.info{{background:var(--soft);color:var(--teal-dark)}}
pre{{background:#0f2537;color:#d7e6f2;border-radius:10px;padding:16px;
overflow-x:auto;font-size:13px;line-height:1.55}}
h3{{font-size:15px;margin:22px 0 8px}}
ul.chains{{margin:8px 0;padding-left:20px;font-size:14px}}
.levels td:first-child{{font-weight:700;color:var(--navy)}}
footer{{color:var(--muted);font-size:13px;text-align:center;padding:0 20px 32px}}
@media (max-width:820px){{.grid{{grid-template-columns:1fr}}
.header-links{{margin-left:0}}h1{{font-size:25px}}
.hint{{margin-left:0}}}}
</style></head><body>
<header><div class="wrap">
<div class="brand"><div class="mark">V</div>
<div><h1>Vigilant</h1>
<p class="tagline">Check requirements, code and tests. Evidence first, human decides.</p></div>
<nav class="header-links"><a href="/local.txt">Local run instructions</a>
<a href="/package.json">Package info</a></nav>
</div></div></header>
<main><div class="wrap">
<div class="grid">
<section class="card"><h2><span class="step">1</span>Project</h2>
<p class="hint">Upload a project to scan. Files are read on this machine only.</p>
<label for="zip">Upload project zip</label>
<input id="zip" type="file" accept=".zip">
<label for="files">Or upload files</label>
<input id="files" type="file" multiple>
<p class="hint" style="margin:14px 0 0">Python, Java, C#, JS/TS, HTML/CSS,
Markdown and text files are read locally. .env files are skipped.
Nothing is uploaded to a server outside this machine.</p>
</section>
<section class="card"><h2><span class="step">2</span>Or paste</h2>
<p class="hint">Try one requirement with its code and test.</p>
<label for="requirement">Requirement</label>
<textarea id="requirement">REQ-001 The system must validate payment request and record audit</textarea>
<label for="code">Code</label>
<textarea id="code">def handle_payment(request):
    validate_payment(request)
    record_audit(request)
    return True</textarea>
<label for="test">Test</label>
<textarea id="test">def test_handle_payment():
    assert handle_payment("ok") is True</textarea>
</section>
</div>
<section class="card"><h2><span class="step">3</span>Run</h2>
<p class="hint">Rules decide first. The local LLM is asked only when a finding is unresolved.</p>
<div class="run-row">
<div><label for="model" style="margin-top:0">Model</label>
<select id="model"><option>qwen3:8b</option><option>qwen3:14b</option></select></div>
<label class="check"><input id="use_llm" type="checkbox">
Use local Ollama LLM judge only if unresolved</label>
<button id="run-btn" onclick="runAnalysis()">Run analysis</button>
<span id="message" role="status"></span>
</div></section>
<section class="card"><h2>Results</h2>
<div id="results"><div class="empty">No results yet. Upload a project or
use the sample above, then run the analysis.</div></div>
<div id="overview"></div>
</section>
{live_section}
<section class="card"><h2>Agents</h2>
<p class="hint" style="margin-left:0">Eleven checks run on every analysis.</p>
<div class="table-wrap"><table><thead><tr><th>Agent</th><th>Work</th>
<th>Where it works</th><th>Status</th></tr></thead>
<tbody>{agents}</tbody></table></div></section>
<section class="card"><h2>Human levels</h2>
<p class="hint" style="margin-left:0">Vigilant never edits code on its own.</p>
<div class="table-wrap"><table class="levels"><thead><tr><th>Level</th>
<th>Meaning</th><th>Human action</th></tr></thead><tbody>
<tr><td>L0</td><td>Auto proven</td><td>No action</td></tr>
<tr><td>L1</td><td>Notify</td><td>Read information</td></tr>
<tr><td>L2</td><td>Review</td><td>Review warning and evidence</td></tr>
<tr><td>L3</td><td>Approve</td><td>Approve change or test before it runs</td></tr>
<tr><td>L4</td><td>Manual</td><td>Decide unresolved finding yourself</td></tr>
</tbody></table></div></section>
</div></main>
<footer>Vigilant runs locally. Evidence first, human decides.</footer>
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
function decisionBadge(decision) {{
  const d = String(decision || "").toLowerCase();
  const kind = d.includes("support") || d.includes("pass") ? "ok"
    : d.includes("contradict") || d.includes("fail") ? "bad" : "warn";
  return `<span class="badge ${{kind}}">${{esc(decision)}}</span>`;
}}
async function review(id, action) {{
  const reply = await fetch('/review', {{method:'POST',
    headers:{{'Content-Type':'application/json'}},
    body: JSON.stringify({{id:id, action:action}})}});
  const data = await reply.json();
  document.getElementById('review-' + id).textContent =
    'Human decision saved: ' + data.action;
}}
function overviewHtml(overview) {{
  if (!overview) return '';
  const counts = overview.counts;
  const layers = Object.entries(counts.by_layer)
    .map(([k, v]) => esc(k) + ' ' + v).join(' | ');
  const entities = overview.entities.map(e =>
    `<tr><td><span class="badge info">${{esc(e.layer)}}</span></td>` +
    `<td>${{esc(e.kind)}}</td><td>${{esc(e.id)}}</td>` +
    `<td>${{esc(e.path)}}:${{e.line}}</td></tr>`).join('');
  const relations = overview.relations.map(r =>
    `<tr><td>${{esc(r.source)}}</td><td>${{esc(r.kind)}}</td>` +
    `<td>${{esc(r.target)}}</td><td>${{esc(r.status)}} / ${{esc(r.provenance)}}</td></tr>`).join('');
  const chains = overview.chains.map(c =>
    `<li>[${{esc(c.kind)}}] ${{esc(c.path.join(' -> '))}} ` +
    `(${{esc(c.layers.join(' -> '))}})</li>`).join('');
  return `<h3>Project overview</h3>
    <p class="hint" style="margin-left:0">${{esc(overview.store)}}</p>
    <div class="meta"><span>Entities ${{counts.entities}}</span>
    <span>Relations ${{counts.relations}}</span><span>${{layers}}</span></div>
    <h3>Impact chains</h3><ul class="chains">${{chains || '<li>none found</li>'}}</ul>
    <h3>Entities</h3><div class="table-wrap"><table><thead><tr><th>Layer</th>
    <th>Kind</th><th>Id</th><th>Where</th></tr></thead>
    <tbody>${{entities}}</tbody></table></div>
    <h3>Relations</h3><div class="table-wrap"><table><thead><tr><th>Source</th>
    <th>Relation</th><th>Target</th><th>Status</th></tr></thead>
    <tbody>${{relations}}</tbody></table></div>
    <h3>ER diagram (Mermaid)</h3><pre>${{esc(overview.er_mermaid)}}</pre>
    <h3>ER diagram (plain text)</h3><pre>${{esc(overview.er_text)}}</pre>`;
}}
async function runAnalysis() {{
  const btn = document.getElementById('run-btn');
  btn.disabled = true;
  document.getElementById('message').textContent = 'Running...';
  try {{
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
        `<button class="small-btn" onclick="review('${{f.requirement_id}}','reviewed')">Mark reviewed</button>`;
      if (f.human_level === 'L3') buttons =
        `<button class="small-btn" onclick="review('${{f.requirement_id}}','approved')">Approve change/test</button>
         <button class="small-btn ghost" onclick="review('${{f.requirement_id}}','rejected')">Reject</button>`;
      if (f.human_level === 'L4') buttons =
        `<button class="small-btn" onclick="review('${{f.requirement_id}}','manual')">Take manual decision</button>`;
      return `<tr><td><strong>${{esc(f.requirement_id)}}</strong></td>
        <td>${{decisionBadge(f.decision)}}</td><td>${{f.confidence}}</td>
        <td><span class="badge info">${{esc(f.human_level)}}</span><br>${{esc(f.action)}}</td>
        <td>${{evidence}}<br>KG: ${{esc(f.kg_path.join(' -> '))}}</td>
        <td>${{esc(f.reason)}}<br>${{esc(f.suggested_change)}}</td>
        <td>${{buttons}}<div id="review-${{f.requirement_id}}"></div></td></tr>`;
    }}).join('');
    document.getElementById('results').innerHTML =
      `<div class="meta"><span>Model ${{esc(data.model)}}</span>
       <span>Files read ${{data.files_read}}</span>
       <span>Graph edges ${{data.graph_edges}}</span></div>
       <div class="table-wrap"><table><thead><tr><th>Requirement</th>
       <th>Decision</th><th>Confidence</th><th>Human</th><th>Evidence</th>
       <th>Reason and change preview</th><th>Review</th></tr></thead>
       <tbody>${{rows}}</tbody></table></div>`;
    document.getElementById('overview').innerHTML = overviewHtml(data.overview);
  }} catch (err) {{
    document.getElementById('message').textContent =
      'Could not run analysis. Check the local server is running.';
  }} finally {{
    btn.disabled = false;
  }}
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
        elif lower.endswith(SUPPORTED_EXTENSIONS):
            try:
                parsed = parse_source(name, text)
            except SyntaxError:
                parsed = []
            for item in parsed:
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
                    if name.lower().endswith(SUPPORTED_EXTENSIONS):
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
    overview = build_overview(requirements + code + tests, graph,
                              project="uploaded project")
    return {"model": model, "files_read": len(files),
            "overview": overview,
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
8. Live change demo: pick a scenario in step 4, edit the after code.
9. Human levels: L2 review, L3 approve change/test, L4 manual.
No code is changed automatically. No .env file is needed.
"""

PACKAGE = {"name": "Vigilant", "python": "3.11+", "models": list(MODELS),
           "run": "python app.py", "url": "http://127.0.0.1:8000",
           "agents": [name for name, _, _ in AGENTS],
           "live_demos": [d["id"] for d in DEMOS],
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
    elif path in ("/analyze", "/review", "/live") and method == "POST":
        length = int(environ.get("CONTENT_LENGTH") or 0)
        try:
            payload = json.loads(environ["wsgi.input"].read(length) or b"{}")
            result = analyze(payload) if path == "/analyze" else \
                live_change(payload) if path == "/live" else \
                review(payload)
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
