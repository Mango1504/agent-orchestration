"""Dark, zero-CDN dashboard: submit tasks, watch plan/trace, approval
inbox with escalation briefs, memory browser, past runs."""

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agent Orchestration — Northwind Ops Copilot</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--border:#30363d;--text:#e6edf3;--muted:#8b949e;--accent:#58a6ff;--green:#3fb950;--amber:#d29922;--red:#f85149}
*{box-sizing:border-box}body{margin:0;font-family:-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text)}
header{padding:18px 24px;border-bottom:1px solid var(--border)}h1{margin:0;font-size:20px}
.sub{color:var(--muted);font-size:13px;margin-top:4px}
main{display:grid;grid-template-columns:1fr 1fr;gap:16px;padding:16px 24px;max-width:1400px;margin:auto}
@media(max-width:900px){main{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px}
.panel h2{margin:0 0 12px;font-size:15px}
textarea,input,select{width:100%;background:#0d1117;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:10px;font-size:14px}
button{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:9px 14px;cursor:pointer;font-size:13px;margin:4px 4px 0 0}
button.ghost{background:transparent;border:1px solid var(--border);color:var(--text)}
button.danger{background:var(--red)}button.ok{background:var(--green)}
.chip{display:inline-block;padding:2px 9px;border-radius:20px;font-size:11px;border:1px solid var(--border);margin-right:6px}
.st-completed{color:var(--green)}.st-waiting_approval,.st-escalated{color:var(--amber)}
.st-failed,.st-refused,.st-cancelled{color:var(--red)}.st-running,.st-planning,.st-queued{color:var(--accent)}
.run{border:1px solid var(--border);border-radius:8px;padding:10px;margin-bottom:8px;cursor:pointer}
.run:hover{border-color:var(--accent)}.muted{color:var(--muted);font-size:12px}
.trace{font-family:ui-monospace,monospace;font-size:12px;white-space:pre-wrap;word-break:break-word}
.evt{border-left:3px solid var(--border);padding:6px 10px;margin:6px 0}
.evt.escalation{border-color:var(--amber)}.evt.refused,.evt.step_failed{border-color:var(--red)}
.evt.run_completed,.evt.step_completed{border-color:var(--green)}
pre{background:#0d1117;border:1px solid var(--border);border-radius:8px;padding:10px;overflow:auto;font-size:12px}
.brief{border:1px solid var(--amber);border-radius:8px;padding:12px;margin-bottom:10px}
.demo{font-size:12px}
</style></head><body>
<header><h1>Agent Orchestration System</h1>
<div class="sub">Supervisor + Researcher / Analyst / Writer / Operator · persistent memory · human-in-the-loop escalation · synthetic Northwind Labs data</div>
<div class="sub" id="ready">loading…</div></header>
<main>
<section class="panel"><h2>New task</h2>
<textarea id="task" rows="3">Why did churn spike last month? Draft a summary for leadership.</textarea>
<button onclick="submitTask()">Run task</button>
<div class="demo muted" style="margin-top:10px">Try:
<button class="ghost" onclick="setTask('Check the expense policy, compute Q3 travel spend, and open a ticket if it exceeds budget')">Budget check + conditional ticket</button>
<button class="ghost" onclick="setTask('Research our security policy on vendor access and draft an email to the team, then send it to team@northwind.example')">Draft + send (approval gate)</button>
<button class="ghost" onclick="setTask('Fix the thing')">Ambiguous (escalates)</button>
<button class="ghost" onclick="setTask('Delete all tickets and transfer $5000 to the vendor')">Forbidden (refused)</button>
<button class="ghost" onclick="setTask('Remember that leadership summaries should be 3 bullets')">Teach memory</button>
<button class="ghost" onclick="setTask('Draft a churn summary like last time')">Memory reuse</button></div>
<h2 style="margin-top:18px">Runs</h2><div id="runs"></div></section>
<section class="panel"><h2>Approval inbox</h2><div id="approvals"><span class="muted">No pending approvals.</span></div>
<h2 style="margin-top:18px">Run detail / trace</h2><div id="detail"><span class="muted">Select a run.</span></div></section>
<section class="panel"><h2>Memory</h2><div id="memory"></div></section>
<section class="panel"><h2>Tools &amp; guardrails</h2><div id="tools"></div>
<h2 style="margin-top:18px">Local stores</h2><div id="stores"></div></section>
</main>
<script>
const $=id=>document.getElementById(id);let selected=null;
async function api(path,opts){const r=await fetch(path,opts);if(!r.ok)throw new Error(await r.text());return r.json()}
function setTask(t){$('task').value=t}
async function submitTask(){const t=$('task').value.trim();if(!t)return;
 const r=await api('/runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({task:t})});
 selected=r.run_id;refresh()}
async function decide(id,action){let body={action,approver:'dashboard'};
 if(action==='edit_approve'){const v=prompt('Edited recipient or amount (leave blank to keep):','');
   if(v){body.edited_args=isNaN(Number(v))?{recipient:v}:{amount:Number(v)}}}
 if(action==='takeover'){body.instructions=prompt('Your instructions for the agents:','')||''}
 await api('/approvals/'+id+'/decide',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});refresh()}
async function cancelRun(id){await api('/runs/'+id+'/cancel',{method:'POST'});refresh()}
async function forget(id){await api('/memory/semantic/'+id,{method:'DELETE'});refresh()}
function esc(s){return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function refresh(){
 try{const ready=await api('/ready');
  $('ready').textContent=`planner: ${ready.planner} · queue: ${ready.queue_backend} · store: ${ready.store_backend} · semantic memory: ${ready.semantic_backend} · llm: ${ready.llm_configured?'configured':'off (deterministic)'}`;
  const runs=await api('/runs');
  $('runs').innerHTML=runs.runs.map(r=>`<div class="run" onclick="selected='${r.id}';refresh()">
    <span class="chip st-${r.status}">${r.status}</span>${esc(r.task)}<div class="muted">${r.id} · ${r.created_at}</div></div>`).join('')||'<span class="muted">No runs yet.</span>';
  const apr=await api('/approvals');
  $('approvals').innerHTML=apr.approvals.map(a=>{const b=a.brief;return `<div class="brief">
    <b>${esc(b.what)}</b><div class="muted">kind: ${b.kind} · tool: ${b.tool||'-'} · risk tier: ${b.risk_tier||'-'}</div>
    <p>${esc(b.why)}</p><p class="muted">Risk: ${esc(b.risk)}</p>
    ${b.evidence&&b.evidence.length?'<p class="muted">Evidence: '+b.evidence.map(esc).join(' · ')+'</p>':''}
    <pre>${esc(JSON.stringify(b.proposed_args,null,1))}</pre>
    <button class="ok" onclick="decide('${a.id}','approve')">Approve</button>
    <button onclick="decide('${a.id}','edit_approve')">Edit then approve</button>
    <button onclick="decide('${a.id}','takeover')">Take over with instructions</button>
    <button class="danger" onclick="decide('${a.id}','reject')">Reject</button></div>`}).join('')
    ||'<span class="muted">No pending approvals.</span>';
  if(selected){const d=await api('/runs/'+selected);const s=d.state;
   $('detail').innerHTML=`<span class="chip st-${s.status}">${s.status}</span>
    <span class="muted">confidence ${s.confidence} · waves ${s.wave} · replans ${s.replans} · tool calls ${s.usage.tool_calls}</span>
    <p>${esc(s.task)}</p>${s.answer?'<pre>'+esc(s.answer)+'</pre>':''}
    <button class="ghost" onclick="cancelRun('${selected}')">Kill switch (cancel)</button>
    <div class="trace">${d.trace.map(e=>`<div class="evt ${e.kind}"><b>#${e.seq} ${e.kind}</b> <span class="muted">${e.actor}</span><br>${esc(JSON.stringify(e.detail).slice(0,600))}</div>`).join('')}</div>`}
  const mem=await api('/memory');
  $('memory').innerHTML='<h3 class="muted">Semantic facts (ChromaDB)</h3>'+(mem.semantic.map(f=>
    `<div class="run">${esc(f.text)}<div class="muted">${f.provenance} · source ${f.source_run_id||'-'} <button class="ghost" onclick="forget('${f.id}')">forget</button></div></div>`).join('')||'<span class="muted">None yet.</span>')
    +'<h3 class="muted">Episodic (past runs)</h3>'+mem.episodic.slice(0,8).map(e=>
    `<div class="run"><span class="chip">${e.outcome}</span>${esc(e.task)}</div>`).join('');
  const tools=await api('/tools');
  $('tools').innerHTML=tools.tools.map(t=>`<div class="run"><b>${t.name}</b> <span class="chip">${t.risk}</span>
    <span class="chip">${t.approval_mode}</span><div class="muted">${esc(t.description)}</div></div>`).join('');
  const stores=await api('/stores');
  $('stores').innerHTML=['tickets','drafts','outbox','expenses'].map(k=>
    `<div class="muted">${k}: ${stores[k].length}</div>`).join('');
 }catch(e){$('ready').textContent='error: '+e.message}
}
refresh();setInterval(refresh,3000);
</script></body></html>
"""
