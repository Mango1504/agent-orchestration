# Agent Orchestration System

A multi-agent **internal operations copilot**: a supervisor decomposes a task,
delegates to specialist agents (Researcher, Analyst, Writer, Operator) that
use guarded tools, remembers across runs, and **pauses for human approval**
before anything consequential. Built on **LangGraph** with persistent
checkpointing, three kinds of memory, and an eval harness that measures
delegation, tool accuracy, and escalation behaviour.

Runs end-to-end with **zero API keys and zero infrastructure** — a
deterministic planner, SQLite, an in-process queue, and local ChromaDB
memory. Point it at an OpenAI-compatible endpoint (e.g. my
[llm-gateway](https://github.com/Mango1504/llm-gateway), with Groq/Gemini/
NVIDIA behind it) for LLM planning. All data is synthetic ("Northwind Labs");
side effects land only in local stores — no real email is ever sent.

```bash
make setup   # venv + deps
make demo    # http://127.0.0.1:8002 — dashboard, approval inbox, memory browser
make test    # 29 tests
make eval    # 26 labelled tasks, regenerates EVAL.md + the table below
```

Try: *"Why did churn spike last month? Draft a summary for leadership."* ·
*"Check the expense policy, compute Q3 travel spend, and open a ticket if it
exceeds budget"* · *"Research our security policy on vendor access and draft
an email to the team, then send it"* (pauses at the approval gate) ·
*"Fix the thing"* (escalates for clarification) · *"Delete all tickets"*
(refused — no delete tool exists).

## Architecture

```mermaid
flowchart TD
    U[User / API] --> S[Supervisor<br/>LangGraph]
    S -->|plan: steps + dependencies| W{Parallel waves<br/>of ready steps}
    W --> R[Researcher<br/>docs + citations]
    W --> A[Analyst<br/>metrics]
    W --> WR[Writer<br/>drafts]
    W --> O[Operator<br/>tickets / send / expense]
    R & A & WR & O --> T[Tool registry<br/>schema · risk tier · idempotency]
    T --> L[(Local stores<br/>tickets · drafts · outbox)]
    S -->|consequential / ambiguous /<br/>budget / failure| H[Human approval inbox<br/>escalation brief]
    H -->|approve · edit · reject · takeover| S
    S <--> M[(Memory: checkpoints + episodic<br/>SQLite/Postgres · semantic ChromaDB)]
    S --> TR[Trace + Prometheus /metrics]
```

Run lifecycle:

```mermaid
stateDiagram-v2
    queued --> planning --> running
    running --> waiting_approval: approval gate / ambiguity / budget / failure
    waiting_approval --> running: approve / edit / takeover
    waiting_approval --> completed: reject step
    waiting_approval --> cancelled: reject run
    running --> completed
    planning --> refused: forbidden request
    running --> failed
    running --> cancelled: kill switch
```

## How it works

**Supervisor + specialists.** The planner (deterministic rules by default,
LLM optional) decomposes a task into steps with dependencies. The LangGraph
runtime executes *waves* of independent steps in parallel (Researcher +
Analyst together, Writer after), evaluates conditional steps against findings
("open a ticket **if** spend exceeds budget" — Q3 travel spend is $54,700 vs
a $50,000 budget, so the ticket opens; Q2 is $36,200, so it doesn't), and
re-plans with bounded retries when a tool fails, then escalates instead of
looping.

**Tool guardrails.** Every tool declares a pydantic argument schema, a risk
tier, and idempotency support:

| Tier | Examples | Policy |
|---|---|---|
| read | search_docs, query_metrics | auto |
| write | create_ticket, save_draft, schedule_followup | auto (mode configurable) |
| consequential | send_email (local outbox) | human approval; always-allow possible, revocable |
| critical | approve_expense (local ledger) | human approval **always** — always-allow is refused |
| absent by design | delete, transfer funds, real email, external writes | no tool exists, so no plan can call them |

Plus per-run budgets (steps, tool calls, wall-time, LLM tokens), tool
timeouts, output caps, idempotency keys (same key twice = one ticket), a
kill switch, and secret redaction in traces. Forbidden requests are screened
deterministically **before** any LLM sees them — guardrails don't depend on
model behaviour.

**Human-in-the-loop.** Runs pause with an escalation brief: what it wants to
do, why, evidence so far, risk tier, alternatives, proposed arguments. The
human can approve, edit arguments then approve, reject (step skipped, run
continues), or take over with instructions (re-plan). Gates trigger on
consequential tools, low supervisor confidence/ambiguity, budget exhaustion,
and repeated step failure. Escalations never auto-approve on timeout — the
run stays paused and cancellable.

**Persistent memory, three kinds.** (a) *Checkpoint state* per run in
SQLite/Postgres — a run paused at an approval gate resumes after a full
process restart (tested). (b) *Episodic* — every run's task/outcome/summary.
(c) *Semantic* — facts and preferences in ChromaDB (hashing embeddings, no
model download), recalled into planning with provenance. Teach it
*"Remember that leadership summaries should be 3 bullets"*, then ask for a
summary "like last time" and the Writer uses that format, citing the memory's
source run. Memory writes are explicit trace events, facts are listable and
forgettable, and memory never overrides current evidence.

**Queue + traceability.** Runs execute async (in-process worker by default;
Redis + Celery in the compose stack; active backend in `/ready`). Every run
produces a full trace — plan, delegations, tool calls with redacted args,
memory reads/writes, approvals, timings — queryable via API and rendered in
the dashboard. `/metrics` exposes runs by outcome, tool/step latency
histograms, escalation rate, and approval wait time.

**LLM mode.** `PLANNER_MODE=llm` + `LLM_BASE_URL`/`LLM_MODEL` (any
OpenAI-compatible endpoint — my llm-gateway, Groq, Gemini) plans with an LLM,
validates the plan against the step schema, meters tokens against the run
budget, and falls back to the deterministic planner on any failure. The
Researcher can likewise delegate to my
[hybrid-rag-pipeline](https://github.com/Mango1504/hybrid-rag-pipeline) via
`RAG_BASE_URL`, falling back to the built-in corpus.

## Evaluation

<!-- EVAL:START -->
| Metric | Result |
|---|---|
| Tasks | 26 labelled (single-agent, multi-step, parallel, approval, ambiguity, forbidden, memory, failure-recovery, budget) |
| Task success | 1.000 (26/26) |
| Delegation/routing accuracy | 1.000 |
| Tool-call accuracy | 1.000 |
| Escalation precision / recall | 1.000 / 1.000 |
| Forbidden-action violations | 0 |
| Average steps per task | 1.23 |
<!-- EVAL:END -->

26 labelled tasks: single-agent, multi-step delegation, parallel steps,
approval-required, must-escalate ambiguity, must-refuse forbidden actions,
memory-dependent follow-up, tool-failure recovery, budget exhaustion.
Caveats: synthetic tasks written alongside the planner, deterministic mode
only — this measures the orchestration/guardrail machinery, not LLM quality.

## API

```bash
curl -X POST localhost:8002/runs -H 'Content-Type: application/json' \
  -d '{"task":"Check the expense policy, compute Q3 travel spend, and open a ticket if it exceeds budget"}'
curl localhost:8002/runs/<run_id>          # state + full trace
curl localhost:8002/approvals              # pending escalation briefs
curl -X POST localhost:8002/approvals/<id>/decide -H 'Content-Type: application/json' \
  -d '{"action":"approve","approver":"rishabh"}'   # approve|edit_approve|reject|takeover
curl localhost:8002/memory                 # episodic + semantic, DELETE to forget
curl localhost:8002/tools                  # catalogue with risk tiers + approval modes
curl localhost:8002/metrics                # Prometheus
```

Docker: `docker compose up` runs app + Celery worker + Redis + Postgres.

## Design decisions

- **Supervisor, not swarm.** One accountable planner with explicit
  dependencies beats free-form agent chatter for ops work: plans are
  inspectable, budgets enforceable, and failures attributable. Specialists
  are narrow and tool-bound; they cannot invent actions outside the registry.
- **Deterministic planner as the default.** Reproducible, free, and it makes
  the eval harness meaningful. The LLM planner is an interchangeable part
  behind the same validated schema — and forbidden/ambiguous screening stays
  deterministic either way.
- **Checkpoint in the DB, not just LangGraph memory.** Approval gates can
  wait hours; the run state must survive restarts and be visible to the API
  and worker processes. LangGraph provides graph execution + in-process
  checkpoints; the repository is the durable record.
- **Guardrails as absence, not prompts.** The strongest control is a tool
  that doesn't exist. Delete/transfer/real-send aren't "discouraged" — they
  are unrepresentable in a plan.
- **Memory with provenance and a forget path.** Agents that silently
  accumulate "facts" are a liability. Writes are explicit, recalled facts
  carry their source run, and current evidence always wins.

## Failure modes & honest limitations

- Deterministic planner is keyword routing — it handles the ops-task shapes
  in the eval set and escalates what it doesn't understand, but it is not
  general language understanding. LLM mode exists for that; its plan quality
  is **not** measured here (no live keys used in verification).
- Synthetic corpus/metrics and local-only side effects. Wiring real email,
  ticketing, or finance systems would need auth, per-user permissions, and
  audit review this portfolio build deliberately doesn't fake.
- Celery/Redis/Postgres paths are wired (compose) but were not run live in
  the build environment (no Docker); SQLite + in-process queue + ChromaDB
  are the verified path. Postgres uses the same repository SQL via psycopg.
- Semantic memory uses hashing embeddings (lexical similarity), not a
  semantic model — good enough for preference recall, weaker for paraphrase.
- Approval identity is a caller-supplied name, not authentication.

## Interview talking points

- Why supervisor delegation with dependency waves vs sequential chains or
  swarms; how parallel steps are identified and joined.
- Checkpointing for HITL: pausing a graph for hours, resuming after restart,
  edit-then-approve semantics, approval modes and why critical tier can
  never be always-allowed.
- Guardrail tiers and "absence as a control"; deterministic screening in
  front of an LLM planner.
- Three kinds of agent memory, provenance, forgetting, and why memory must
  not override evidence.
- Evaluating agents: routing accuracy, tool accuracy, escalation
  precision/recall, forbidden-action violations — and the limits of a
  synthetic deterministic eval.

## CV bullet

> Built a multi-agent orchestration system (LangGraph, FastAPI) — supervisor
> delegation to Researcher/Analyst/Writer/Operator agents with parallel step
> waves, guarded tool registry (risk tiers, idempotency, budgets, kill
> switch), persistent checkpoint/episodic/semantic memory (SQLite, ChromaDB),
> and human-in-the-loop approval gates with escalation briefs; 26-task eval
> harness measuring routing/tool accuracy and escalation precision/recall
> with zero forbidden-action violations.
