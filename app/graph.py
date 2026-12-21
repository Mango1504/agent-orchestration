"""Supervisor runtime on LangGraph.

Graph: entry → plan → execute (parallel waves of ready steps) → synthesize,
with execute looping until steps finish, an approval gate pauses the run
(status waiting_approval, checkpointed in the DB), or a budget/failure
escalation pauses it. Resuming re-invokes the graph from the DB checkpoint,
so a run survives process restart mid-plan. LangGraph's MemorySaver holds
in-process checkpoints per thread; the DB checkpoint is the durable one.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .agents import AgentContext, StepFailure, run_agent
from .config import Settings
from .corpus import Corpus, Metrics
from .memory import SemanticMemory
from .metrics import MetricsRegistry
from .planner import DeterministicPlanner, LLMPlanner
from .store import Store, now_iso
from .tools import ToolRegistry, redact


class RunState(TypedDict, total=False):
    run_id: str
    task: str
    status: str
    phase: str  # new | execute | waiting | done
    plan_steps: list
    findings: dict
    memory_facts: list
    confidence: float
    plan_reason: str
    budgets: dict
    usage: dict
    approved_steps: dict
    pending_approval_id: str
    answer: str
    error: str
    wave: int
    replans: int
    planner: str


class Runtime:
    def __init__(self, settings: Settings, store: Store | None = None):
        self.settings = settings
        self.store = store or Store(settings.db_path, settings.database_url)
        self.corpus = Corpus(settings.corpus_dir)
        self.metrics_data = Metrics(settings.metrics_csv)
        self.registry = ToolRegistry(self.store, self.corpus, self.metrics_data,
                                     settings.tool_timeout_seconds, settings.tool_output_cap_chars)
        self.semantic = SemanticMemory(self.store, settings.data_dir)
        self.metrics = MetricsRegistry()
        if settings.planner_mode == "llm" and settings.llm_configured:
            self.planner = LLMPlanner(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
        else:
            self.planner = DeterministicPlanner()
        self._run_locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self.graph = self._build_graph()

    # -- graph construction ---------------------------------------------------
    def _build_graph(self):
        g = StateGraph(RunState)
        g.add_node("entry", lambda s: s)
        g.add_node("plan", self._plan_node)
        g.add_node("execute", self._execute_node)
        g.add_node("synthesize", self._synthesize_node)
        g.add_edge(START, "entry")
        g.add_conditional_edges("entry", lambda s: "plan" if s.get("phase") == "new" else "execute",
                                {"plan": "plan", "execute": "execute"})
        g.add_conditional_edges("plan", self._after_plan,
                                {"execute": "execute", "end": END})
        g.add_conditional_edges("execute", self._after_execute,
                                {"execute": "execute", "synthesize": "synthesize", "end": END})
        g.add_edge("synthesize", END)
        return g.compile(checkpointer=MemorySaver())

    @staticmethod
    def _after_plan(state: RunState) -> str:
        return "execute" if state.get("phase") == "execute" else "end"

    @staticmethod
    def _after_execute(state: RunState) -> str:
        if state.get("phase") == "waiting" or state.get("status") in (
                "failed", "cancelled", "refused", "waiting_approval"):
            return "end"
        if any(s["status"] == "pending" for s in state.get("plan_steps", [])):
            return "execute"
        return "synthesize"

    # -- run lifecycle ----------------------------------------------------------
    def create_run(self, task: str, budgets: dict | None = None) -> str:
        state: RunState = {
            "task": task, "status": "queued", "phase": "new", "plan_steps": [],
            "findings": {}, "memory_facts": [], "confidence": 0.0, "plan_reason": "",
            "budgets": {
                "max_steps": (budgets or {}).get("max_steps", self.settings.max_steps),
                "max_tool_calls": (budgets or {}).get("max_tool_calls", self.settings.max_tool_calls),
                "max_wall_seconds": (budgets or {}).get("max_wall_seconds", self.settings.max_wall_seconds),
                "max_llm_tokens": (budgets or {}).get("max_llm_tokens", self.settings.max_llm_tokens),
            },
            "usage": {"steps_executed": 0, "tool_calls": 0, "llm_tokens": 0},
            "approved_steps": {}, "pending_approval_id": "", "answer": "", "error": "",
            "wave": 0, "replans": 0, "planner": self.planner.name,
        }
        run_id = self.store.create_run(task, dict(state))
        self.store.add_trace(run_id, "run_created", "supervisor", {"task": task, "budgets": state["budgets"]})
        self.metrics.inc("orchestrator_runs_created_total")
        return run_id

    def _lock_for(self, run_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._run_locks.setdefault(run_id, threading.Lock())

    def execute_run(self, run_id: str) -> dict:
        with self._lock_for(run_id):
            row = self.store.get_run(run_id)
            if not row:
                raise KeyError(run_id)
            state: RunState = row["state"]
            if state.get("phase") == "done":
                return state
            state["_segment_started"] = time.time()  # type: ignore[typeddict-unknown-key]
            result = self.graph.invoke(state, config={"configurable": {"thread_id": run_id},
                                                       "recursion_limit": 100})
            result.pop("_segment_started", None)
            self.store.save_checkpoint(run_id, result)
            return result

    def cancel_run(self, run_id: str) -> dict:
        self.store.set_preference(f"cancel:{run_id}", "1")
        row = self.store.get_run(run_id)
        if row and row["state"].get("status") in ("queued", "waiting_approval"):
            state = row["state"]
            state["status"], state["phase"] = "cancelled", "done"
            self.store.save_checkpoint(run_id, state)
            self.store.add_trace(run_id, "run_cancelled", "human", {})
            self._record_episodic(state, "cancelled", "Cancelled by human.")
        return {"run_id": run_id, "status": "cancelled"}

    # -- nodes ------------------------------------------------------------------
    def _checkpoint(self, state: RunState) -> RunState:
        clean = {k: v for k, v in state.items() if not k.startswith("_")}
        self.store.save_checkpoint(state["run_id"], clean)
        return state

    def _plan_node(self, state: RunState) -> RunState:
        run_id, task = state["run_id"], state["task"]
        state["status"] = "planning"
        recall_query = task
        if any(k in task.lower() for k in ("like last time", "as before", "usual format", "previous")):
            recall_query = task + " summary format preference bullets leadership"
        facts = self.semantic.recall(recall_query)
        state["memory_facts"] = facts
        if facts:
            self.store.add_trace(run_id, "memory_read", "supervisor",
                                 {"facts": [{"text": f["text"], "score": f["score"],
                                             "source_run_id": f.get("source_run_id")} for f in facts],
                                  "note": "Memory informs planning; it never overrides current evidence."})
        plan = self.planner.plan(task, facts)
        usage = plan.get("usage") or {}
        if usage.get("total_tokens"):
            state["usage"]["llm_tokens"] += int(usage["total_tokens"])
        state["confidence"], state["plan_reason"] = plan["confidence"], plan["reason"]
        if plan["kind"] == "refuse":
            state.update(status="refused", phase="done", answer=plan["reason"])
            self.store.add_trace(run_id, "refused", "supervisor", {"reason": plan["reason"]})
            self.metrics.inc("orchestrator_refusals_total")
            self._record_episodic(state, "refused", plan["reason"])
            return self._checkpoint(state)
        if plan["kind"] == "escalate":
            brief = self._brief(state, kind="clarification",
                                what=f"Clarify the task before acting: {task}",
                                why=plan["reason"], risk="Acting on a guess could do the wrong work.",
                                alternatives=["Edit the task with concrete scope", "Reject to cancel"])
            return self._pause_for_approval(state, brief, "low supervisor confidence")
        state["plan_steps"] = plan["steps"]
        state["phase"] = "execute"
        state["status"] = "running"
        self.store.add_trace(run_id, "plan_created", "supervisor",
                             {"confidence": plan["confidence"], "reason": plan["reason"],
                              "planner": self.planner.name,
                              "steps": [{k: s[k] for k in ("id", "agent", "title", "tool", "depends_on")}
                                        for s in plan["steps"]]})
        return self._checkpoint(state)

    def _brief(self, state: RunState, kind: str, what: str, why: str, risk: str,
               alternatives: list[str], step: dict | None = None, proposed_args: dict | None = None) -> dict:
        evidence = [f["summary"] for f in state.get("findings", {}).values() if f.get("summary")]
        return {"kind": kind, "run_id": state["run_id"], "task": state["task"],
                "step_id": step["id"] if step else None,
                "tool": step["tool"] if step else None,
                "risk_tier": self.registry.tools[step["tool"]].risk if step and step.get("tool") else None,
                "what": what, "why": why, "evidence": evidence, "risk": risk,
                "alternatives": alternatives, "proposed_args": redact(proposed_args or {}),
                "confidence": state.get("confidence"),
                "timeout_policy": f"Escalations wait up to {self.settings.escalation_timeout_hours}h; "
                                  "on timeout the run stays paused (never auto-approved) and can be cancelled."}

    def _pause_for_approval(self, state: RunState, brief: dict, reason: str) -> RunState:
        approval_id = self.store.create_approval(state["run_id"], brief)
        state.update(status="waiting_approval", phase="waiting", pending_approval_id=approval_id)
        self.store.add_trace(state["run_id"], "escalation", "supervisor",
                             {"approval_id": approval_id, "reason": reason, "brief": brief})
        self.metrics.inc("orchestrator_escalations_total", {"kind": brief["kind"]})
        return self._checkpoint(state)

    def _budget_exceeded(self, state: RunState) -> str | None:
        b, u = state["budgets"], state["usage"]
        if u["steps_executed"] >= b["max_steps"]:
            return f"step budget exhausted ({u['steps_executed']}/{b['max_steps']})"
        if u["tool_calls"] >= b["max_tool_calls"]:
            return f"tool-call budget exhausted ({u['tool_calls']}/{b['max_tool_calls']})"
        if u["llm_tokens"] > b["max_llm_tokens"]:
            return f"LLM token budget exceeded ({u['llm_tokens']}/{b['max_llm_tokens']})"
        started = state.get("_segment_started")  # type: ignore[attr-defined]
        if started and time.time() - started > b["max_wall_seconds"]:
            return f"wall-time budget exceeded ({b['max_wall_seconds']}s)"
        return None

    def _execute_node(self, state: RunState) -> RunState:
        run_id = state["run_id"]
        if self.store.get_preference(f"cancel:{run_id}") == "1":
            state.update(status="cancelled", phase="done")
            self.store.add_trace(run_id, "run_cancelled", "human", {"kill_switch": True})
            self._record_episodic(state, "cancelled", "Kill switch used.")
            return self._checkpoint(state)
        steps = state["plan_steps"]
        by_id = {s["id"]: s for s in steps}
        ready = [s for s in steps if s["status"] == "pending"
                 and all(by_id[d]["status"] in ("completed", "skipped", "rejected") for d in s["depends_on"])]
        if not ready:
            if any(s["status"] == "pending" for s in steps):
                state.update(status="failed", phase="done", error="plan deadlock: dependencies never satisfied")
                self.store.add_trace(run_id, "run_failed", "supervisor", {"error": state["error"]})
                self._record_episodic(state, "failed", state["error"])
            return self._checkpoint(state)

        # Conditional steps: evaluate against findings before running.
        runnable = []
        for step in ready:
            cond = step.get("condition")
            if cond:
                finding = state["findings"].get(cond["finding"], {})
                value = (finding.get("data") or {}).get(cond["field"])
                satisfied = value is not None and value > cond["value"]
                self.store.add_trace(run_id, "condition_evaluated", "supervisor",
                                     {"step_id": step["id"], "label": cond["label"],
                                      "value": value, "threshold": cond["value"], "satisfied": satisfied})
                if not satisfied:
                    step["status"] = "skipped"
                    continue
            runnable.append(step)
        if not runnable:
            return self._checkpoint(state)

        exceeded = self._budget_exceeded(state)
        if exceeded:
            brief = self._brief(state, kind="budget",
                                what=f"Continue past the run budget? ({exceeded})",
                                why="Guardrail budget reached before the plan finished.",
                                risk="Unbounded agent loops burn cost/time; approval raises limits enough to finish the plan.",
                                alternatives=["Approve to raise limits and continue", "Reject to stop the run"])
            return self._pause_for_approval(state, brief, exceeded)

        # Approval gate: consequential/critical tools pause the whole run.
        for step in runnable:
            tool = step.get("tool")
            if tool and self.registry.needs_approval(tool) and step["id"] not in state["approved_steps"]:
                proposed = dict(step["params"])
                draft = next((f for f in state["findings"].values() if f.get("subject")), None)
                if draft:
                    proposed.setdefault("subject", draft["subject"])
                brief = self._brief(
                    state, kind="tool_approval", step=step, proposed_args=proposed,
                    what=f"{step['agent']} wants to run {tool}: {step['title']}",
                    why="This action is consequential and requires human approval by policy.",
                    risk=f"Risk tier '{self.registry.tools[tool].risk}'. Executes only in local stores in this system.",
                    alternatives=["Approve once", "Edit arguments then approve",
                                  "Always allow this tool (not for critical tier)", "Reject this step"])
                return self._pause_for_approval(state, brief, f"approval required for {tool}")

        state["wave"] += 1
        wave = state["wave"]
        for step in runnable:
            step["wave"] = wave
            self.store.add_trace(run_id, "step_started", step["agent"],
                                 {"step_id": step["id"], "title": step["title"], "wave": wave,
                                  "parallel_wave_size": len(runnable)})
        usage_lock = threading.Lock()

        def execute_tool(name: str, args: dict, key: str | None) -> dict:
            outcome = self.registry.execute(name, args, key)
            with usage_lock:
                state["usage"]["tool_calls"] += 1
            self.metrics.inc("orchestrator_tool_calls_total",
                             {"tool": name, "ok": str(outcome["ok"]).lower()})
            self.metrics.observe("orchestrator_tool_latency_seconds", outcome["latency_ms"] / 1000)
            self.store.add_trace(run_id, "tool_call", "tool",
                                 {"tool": name, "args": redact(args), "ok": outcome["ok"],
                                  "latency_ms": outcome["latency_ms"],
                                  "idempotent_replay": outcome.get("idempotent_replay", False),
                                  "error": outcome.get("error")})
            return outcome

        def run_step(step: dict) -> tuple[dict, dict | None, str | None]:
            ctx = AgentContext(state["task"], dict(state["findings"]), state["memory_facts"],
                               execute_tool, self.settings.rag_base_url)
            started = time.perf_counter()
            try:
                finding = run_agent(step, ctx, run_id)
                self.metrics.observe("orchestrator_step_latency_seconds", time.perf_counter() - started)
                return step, finding, None
            except StepFailure as exc:
                return step, None, str(exc)

        with ThreadPoolExecutor(max_workers=max(1, len(runnable))) as pool:
            results = list(pool.map(run_step, runnable))

        for step, finding, error in results:
            state["usage"]["steps_executed"] += 1
            if error is None:
                step["status"] = "completed"
                state["findings"][step["id"]] = finding
                self.store.add_trace(run_id, "step_completed", step["agent"],
                                     {"step_id": step["id"], "wave": wave, "summary": finding["summary"],
                                      "citations": finding.get("citations", [])})
                if finding.get("memory_write"):
                    fact_id = self.semantic.remember(finding["memory_write"], run_id,
                                                     "explicit user preference")
                    self.store.add_trace(run_id, "memory_write", "supervisor",
                                         {"fact_id": fact_id, "text": finding["memory_write"],
                                          "provenance": "explicit user preference"})
            else:
                step["attempts"] += 1
                self.store.add_trace(run_id, "step_failed", step["agent"],
                                     {"step_id": step["id"], "attempt": step["attempts"], "error": error})
                if step["attempts"] < 2:
                    # Bounded re-plan: broaden parameters and retry once.
                    state["replans"] += 1
                    if step["agent"] == "analyst":
                        step["params"]["period"] = "all"
                    if step["agent"] == "researcher":
                        step["params"]["query"] = state["task"]
                    self.store.add_trace(run_id, "replan", "supervisor",
                                         {"step_id": step["id"], "action": "retry with broadened parameters",
                                          "attempt": step["attempts"] + 1})
                else:
                    brief = self._brief(state, kind="failure", step=step,
                                        what=f"Step '{step['title']}' failed twice: {error}",
                                        why="Bounded retries exhausted; supervisor will not loop forever.",
                                        risk="Continuing may produce partial/incorrect results.",
                                        alternatives=["Approve to skip this step and continue",
                                                      "Reject to fail the run"])
                    return self._pause_for_approval(state, brief, "step failure after retries")
        return self._checkpoint(state)

    def _synthesize_node(self, state: RunState) -> RunState:
        run_id = state["run_id"]
        parts = []
        for step in state["plan_steps"]:
            finding = state["findings"].get(step["id"])
            if finding:
                parts.append(f"[{step['agent']}] {finding['summary']}")
            elif step["status"] == "skipped":
                parts.append(f"[{step['agent']}] Skipped '{step['title']}' — condition not met.")
            elif step["status"] == "rejected":
                parts.append(f"[{step['agent']}] '{step['title']}' was rejected by the approver and not executed.")
        state["answer"] = "\n".join(parts) or "No findings."
        state.update(status="completed", phase="done")
        # Explicit, auditable memory writes: episodic always; semantic outcome
        # facts for analyst results so follow-ups can reuse them with provenance.
        self._record_episodic(state, "completed", state["answer"][:500])
        for step in state["plan_steps"]:
            finding = state["findings"].get(step["id"]) or {}
            if step["agent"] == "analyst" and finding.get("summary"):
                fact_id = self.semantic.remember(
                    f"Finding from run {run_id}: {finding['summary']}", run_id, "completed run outcome")
                self.store.add_trace(run_id, "memory_write", "supervisor",
                                     {"fact_id": fact_id, "text": finding["summary"],
                                      "provenance": "completed run outcome"})
        self.store.add_trace(run_id, "run_completed", "supervisor",
                             {"answer": state["answer"], "usage": state["usage"],
                              "waves": state["wave"], "replans": state["replans"]})
        self.metrics.inc("orchestrator_runs_completed_total")
        return self._checkpoint(state)

    def _record_episodic(self, state: RunState, outcome: str, summary: str) -> None:
        self.store.add_episodic(state["run_id"], state["task"], outcome, summary)
        self.store.add_trace(state["run_id"], "episodic_write", "supervisor",
                             {"outcome": outcome})

    # -- human decisions ---------------------------------------------------------
    def decide(self, approval_id: str, action: str, approver: str = "human",
               edited_args: dict | None = None, instructions: str = "",
               approval_mode: str = "allow_once") -> dict:
        """action: approve | edit_approve | reject | takeover.
        Returns the run state after resuming (caller may dispatch async)."""
        approval = self.store.get_approval(approval_id)
        if not approval:
            raise KeyError(approval_id)
        if approval["status"] != "pending":
            raise ValueError(f"approval already {approval['status']}")
        run_id = approval["run_id"]
        row = self.store.get_run(run_id)
        state: RunState = row["state"]
        brief = approval["brief"]
        decision = {"action": action, "approver": approver, "edited_args": edited_args or {},
                    "instructions": instructions, "approval_mode": approval_mode, "ts": now_iso()}
        self.store.decide_approval(approval_id, "approved" if action != "reject" else "rejected", decision)
        self.store.add_trace(run_id, "approval_decision", approver,
                             {"approval_id": approval_id, **decision})
        state["pending_approval_id"] = ""
        kind = brief["kind"]
        step = next((s for s in state["plan_steps"] if s["id"] == brief.get("step_id")), None)

        if action == "reject":
            if kind == "tool_approval" and step:
                step["status"] = "rejected"
                state.update(status="running", phase="execute")
            elif kind == "failure" and step:
                state.update(status="failed", phase="done",
                             error=f"step '{step['title']}' failed and human chose to stop")
                self._record_episodic(state, "failed", state["error"])
            else:  # clarification / budget rejected
                state.update(status="cancelled", phase="done",
                             answer="Run cancelled at escalation gate by human decision.")
                self._record_episodic(state, "cancelled", state["answer"])
            self.store.save_checkpoint(run_id, state)
            return state

        if kind == "clarification" or action == "takeover":
            extra = instructions or (edited_args or {}).get("task", "")
            if extra:
                state["task"] = f"{state['task']} — clarification: {extra}"
            state.update(status="planning", phase="new", plan_steps=[], findings={})
            self.store.save_checkpoint(run_id, state)
            return state

        if kind == "budget":
            remaining = sum(1 for s in state["plan_steps"] if s["status"] == "pending")
            state["budgets"]["max_steps"] = state["usage"]["steps_executed"] + remaining + 1
            state["budgets"]["max_tool_calls"] = max(state["budgets"]["max_tool_calls"] * 2,
                                                    state["usage"]["tool_calls"] + remaining + 5)
            state["budgets"]["max_wall_seconds"] *= 2
            state["budgets"]["max_llm_tokens"] *= 2
            state.update(status="running", phase="execute")
            self.store.save_checkpoint(run_id, state)
            return state

        if kind == "failure" and step:
            step["status"] = "skipped"  # approve = skip failed step, continue
            state.update(status="running", phase="execute")
            self.store.save_checkpoint(run_id, state)
            return state

        # tool_approval approve / edit_approve
        if step:
            if edited_args:
                step["params"].update(edited_args)
                self.store.add_trace(run_id, "approval_edit", approver,
                                     {"step_id": step["id"], "edited_args": redact(edited_args)})
            if approval_mode == "always_allow":
                # Raises for critical tier — the refusal is the guardrail.
                self.registry.set_approval_mode(step["tool"], "always_allow")
            state["approved_steps"][step["id"]] = decision
        state.update(status="running", phase="execute")
        self.store.save_checkpoint(run_id, state)
        return state
