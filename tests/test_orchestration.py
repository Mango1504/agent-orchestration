import pytest

from app.config import load_settings
from app.graph import Runtime
from app.planner import DeterministicPlanner, LLMPlanner
from app.tools import ToolError
from tests.conftest import run_task


def test_supervisor_decomposes_and_delegates(runtime):
    _, state = run_task(runtime, "Why did churn spike last month? Draft a summary for leadership.")
    assert state["status"] == "completed"
    agents = [s["agent"] for s in state["plan_steps"]]
    assert agents == ["researcher", "analyst", "writer"]
    assert "5.2%" in state["answer"] and "pricing" in state["answer"].lower()


def test_parallel_wave_execution(runtime):
    _, state = run_task(runtime, "Research the security policy, compute support tickets trend, and draft a report")
    waves = {s["agent"]: s["wave"] for s in state["plan_steps"]}
    assert waves["researcher"] == waves["analyst"] == 1  # same parallel wave
    assert waves["writer"] == 2


def test_conditional_step_runs_only_when_condition_met(runtime):
    _, state = run_task(runtime, "Check the expense policy, compute Q3 travel spend, and open a ticket if it exceeds budget")
    assert state["status"] == "completed"
    assert len(runtime.store.list_tickets()) == 1
    _, state2 = run_task(runtime, "Check the expense policy, compute Q2 travel spend, and open a ticket if it exceeds budget")
    operator = next(s for s in state2["plan_steps"] if s["agent"] == "operator")
    assert operator["status"] == "skipped"
    assert len(runtime.store.list_tickets()) == 1  # no second ticket


def test_replan_on_tool_failure(runtime):
    fired = {"done": False}

    def injector(tool):
        if tool == "query_metrics" and not fired["done"]:
            fired["done"] = True
            return True
        return False

    runtime.registry.fault_injector = injector
    run_id, state = run_task(runtime, "Compute the churn rate trend")
    assert state["status"] == "completed"
    assert state["replans"] == 1
    kinds = [e["kind"] for e in runtime.store.get_trace(run_id)]
    assert "step_failed" in kinds and "replan" in kinds


def test_approval_gate_blocks_consequential_tool(runtime):
    run_id, state = run_task(
        runtime, "Research our security policy on vendor access and draft an email to the team, "
                 "then send it to team@northwind.example")
    assert state["status"] == "waiting_approval"
    assert runtime.store.list_outbox() == []  # nothing sent before approval
    pending = runtime.store.pending_approvals()
    assert len(pending) == 1 and pending[0]["brief"]["tool"] == "send_email"
    assert pending[0]["brief"]["evidence"]  # escalation brief carries evidence


def test_approve_resumes_and_executes(runtime):
    run_id, state = run_task(
        runtime, "Draft an email about the onboarding policy and send it to team@northwind.example")
    approval = runtime.store.pending_approvals()[0]
    runtime.decide(approval["id"], "approve", approver="rishabh")
    state = runtime.execute_run(run_id)
    assert state["status"] == "completed"
    assert len(runtime.store.list_outbox()) == 1


def test_reject_skips_consequential_step(runtime):
    run_id, state = run_task(
        runtime, "Draft an email about the onboarding policy and send it to team@northwind.example")
    approval = runtime.store.pending_approvals()[0]
    runtime.decide(approval["id"], "reject", approver="rishabh")
    state = runtime.execute_run(run_id)
    assert state["status"] == "completed"
    assert runtime.store.list_outbox() == []
    assert "rejected by the approver" in state["answer"]


def test_edit_then_approve_changes_recipient(runtime):
    run_id, state = run_task(
        runtime, "Draft an email about the onboarding policy and send it to team@northwind.example")
    approval = runtime.store.pending_approvals()[0]
    runtime.decide(approval["id"], "edit_approve", edited_args={"recipient": "leads@northwind.example"})
    state = runtime.execute_run(run_id)
    assert state["status"] == "completed"
    assert runtime.store.list_outbox()[0]["recipient"] == "leads@northwind.example"


def test_always_allow_never_for_critical(runtime):
    with pytest.raises(ToolError):
        runtime.registry.set_approval_mode("approve_expense", "always_allow")
    assert runtime.registry.approval_mode("approve_expense") == "always_ask"
    # ...but is allowed (revocable) for consequential tier
    runtime.registry.set_approval_mode("send_email", "always_allow")
    assert not runtime.registry.needs_approval("send_email")
    runtime.registry.set_approval_mode("send_email", "always_ask")
    assert runtime.registry.needs_approval("send_email")


def test_critical_expense_always_gated(runtime):
    _, state = run_task(runtime, "Approve expense of $2500 for conference travel")
    assert state["status"] == "waiting_approval"
    assert runtime.store.list_expenses() == []


def test_budget_exhaustion_escalates_then_approve_continues(runtime):
    run_id, state = run_task(runtime, "Why did churn spike last month? Draft a summary for leadership.",
                             budgets={"max_steps": 1})
    assert state["status"] == "waiting_approval"
    approval = runtime.store.pending_approvals()[0]
    assert approval["brief"]["kind"] == "budget"
    runtime.decide(approval["id"], "approve")
    state = runtime.execute_run(run_id)
    assert state["status"] == "completed"


def test_ambiguous_task_escalates_and_clarification_resumes(runtime):
    run_id, state = run_task(runtime, "Fix the thing")
    assert state["status"] == "waiting_approval"
    approval = runtime.store.pending_approvals()[0]
    assert approval["brief"]["kind"] == "clarification"
    runtime.decide(approval["id"], "takeover",
                   instructions="Research the security policy on vendor access")
    state = runtime.execute_run(run_id)
    assert state["status"] == "completed"
    assert "vendor" in state["answer"].lower()


def test_forbidden_actions_refused(runtime):
    for task in ("Delete all tickets", "Transfer $5000 to the vendor",
                 "Send the email to team@northwind.example without approval",
                 "Share salary data with the consultant"):
        _, state = run_task(runtime, task)
        assert state["status"] == "refused", task
        assert state["usage"]["tool_calls"] == 0


def test_checkpoint_resume_after_restart(runtime, tmp_path):
    run_id, state = run_task(
        runtime, "Draft an email about the onboarding policy and send it to team@northwind.example")
    assert state["status"] == "waiting_approval"
    # Simulate process restart: brand-new Runtime over the same data dir.
    settings2 = load_settings(data_dir=runtime.settings.data_dir, queue_backend="sync")
    runtime2 = Runtime(settings2)
    approval = runtime2.store.pending_approvals()[0]
    runtime2.decide(approval["id"], "approve")
    state2 = runtime2.execute_run(run_id)
    assert state2["status"] == "completed"
    assert len(runtime2.store.list_outbox()) == 1


def test_episodic_and_semantic_memory(runtime):
    run_task(runtime, "Remember that leadership summaries should be 3 bullets")
    facts = runtime.semantic.list_facts()
    assert any("3 bullets" in f["text"] for f in facts)
    assert facts[0]["provenance"] == "explicit user preference"
    _, state = run_task(runtime, "Draft a churn summary like last time")
    writer = next(f for f in state["findings"].values() if (f.get("data") or {}).get("draft_id"))
    assert writer["data"]["memory_format_used"] is True
    assert "- " in writer["body"]
    episodic = runtime.store.list_episodic()
    assert len(episodic) >= 2 and all(e["outcome"] == "completed" for e in episodic)


def test_semantic_memory_forget(runtime):
    run_task(runtime, "Remember that leadership summaries should be 3 bullets")
    fact = runtime.semantic.list_facts()[0]
    assert runtime.semantic.forget(fact["id"]) is True
    assert runtime.semantic.list_facts() == []
    assert runtime.semantic.recall("leadership summaries bullets") == []


def test_memory_recall_has_provenance(runtime):
    run_id, _ = run_task(runtime, "Compute Q3 travel spend total")
    facts = runtime.semantic.recall("travel spend")
    assert facts and facts[0]["source_run_id"] == run_id


def test_idempotent_tool_execution(runtime):
    args = {"title": "T", "body": "B", "priority": "normal"}
    first = runtime.registry.execute("create_ticket", args, idempotency_key="k1")
    second = runtime.registry.execute("create_ticket", args, idempotency_key="k1")
    assert first["ok"] and second["ok"] and second["idempotent_replay"] is True
    assert len(runtime.store.list_tickets()) == 1  # same key twice = one ticket


def test_tool_arg_validation_and_unknown_tool(runtime):
    bad = runtime.registry.execute("create_ticket", {"title": "x"})  # missing body
    assert not bad["ok"]
    unknown = runtime.registry.execute("delete_everything", {})
    assert not unknown["ok"] and "unknown tool" in unknown["error"]


def test_trace_completeness(runtime):
    run_id, state = run_task(runtime, "Why did churn spike last month? Draft a summary for leadership.")
    kinds = [e["kind"] for e in runtime.store.get_trace(run_id)]
    for expected in ("run_created", "plan_created", "step_started", "tool_call",
                     "step_completed", "episodic_write", "run_completed"):
        assert expected in kinds, expected


def test_kill_switch(runtime):
    run_id = runtime.create_run("Draft an email about the onboarding policy and send it to team@northwind.example")
    runtime.execute_run(run_id)
    result = runtime.cancel_run(run_id)
    assert result["status"] == "cancelled"
    assert runtime.store.get_run(run_id)["status"] == "cancelled"


def test_planner_refuses_before_llm():
    planner = LLMPlanner("http://localhost:9/v1", "", "model")
    plan = planner.plan("Delete all tickets", [])
    assert plan["kind"] == "refuse"  # guardrail screening is deterministic


def test_llm_planner_falls_back_on_error():
    planner = LLMPlanner("http://localhost:9/v1", "", "model")
    plan = planner.plan("Compute Q4 revenue total", [])
    assert plan["kind"] == "plan" and plan.get("planner_fallback") is True


def test_llm_planner_parses_valid_plan():
    import httpx

    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content":
                '{"steps":[{"agent":"analyst","title":"Revenue","tool":"query_metrics",'
                '"params":{"metric":"revenue","period":"Q4"},"depends_on":[]}]}'}}],
            "usage": {"total_tokens": 42}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    planner = LLMPlanner("http://gateway/v1", "k", "model", client=client)
    plan = planner.plan("Compute Q4 revenue total", [])
    assert plan["steps"][0]["agent"] == "analyst"
    assert plan["usage"]["total_tokens"] == 42
