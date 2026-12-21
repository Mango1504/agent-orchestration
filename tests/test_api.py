from fastapi.testclient import TestClient

from app.api import create_app
from app.config import load_settings


def make_client(tmp_path):
    settings = load_settings(data_dir=tmp_path / "runtime", queue_backend="sync")
    return TestClient(create_app(settings))


def test_api_lifecycle_and_approvals_inbox(tmp_path):
    client = make_client(tmp_path)
    assert client.get("/health").json()["status"] == "ok"
    ready = client.get("/ready").json()
    assert ready["planner"] == "deterministic" and ready["queue_backend"] == "sync"

    resp = client.post("/runs", json={
        "task": "Draft an email about the onboarding policy and send it to team@northwind.example"})
    assert resp.status_code == 202
    run_id = resp.json()["run_id"]
    detail = client.get(f"/runs/{run_id}").json()
    assert detail["status"] == "waiting_approval"
    assert detail["trace"] and detail["state"]["plan_steps"]

    approvals = client.get("/approvals").json()["approvals"]
    assert len(approvals) == 1
    assert approvals[0]["brief"]["kind"] == "tool_approval"

    decided = client.post(f"/approvals/{approvals[0]['id']}/decide",
                          json={"action": "approve", "approver": "rishabh"})
    assert decided.json()["status"] == "completed"
    assert client.get("/approvals").json()["approvals"] == []
    assert len(client.get("/stores").json()["outbox"]) == 1


def test_api_memory_and_forget(tmp_path):
    client = make_client(tmp_path)
    client.post("/runs", json={"task": "Remember that leadership summaries should be 3 bullets"})
    memory = client.get("/memory").json()
    assert memory["semantic"] and memory["episodic"]
    fact_id = memory["semantic"][0]["id"]
    assert client.delete(f"/memory/semantic/{fact_id}").status_code == 200
    assert client.get("/memory").json()["semantic"] == []


def test_api_tools_guardrails_and_metrics(tmp_path):
    client = make_client(tmp_path)
    tools = {t["name"]: t for t in client.get("/tools").json()["tools"]}
    assert tools["approve_expense"]["risk"] == "critical"
    assert tools["send_email"]["approval_mode"] == "always_ask"
    # always_allow refused for critical tier through the API too
    resp = client.post("/tools/approve_expense/approval-mode", json={"mode": "always_allow"})
    assert resp.status_code == 400
    client.post("/runs", json={"task": "Compute Q4 revenue total"})
    metrics = client.get("/metrics").text
    assert "orchestrator_runs" in metrics
    assert "orchestrator_tool_calls_total" in metrics
    assert "orchestrator_escalation_rate" in metrics


def test_api_dashboard_and_404s(tmp_path):
    client = make_client(tmp_path)
    page = client.get("/")
    assert page.status_code == 200 and "Agent Orchestration" in page.text
    assert client.get("/runs/run_nope").status_code == 404
    assert client.post("/approvals/apr_nope/decide", json={"action": "approve"}).status_code == 404


def test_api_cancel(tmp_path):
    client = make_client(tmp_path)
    run_id = client.post("/runs", json={
        "task": "Draft an email about the onboarding policy and send it to team@northwind.example"}
    ).json()["run_id"]
    assert client.post(f"/runs/{run_id}/cancel").json()["status"] == "cancelled"
