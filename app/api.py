"""FastAPI surface: runs, approvals inbox, memory, tools, metrics, dashboard."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .config import Settings, load_settings
from .dashboard import DASHBOARD_HTML
from .graph import Runtime
from .queueing import Dispatcher
from .tools import ToolError


class CreateRun(BaseModel):
    task: str = Field(min_length=1, max_length=2000)
    budgets: dict | None = None


class Decision(BaseModel):
    action: str = Field(pattern="^(approve|edit_approve|reject|takeover)$")
    approver: str = "human"
    edited_args: dict | None = None
    instructions: str = ""
    approval_mode: str = Field(default="allow_once", pattern="^(allow_once|always_allow|always_ask)$")


class ApprovalMode(BaseModel):
    mode: str


def create_app(settings: Settings | None = None, runtime: Runtime | None = None) -> FastAPI:
    settings = settings or load_settings()
    runtime = runtime or Runtime(settings)
    dispatcher = Dispatcher(runtime, settings.queue_backend)
    app = FastAPI(title="Agent Orchestration System", version="1.0.0")
    app.state.runtime = runtime
    app.state.dispatcher = dispatcher
    app.state.settings = settings

    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        return DASHBOARD_HTML

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        return {"status": "ready", "planner": runtime.planner.name,
                "queue_backend": settings.queue_backend,
                "store_backend": runtime.store.backend,
                "semantic_backend": runtime.semantic.backend,
                "llm_configured": settings.llm_configured,
                "rag_endpoint": bool(settings.rag_base_url),
                "corpus_chunks": len(runtime.corpus.chunks)}

    @app.post("/runs", status_code=202)
    def create_run(body: CreateRun):
        run_id = runtime.create_run(body.task, body.budgets)
        backend = dispatcher.dispatch(run_id)
        row = runtime.store.get_run(run_id)
        return {"run_id": run_id, "status": row["status"], "queue_backend": backend}

    @app.get("/runs")
    def list_runs(limit: int = 50):
        return {"runs": runtime.store.list_runs(limit)}

    @app.get("/runs/{run_id}")
    def get_run(run_id: str):
        row = runtime.store.get_run(run_id)
        if not row:
            raise HTTPException(404, "run not found")
        return {"run_id": run_id, "task": row["task"], "status": row["status"],
                "state": row["state"], "trace": runtime.store.get_trace(run_id)}

    @app.post("/runs/{run_id}/cancel")
    def cancel_run(run_id: str):
        if not runtime.store.get_run(run_id):
            raise HTTPException(404, "run not found")
        return runtime.cancel_run(run_id)

    @app.get("/approvals")
    def approvals():
        return {"approvals": runtime.store.pending_approvals()}

    @app.post("/approvals/{approval_id}/decide")
    def decide(approval_id: str, body: Decision):
        try:
            state = runtime.decide(approval_id, body.action, body.approver,
                                   body.edited_args, body.instructions, body.approval_mode)
        except KeyError:
            raise HTTPException(404, "approval not found")
        except (ValueError, ToolError) as exc:
            raise HTTPException(409, str(exc))
        if state.get("phase") in ("execute", "new"):
            dispatcher.dispatch(state["run_id"])
            row = runtime.store.get_run(state["run_id"])
            state = row["state"]
        return {"run_id": state["run_id"], "status": state["status"], "answer": state.get("answer", "")}

    # Convenience aliases matching the spec's route shape.
    @app.post("/runs/{run_id}/approve")
    def approve_run(run_id: str, body: Decision | None = None):
        return _decide_for_run(run_id, "approve", body)

    @app.post("/runs/{run_id}/reject")
    def reject_run(run_id: str, body: Decision | None = None):
        return _decide_for_run(run_id, "reject", body)

    @app.post("/runs/{run_id}/edit")
    def edit_run(run_id: str, body: Decision):
        return _decide_for_run(run_id, "edit_approve", body)

    def _decide_for_run(run_id: str, action: str, body: Decision | None):
        pending = [a for a in runtime.store.pending_approvals() if a["run_id"] == run_id]
        if not pending:
            raise HTTPException(404, "no pending approval for this run")
        body = body or Decision(action=action)
        return decide(pending[0]["id"], Decision(action=action, approver=body.approver,
                                                 edited_args=body.edited_args,
                                                 instructions=body.instructions,
                                                 approval_mode=body.approval_mode))

    @app.get("/memory")
    def memory():
        return {"semantic": runtime.semantic.list_facts(),
                "episodic": runtime.store.list_episodic(),
                "semantic_backend": runtime.semantic.backend}

    @app.delete("/memory/semantic/{fact_id}")
    def forget(fact_id: str):
        if not runtime.semantic.forget(fact_id):
            raise HTTPException(404, "fact not found")
        return {"forgotten": fact_id}

    @app.get("/tools")
    def tools():
        return {"tools": runtime.registry.catalogue()}

    @app.post("/tools/{tool_name}/approval-mode")
    def set_mode(tool_name: str, body: ApprovalMode):
        try:
            return runtime.registry.set_approval_mode(tool_name, body.mode)
        except ToolError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/stores")
    def stores():
        return {"tickets": runtime.store.list_tickets(), "drafts": runtime.store.list_drafts(),
                "outbox": runtime.store.list_outbox(), "expenses": runtime.store.list_expenses()}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        return runtime.metrics.render(runtime.store)

    return app
