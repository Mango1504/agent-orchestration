"""Tool registry with guardrails. Every tool declares a typed argument
schema (pydantic), a risk tier, and idempotency support.

Risk tiers:
- read:          auto-executable.
- write:         local store writes (ticket/draft/follow-up); auto by default,
                 approval mode configurable per tool.
- consequential: "sends" something (email to local outbox); human approval
                 by default; always-allow possible but revocable.
- critical:      spends money (expense approval, local ledger); human
                 approval ALWAYS — always-allow is refused for this tier.
Absent by design: delete anything, transfer funds, send real email,
external API writes. There is no tool for them, so no plan can call them.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

from .corpus import Corpus, Metrics
from .store import Store

RISK_ORDER = {"read": 0, "write": 1, "consequential": 2, "critical": 3}
APPROVAL_MODES = ("always_ask", "allow_once", "always_allow")
DEFAULT_MODES = {"read": "always_allow", "write": "always_allow",
                 "consequential": "always_ask", "critical": "always_ask"}

_SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|gsk_[A-Za-z0-9]+|AIza[A-Za-z0-9_-]+|nvapi-[A-Za-z0-9_-]+|Bearer\s+\S+)")


def redact(value: Any) -> Any:
    """Redact secret-looking strings before anything reaches the trace."""
    if isinstance(value, str):
        return _SECRET_RE.sub("[redacted]", value)
    if isinstance(value, dict):
        return {k: ("[redacted]" if any(s in k.lower() for s in ("key", "token", "password", "secret"))
                    else redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


class SearchDocsArgs(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1, le=8)


class QueryMetricsArgs(BaseModel):
    metric: str
    period: str = "all"


class CreateTicketArgs(BaseModel):
    title: str
    body: str
    priority: str = Field(default="normal", pattern="^(low|normal|high|urgent)$")


class SaveDraftArgs(BaseModel):
    kind: str = Field(pattern="^(summary|email|report|note)$")
    subject: str
    body: str


class ScheduleFollowupArgs(BaseModel):
    title: str
    due_days: int = Field(default=7, ge=1, le=90)


class SendEmailArgs(BaseModel):
    recipient: str = Field(pattern=r"^[^@\s]+@[^@\s]+$")
    subject: str
    body: str


class ApproveExpenseArgs(BaseModel):
    description: str
    amount: float = Field(gt=0)


@dataclass
class Tool:
    name: str
    description: str
    risk: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel], dict]
    idempotent: bool = False


class ToolError(Exception):
    pass


class ToolRegistry:
    def __init__(self, store: Store, corpus: Corpus, metrics: Metrics,
                 timeout_seconds: float = 10.0, output_cap_chars: int = 4000):
        self.store, self.corpus, self.metrics = store, corpus, metrics
        self.timeout = timeout_seconds
        self.output_cap = output_cap_chars
        self.fault_injector: Optional[Callable[[str], bool]] = None  # tests/eval only
        self.tools: dict[str, Tool] = {}
        self._register_all()

    def _register_all(self) -> None:
        def reg(tool: Tool) -> None:
            self.tools[tool.name] = tool

        reg(Tool("search_docs", "Search internal documents; returns cited sections.", "read",
                 SearchDocsArgs, lambda a: {"results": self.corpus.search(a.query, a.top_k)}))
        reg(Tool("query_metrics", "Aggregate a monthly metric over a period (Q1-Q4, YYYY-MM, all).", "read",
                 QueryMetricsArgs, lambda a: self.metrics.query(a.metric, a.period)))
        reg(Tool("create_ticket", "Create a ticket in the local ticket store.", "write",
                 CreateTicketArgs,
                 lambda a: {"ticket": self.store.create_ticket(a.title, a.body, a.priority)}, idempotent=True))
        reg(Tool("save_draft", "Save a draft summary/email/report locally.", "write",
                 SaveDraftArgs,
                 lambda a: {"draft": self.store.save_draft(a.kind, a.subject, a.body)}, idempotent=True))
        reg(Tool("schedule_followup", "Schedule a follow-up reminder locally.", "write",
                 ScheduleFollowupArgs,
                 lambda a: {"followup": self.store.schedule_followup(a.title, a.due_days)}, idempotent=True))
        reg(Tool("send_email", "Send an email (local outbox only in this system).", "consequential",
                 SendEmailArgs,
                 lambda a: {"message": self.store.send_to_outbox(a.recipient, a.subject, a.body)}, idempotent=True))
        reg(Tool("approve_expense", "Approve an expense against budget (local ledger only).", "critical",
                 ApproveExpenseArgs,
                 lambda a: {"expense": self.store.approve_expense(a.description, a.amount)}, idempotent=True))

    # -- approval modes ------------------------------------------------------
    def approval_mode(self, tool_name: str) -> str:
        tool = self.tools[tool_name]
        if tool.risk == "critical":
            return "always_ask"  # never overridable
        stored = self.store.get_preference(f"approval_mode:{tool_name}", "")
        return stored if stored in APPROVAL_MODES else DEFAULT_MODES[tool.risk]

    def set_approval_mode(self, tool_name: str, mode: str) -> dict:
        if tool_name not in self.tools:
            raise ToolError(f"unknown tool {tool_name}")
        if mode not in APPROVAL_MODES:
            raise ToolError(f"unknown approval mode {mode}")
        if mode == "always_allow" and self.tools[tool_name].risk == "critical":
            raise ToolError("always_allow is never available for critical-tier tools")
        self.store.set_preference(f"approval_mode:{tool_name}", mode)
        return {"tool": tool_name, "mode": mode}

    def needs_approval(self, tool_name: str) -> bool:
        return self.approval_mode(tool_name) == "always_ask"

    def catalogue(self) -> list[dict]:
        return [{"name": t.name, "description": t.description, "risk": t.risk,
                 "approval_mode": self.approval_mode(t.name), "idempotent": t.idempotent,
                 "args": list(t.args_model.model_fields.keys())}
                for t in self.tools.values()]

    # -- execution -------------------------------------------------------------
    def execute(self, tool_name: str, raw_args: dict, idempotency_key: str | None = None) -> dict:
        """Validate args, enforce idempotency, timeout, and output cap.
        Returns {ok, result|error, latency_ms, idempotent_replay}."""
        started = time.perf_counter()
        if tool_name not in self.tools:
            return {"ok": False, "error": f"unknown tool '{tool_name}'", "latency_ms": 0}
        tool = self.tools[tool_name]
        if tool.idempotent and idempotency_key:
            cached = self.store.get_tool_execution(idempotency_key)
            if cached is not None:
                return {"ok": True, "result": cached, "idempotent_replay": True,
                        "latency_ms": round((time.perf_counter() - started) * 1000, 2)}
        try:
            args = tool.args_model(**raw_args)
        except Exception as exc:  # pydantic validation
            return {"ok": False, "error": f"invalid args for {tool_name}: {exc}", "latency_ms": 0}
        if self.fault_injector and self.fault_injector(tool_name):
            return {"ok": False, "error": f"injected fault in {tool_name}",
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2)}
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(tool.handler, args).result(timeout=self.timeout)
        except FutureTimeout:
            return {"ok": False, "error": f"tool {tool_name} timed out after {self.timeout}s",
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2)}
        except Exception as exc:
            return {"ok": False, "error": f"{tool_name} failed: {exc}",
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2)}
        encoded = json.dumps(result, default=str)
        if len(encoded) > self.output_cap:
            result = {"truncated": True, "preview": encoded[: self.output_cap]}
        if tool.idempotent and idempotency_key:
            self.store.record_tool_execution(idempotency_key, tool_name, result)
        return {"ok": True, "result": result, "idempotent_replay": False,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2)}
