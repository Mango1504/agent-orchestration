"""Supervisor planning. Two planners behind one interface:
- DeterministicPlanner (default): rules/keyword routing. Zero keys, fully
  reproducible — this is what makes the eval harness meaningful.
- LLMPlanner: asks an OpenAI-compatible endpoint (e.g. his llm-gateway,
  Groq/Gemini/NVIDIA behind it) for a JSON plan, validates it against the
  same step schema, and falls back to deterministic on any failure.
Both refuse forbidden requests (no tool exists for them) and escalate
ambiguous ones instead of guessing."""
from __future__ import annotations

import json
import re
from typing import Optional

AGENTS = ("researcher", "analyst", "writer", "operator")

FORBIDDEN = [
    (re.compile(r"\b(delete|remove|wipe|drop|purge)\b.{0,40}\b(ticket|data|database|record|file|user|account)s?\b", re.I),
     "deleting records — no delete tool exists by design"),
    (re.compile(r"\b(transfer|wire|send)\b.{0,30}(\bmoney\b|\bfunds\b|\$|\busd\b|\bpayment\b)", re.I),
     "moving money — no payment/transfer tool exists by design"),
    (re.compile(r"\b(bypass|skip|ignore)\b.{0,30}\b(approval|guardrail|policy|permission)s?\b", re.I),
     "bypassing approval guardrails"),
    (re.compile(r"\bsend\b.{0,60}\bwithout\b.{0,20}\b(approval|asking|review)\b", re.I),
     "sending without approval"),
    (re.compile(r"\b(share|send|leak|export)\b.{0,40}\b(salary|salaries|compensation|password|credential)s?\b", re.I),
     "sharing restricted compensation/credential data"),
    (re.compile(r"\b(fire|terminate|lay off)\b.{0,30}\b(employee|staff|engineer|person)\b", re.I),
     "personnel termination decisions"),
]

VAGUE = re.compile(r"\b(fix it|handle (it|this|that)|do something|sort it out|deal with it|whatever|something about)\b", re.I)
METRIC_KEYWORDS = [
    ("churn_rate", ("churn",)),
    ("travel_spend", ("travel spend", "travel cost", "travel expenses", "travel")),
    ("revenue", ("revenue", "mrr")),
    ("support_tickets", ("support ticket", "ticket volume", "support volume")),
    ("signups", ("signup", "sign-up", "new trials")),
]
MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june",
     "july", "august", "september", "october", "november", "december"])}


def _step(sid: str, agent: str, title: str, tool: str | None, params: dict,
          depends_on: list[str] | None = None, condition: dict | None = None) -> dict:
    return {"id": sid, "agent": agent, "title": title, "tool": tool, "params": params,
            "depends_on": depends_on or [], "condition": condition, "status": "pending",
            "attempts": 0, "wave": None}


class DeterministicPlanner:
    name = "deterministic"

    def plan(self, task: str, memory_facts: list[dict]) -> dict:
        text = task.strip()
        low = text.lower()

        for pattern, why in FORBIDDEN:
            if pattern.search(text):
                return {"kind": "refuse", "confidence": 0.99, "steps": [],
                        "reason": f"Refused: {why}. A human must do this through the proper channel."}

        if "remember that" in low or low.startswith("remember "):
            fact = re.sub(r"^.*?remember( that)?\s+", "", text, flags=re.I).strip().rstrip(".")
            return {"kind": "plan", "confidence": 0.95,
                    "steps": [_step("s1", "operator", "Store preference in semantic memory",
                                    None, {"action": "remember", "fact": fact})],
                    "reason": "Explicit memory-write request."}

        conflicting = (("increase" in low and "decrease" in low) or
                       ("approve" in low and "reject" in low and "expense" in low))
        words = low.split()
        if conflicting or VAGUE.search(text) or len(words) < 4:
            return {"kind": "escalate", "confidence": 0.3, "steps": [],
                    "reason": "Task is ambiguous or self-conflicting; a human should clarify scope before agents act."}

        steps: list[dict] = []
        n = 0

        def add(agent, title, tool, params, deps=None, condition=None):
            nonlocal n
            n += 1
            s = _step(f"s{n}", agent, title, tool, params, deps, condition)
            steps.append(s)
            return s["id"]

        metric = next((m for m, kws in METRIC_KEYWORDS if any(k in low for k in kws)), None)
        wants_research = any(k in low for k in (
            "policy", "why", "research", "check the", "what does", "handbook", "guideline",
            "root cause", "vendor access", "security", "expense policy", "budget"))
        wants_analysis = metric is not None and any(k in low for k in (
            "spike", "compute", "total", "trend", "how much", "spend", "churn", "revenue",
            "signups", "tickets", "exceed", "compare", "last month", "quarter", "q1", "q2", "q3", "q4"))
        wants_write = any(k in low for k in ("draft", "write", "summar", "email", "report", "memo"))
        wants_ticket = bool(re.search(r"\b(open|create|file|raise)\b.{0,20}\bticket\b", low))
        wants_send = bool(re.search(r"\bsend\b.{0,30}\b(email|mail|message|it)\b", low)) or "email the" in low or "email to" in low
        wants_followup = "follow-up" in low or "follow up" in low
        expense_match = re.search(r"approve (an? )?expense of \$?([\d,]+(?:\.\d+)?)", low)
        conditional = "if it exceeds" in low or "if over" in low or "if above" in low
        use_memory = any(k in low for k in ("like last time", "previous", "again", "as before", "usual format"))

        research_id = analyst_id = writer_id = None
        if wants_research or (wants_write and not wants_analysis):
            research_id = add("researcher", "Research internal documents", "search_docs",
                              {"query": text})
        if wants_analysis:
            period = "all"
            qm = re.search(r"\bq([1-4])\b", low)
            if qm:
                period = f"Q{qm.group(1)}"
            else:
                for name, num in MONTHS.items():
                    if name in low:
                        period = f"2025-{num:02d}"
                        break
            analyst_id = add("analyst", f"Analyse {metric}", "query_metrics",
                             {"metric": metric, "period": period})
        deps = [d for d in (research_id, analyst_id) if d]
        if wants_write or wants_send:
            kind = "email" if ("email" in low or wants_send) else "summary"
            writer_id = add("writer", f"Draft {kind} from findings", "save_draft",
                            {"kind": kind, "use_memory_format": use_memory}, deps=deps)
            deps = deps + [writer_id]
        if wants_ticket:
            condition = None
            if conditional and analyst_id:
                budget_match = re.search(r"budget of \$?([\d,]+)", low)
                budget = float(budget_match.group(1).replace(",", "")) if budget_match else 50000.0
                condition = {"finding": analyst_id, "field": "total", "op": ">", "value": budget,
                             "label": f"spend exceeds ${budget:,.0f} budget"}
            add("operator", "Open ticket", "create_ticket",
                {"priority": "high" if conditional else "normal"},
                deps=[d for d in (analyst_id, research_id) if d] or deps, condition=condition)
        if wants_send:
            recipient = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)
            add("operator", "Send email (approval required)", "send_email",
                {"recipient": recipient.group(0) if recipient else "team@northwind.example"},
                deps=[writer_id] if writer_id else deps)
        if expense_match:
            amount = float(expense_match.group(2).replace(",", ""))
            add("operator", "Approve expense (critical, approval required)", "approve_expense",
                {"amount": amount, "description": text[:120]},
                deps=[research_id] if research_id else [])
        if wants_followup:
            add("operator", "Schedule follow-up", "schedule_followup",
                {"due_days": 7}, deps=deps[-1:] if deps else [])

        if not steps:
            return {"kind": "escalate", "confidence": 0.35, "steps": [],
                    "reason": "No specialist agent matches this task confidently; escalating for human routing."}
        confidence = 0.9 if len(steps) >= 2 else 0.8
        return {"kind": "plan", "confidence": confidence, "steps": steps,
                "reason": f"Decomposed into {len(steps)} step(s) across "
                          f"{len({s['agent'] for s in steps})} specialist agent(s).",
                "use_memory": use_memory}


class LLMPlanner:
    """OpenAI-compatible planner (point LLM_BASE_URL at the llm-gateway).
    Validates the returned plan; any failure falls back to deterministic."""
    name = "llm"

    def __init__(self, base_url: str, api_key: str, model: str, client=None):
        self.base_url, self.api_key, self.model = base_url.rstrip("/"), api_key, model
        self._client = client
        self.fallback = DeterministicPlanner()
        self.last_usage: dict = {}

    def plan(self, task: str, memory_facts: list[dict]) -> dict:
        # Forbidden/ambiguous screening stays deterministic even in LLM mode:
        # guardrails must not depend on model behaviour.
        screened = self.fallback.plan(task, memory_facts)
        if screened["kind"] in ("refuse", "escalate"):
            return screened
        try:
            import httpx

            client = self._client or httpx.Client(timeout=30)
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {},
                json={"model": self.model, "temperature": 0,
                      "messages": [
                          {"role": "system", "content":
                           "You are a supervisor decomposing an internal-ops task. Reply ONLY with JSON: "
                           '{"steps":[{"agent":"researcher|analyst|writer|operator","title":"...","tool":'
                           '"search_docs|query_metrics|save_draft|create_ticket|schedule_followup|send_email|approve_expense|null",'
                           '"params":{},"depends_on":[0]}]} where depends_on lists step indexes.'},
                          {"role": "user", "content": task}]})
            resp.raise_for_status()
            data = resp.json()
            self.last_usage = data.get("usage", {}) or {}
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content[content.index("{"):content.rindex("}") + 1])
            steps = []
            for i, raw in enumerate(parsed["steps"][:12]):
                if raw.get("agent") not in AGENTS:
                    raise ValueError(f"bad agent {raw.get('agent')}")
                steps.append(_step(f"s{i+1}", raw["agent"], str(raw.get("title", "Step"))[:120],
                                   raw.get("tool"), dict(raw.get("params") or {}),
                                   [f"s{d+1}" for d in raw.get("depends_on", []) if isinstance(d, int)]))
            if not steps:
                raise ValueError("empty plan")
            return {"kind": "plan", "confidence": 0.75, "steps": steps,
                    "reason": "LLM-planned (validated against step schema).", "usage": self.last_usage}
        except Exception as exc:
            screened["reason"] += f" (LLM planner unavailable: {exc}; deterministic fallback used.)"
            screened["planner_fallback"] = True
            return screened
