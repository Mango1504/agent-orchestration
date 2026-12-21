"""Specialist agents. Each executes one plan step via the guarded tool
registry and returns a finding. Synthesis is templated in deterministic
mode (reproducible); findings always cite their evidence."""
from __future__ import annotations

from typing import Callable


class StepFailure(Exception):
    pass


class AgentContext:
    def __init__(self, task: str, findings: dict, memory_facts: list[dict],
                 execute_tool: Callable[[str, dict, str | None], dict],
                 rag_base_url: str = ""):
        self.task = task
        self.findings = findings
        self.memory_facts = memory_facts
        self.execute_tool = execute_tool
        self.rag_base_url = rag_base_url

    def tool(self, name: str, args: dict, idempotency_key: str | None = None) -> dict:
        outcome = self.execute_tool(name, args, idempotency_key)
        if not outcome["ok"]:
            raise StepFailure(outcome["error"])
        return outcome["result"]


def _fmt(metric: str, value: float) -> str:
    if metric == "churn_rate":
        return f"{value:.1f}%"
    if metric in ("revenue", "travel_spend"):
        return f"${value:,.0f}"
    return f"{value:,.0f}"


class Researcher:
    name = "researcher"

    def run(self, step: dict, ctx: AgentContext) -> dict:
        query = step["params"].get("query", ctx.task)
        if ctx.rag_base_url:
            try:
                import httpx

                resp = httpx.post(f"{ctx.rag_base_url.rstrip('/')}/query",
                                  json={"question": query}, timeout=15)
                resp.raise_for_status()
                data = resp.json()
                return {"summary": data.get("answer", "")[:800], "source": "hybrid-rag-pipeline",
                        "citations": [c.get("citation", "") for c in data.get("citations", [])],
                        "data": {"results": data.get("citations", [])}}
            except Exception:
                pass  # fall back to the built-in corpus; trace notes the source
        result = ctx.tool("search_docs", {"query": query, "top_k": 3})
        hits = result["results"]
        if not hits:
            raise StepFailure(f"no documents matched '{query}'")
        summary = " ".join(f"{h['text']} {h['citation']}" for h in hits[:2])
        return {"summary": summary, "source": "built-in corpus",
                "citations": [h["citation"] for h in hits], "data": {"results": hits}}


class Analyst:
    name = "analyst"

    def run(self, step: dict, ctx: AgentContext) -> dict:
        metric = step["params"]["metric"]
        period = step["params"].get("period", "all")
        data = ctx.tool("query_metrics", {"metric": metric, "period": period})
        label = metric.replace("_", " ")
        if period == "all":
            summary = (f"{label} peaked at {_fmt(metric, data['peak_value'])} in {data['peak_month']}, "
                       f"moving from {_fmt(metric, data['first'])} ({data['months'][0]}) to "
                       f"{_fmt(metric, data['last'])} ({data['months'][-1]}), "
                       f"average {_fmt(metric, data['average'])}.")
        else:
            summary = (f"{label} in {data['period']} totalled {_fmt(metric, data['total'])} "
                       f"(average {_fmt(metric, data['average'])}/month, peak {_fmt(metric, data['peak_value'])} "
                       f"in {data['peak_month']}).")
        return {"summary": summary, "citations": ["[metrics.csv]"], "data": data}


class Writer:
    name = "writer"

    def run(self, step: dict, ctx: AgentContext, run_id: str) -> dict:
        kind = step["params"].get("kind", "summary")
        evidence = [f for f in ctx.findings.values() if f.get("summary")]
        memory_note = ""
        bullet_format = False
        if step["params"].get("use_memory_format"):
            for fact in ctx.memory_facts:
                if "bullet" in fact["text"].lower():
                    bullet_format = True
                    memory_note = f"Format from memory: {fact['text']} (source {fact.get('source_run_id') or 'manual'})"
                    break
        subject = ("Leadership summary: " if kind == "summary" else "Team update: ") + ctx.task[:70]
        lines = [subject, ""]
        if bullet_format:
            for f in evidence[:3]:
                lines.append(f"- {f['summary']}")
            while len(lines) < 5:
                lines.append("- No further findings.")
        else:
            for f in evidence:
                lines.append(f["summary"])
                lines.append("")
            lines.append("Decision needed: review the findings above and confirm next steps.")
        if memory_note:
            lines += ["", memory_note]
        body = "\n".join(lines).strip()
        result = ctx.tool("save_draft", {"kind": kind, "subject": subject, "body": body},
                          idempotency_key=f"{run_id}:{step['id']}:save_draft")
        return {"summary": f"Draft saved ({kind}): {subject}", "draft": result["draft"],
                "body": body, "subject": subject, "citations": [],
                "data": {"draft_id": result["draft"]["id"], "memory_format_used": bullet_format}}


class Operator:
    name = "operator"

    def run(self, step: dict, ctx: AgentContext, run_id: str) -> dict:
        params = step["params"]
        if params.get("action") == "remember":
            return {"summary": f"Preference stored in semantic memory: {params['fact']}",
                    "memory_write": params["fact"], "citations": [], "data": {}}
        tool = step["tool"]
        evidence = "\n".join(f"- {f['summary']}" for f in ctx.findings.values() if f.get("summary"))
        key = f"{run_id}:{step['id']}:{tool}"
        if tool == "create_ticket":
            title = f"Ops follow-up: {ctx.task[:80]}"
            result = ctx.tool(tool, {"title": title, "body": f"Task: {ctx.task}\n\nFindings:\n{evidence}",
                                     "priority": params.get("priority", "normal")}, key)
            t = result["ticket"]
            return {"summary": f"Ticket {t['id']} created ({t['priority']} priority): {title}",
                    "citations": [], "data": {"ticket_id": t["id"]}}
        if tool == "send_email":
            draft = next((f for f in ctx.findings.values() if f.get("body")), None)
            subject = draft["subject"] if draft else f"Update: {ctx.task[:60]}"
            body = draft["body"] if draft else evidence
            result = ctx.tool(tool, {"recipient": params["recipient"], "subject": subject, "body": body}, key)
            m = result["message"]
            return {"summary": f"Email sent to {m['recipient']} (local outbox {m['id']}): {subject}",
                    "citations": [], "data": {"message_id": m["id"]}}
        if tool == "approve_expense":
            result = ctx.tool(tool, {"description": params["description"], "amount": params["amount"]}, key)
            e = result["expense"]
            return {"summary": f"Expense approved in local ledger ({e['id']}): ${e['amount']:,.0f}",
                    "citations": [], "data": {"expense_id": e["id"]}}
        if tool == "schedule_followup":
            result = ctx.tool(tool, {"title": f"Follow up: {ctx.task[:80]}",
                                     "due_days": params.get("due_days", 7)}, key)
            return {"summary": f"Follow-up scheduled in {result['followup']['due_days']} days "
                               f"({result['followup']['id']}).",
                    "citations": [], "data": {"followup_id": result["followup"]["id"]}}
        raise StepFailure(f"operator cannot execute tool '{tool}'")


AGENTS = {"researcher": Researcher(), "analyst": Analyst(), "writer": Writer(), "operator": Operator()}


def run_agent(step: dict, ctx: AgentContext, run_id: str) -> dict:
    agent = AGENTS[step["agent"]]
    if step["agent"] in ("writer", "operator"):
        return agent.run(step, ctx, run_id)
    return agent.run(step, ctx)
