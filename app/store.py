"""Persistence: runs + checkpoints, trace, approvals, episodic memory,
semantic-fact mirror, local action stores (tickets/drafts/outbox/follow-ups),
idempotency ledger, approval-mode preferences.

SQLite by default (zero setup). If DATABASE_URL is a postgres:// URL the same
repository runs on PostgreSQL via psycopg (optional dependency, compose
profile) — all SQL goes through one paramstyle-translating helper.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


DDL = [
    """CREATE TABLE IF NOT EXISTS runs (
        id TEXT PRIMARY KEY, task TEXT NOT NULL, status TEXT NOT NULL,
        state_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS trace_events (
        id TEXT PRIMARY KEY, run_id TEXT NOT NULL, seq INTEGER NOT NULL,
        ts TEXT NOT NULL, kind TEXT NOT NULL, actor TEXT NOT NULL, detail_json TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS approvals (
        id TEXT PRIMARY KEY, run_id TEXT NOT NULL, status TEXT NOT NULL,
        brief_json TEXT NOT NULL, decision_json TEXT,
        created_at TEXT NOT NULL, decided_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS episodic_memory (
        id TEXT PRIMARY KEY, run_id TEXT, task TEXT NOT NULL, outcome TEXT NOT NULL,
        summary TEXT NOT NULL, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS semantic_facts (
        id TEXT PRIMARY KEY, text TEXT NOT NULL, source_run_id TEXT,
        provenance TEXT NOT NULL, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS tool_executions (
        idempotency_key TEXT PRIMARY KEY, tool TEXT NOT NULL,
        result_json TEXT NOT NULL, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS tickets (
        id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL,
        priority TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS drafts (
        id TEXT PRIMARY KEY, kind TEXT NOT NULL, subject TEXT NOT NULL,
        body TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS outbox (
        id TEXT PRIMARY KEY, recipient TEXT NOT NULL, subject TEXT NOT NULL,
        body TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS followups (
        id TEXT PRIMARY KEY, title TEXT NOT NULL, due_days INTEGER NOT NULL,
        status TEXT NOT NULL, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS expense_ledger (
        id TEXT PRIMARY KEY, description TEXT NOT NULL, amount REAL NOT NULL,
        status TEXT NOT NULL, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS preferences (
        key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)""",
]


class Store:
    """Repository interface used by the whole system. SQLite default;
    PostgreSQL when database_url is set (psycopg, lazy import)."""

    def __init__(self, db_path: Path | None = None, database_url: str = ""):
        self.backend = "sqlite"
        self._lock = threading.RLock()
        if database_url.startswith(("postgres://", "postgresql://")):
            import psycopg  # optional; only in the compose/postgres profile

            self.backend = "postgres"
            self._conn = psycopg.connect(database_url, autocommit=True)
        else:
            assert db_path is not None
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            with self._lock:
                self._conn.execute("PRAGMA journal_mode=WAL")
        with self._lock:
            for stmt in DDL:
                self._execute(stmt)
            self._commit()

    # -- low level ---------------------------------------------------------
    def _execute(self, sql: str, params: tuple = ()):
        if self.backend == "postgres":
            sql = sql.replace("?", "%s")
        cur = self._conn.cursor()
        cur.execute(sql, params)
        return cur

    def _commit(self) -> None:
        if self.backend == "sqlite":
            self._conn.commit()

    def _rows(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            cur = self._execute(sql, params)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def _one(self, sql: str, params: tuple = ()) -> Optional[dict]:
        rows = self._rows(sql, params)
        return rows[0] if rows else None

    def _write(self, sql: str, params: tuple = ()) -> None:
        with self._lock:
            self._execute(sql, params)
            self._commit()

    # -- runs / checkpoints --------------------------------------------------
    def create_run(self, task: str, state: dict) -> str:
        run_id = new_id("run")
        state = {**state, "run_id": run_id}
        self._write(
            "INSERT INTO runs (id, task, status, state_json, created_at, updated_at) VALUES (?,?,?,?,?,?)",
            (run_id, task, state.get("status", "queued"), json.dumps(state), now_iso(), now_iso()),
        )
        return run_id

    def save_checkpoint(self, run_id: str, state: dict) -> None:
        self._write(
            "UPDATE runs SET status=?, state_json=?, updated_at=? WHERE id=?",
            (state.get("status", "running"), json.dumps(state), now_iso(), run_id),
        )

    def get_run(self, run_id: str) -> Optional[dict]:
        row = self._one("SELECT * FROM runs WHERE id=?", (run_id,))
        if not row:
            return None
        row["state"] = json.loads(row.pop("state_json"))
        return row

    def list_runs(self, limit: int = 50) -> list[dict]:
        rows = self._rows("SELECT id, task, status, created_at, updated_at FROM runs ORDER BY created_at DESC LIMIT ?", (limit,))
        return rows

    def runs_by_status(self) -> dict[str, int]:
        return {r["status"]: r["n"] for r in self._rows("SELECT status, COUNT(*) AS n FROM runs GROUP BY status")}

    # -- trace ---------------------------------------------------------------
    def add_trace(self, run_id: str, kind: str, actor: str, detail: dict) -> dict:
        with self._lock:
            row = self._one("SELECT COALESCE(MAX(seq),0) AS m FROM trace_events WHERE run_id=?", (run_id,))
            seq = int(row["m"]) + 1
            event = {"id": new_id("evt"), "run_id": run_id, "seq": seq, "ts": now_iso(),
                     "kind": kind, "actor": actor, "detail": detail}
            self._execute(
                "INSERT INTO trace_events (id, run_id, seq, ts, kind, actor, detail_json) VALUES (?,?,?,?,?,?,?)",
                (event["id"], run_id, seq, event["ts"], kind, actor, json.dumps(detail)),
            )
            self._commit()
            return event

    def get_trace(self, run_id: str) -> list[dict]:
        rows = self._rows("SELECT * FROM trace_events WHERE run_id=? ORDER BY seq", (run_id,))
        for r in rows:
            r["detail"] = json.loads(r.pop("detail_json"))
        return rows

    # -- approvals -------------------------------------------------------------
    def create_approval(self, run_id: str, brief: dict) -> str:
        approval_id = new_id("apr")
        self._write(
            "INSERT INTO approvals (id, run_id, status, brief_json, created_at) VALUES (?,?,?,?,?)",
            (approval_id, run_id, "pending", json.dumps(brief), now_iso()),
        )
        return approval_id

    def get_approval(self, approval_id: str) -> Optional[dict]:
        row = self._one("SELECT * FROM approvals WHERE id=?", (approval_id,))
        if row:
            row["brief"] = json.loads(row.pop("brief_json"))
            row["decision"] = json.loads(row["decision_json"]) if row.get("decision_json") else None
            row.pop("decision_json", None)
        return row

    def pending_approvals(self) -> list[dict]:
        rows = self._rows("SELECT * FROM approvals WHERE status='pending' ORDER BY created_at")
        out = []
        for r in rows:
            r["brief"] = json.loads(r.pop("brief_json"))
            r.pop("decision_json", None)
            out.append(r)
        return out

    def decide_approval(self, approval_id: str, status: str, decision: dict) -> None:
        self._write(
            "UPDATE approvals SET status=?, decision_json=?, decided_at=? WHERE id=?",
            (status, json.dumps(decision), now_iso(), approval_id),
        )

    def approval_stats(self) -> dict:
        rows = self._rows("SELECT status, created_at, decided_at FROM approvals")
        waits = []
        for r in rows:
            if r.get("decided_at"):
                delta = datetime.fromisoformat(r["decided_at"]) - datetime.fromisoformat(r["created_at"])
                waits.append(delta.total_seconds())
        return {
            "total": len(rows),
            "pending": sum(1 for r in rows if r["status"] == "pending"),
            "avg_wait_seconds": (sum(waits) / len(waits)) if waits else 0.0,
        }

    # -- episodic + semantic mirror -------------------------------------------
    def add_episodic(self, run_id: str | None, task: str, outcome: str, summary: str) -> str:
        eid = new_id("epi")
        self._write(
            "INSERT INTO episodic_memory (id, run_id, task, outcome, summary, created_at) VALUES (?,?,?,?,?,?)",
            (eid, run_id, task, outcome, summary, now_iso()),
        )
        return eid

    def list_episodic(self, limit: int = 50) -> list[dict]:
        return self._rows("SELECT * FROM episodic_memory ORDER BY created_at DESC LIMIT ?", (limit,))

    def add_semantic_fact(self, text: str, source_run_id: str | None, provenance: str) -> str:
        fid = new_id("fact")
        self._write(
            "INSERT INTO semantic_facts (id, text, source_run_id, provenance, created_at) VALUES (?,?,?,?,?)",
            (fid, text, source_run_id, provenance, now_iso()),
        )
        return fid

    def list_semantic_facts(self) -> list[dict]:
        return self._rows("SELECT * FROM semantic_facts ORDER BY created_at DESC")

    def delete_semantic_fact(self, fact_id: str) -> bool:
        existed = self._one("SELECT id FROM semantic_facts WHERE id=?", (fact_id,)) is not None
        self._write("DELETE FROM semantic_facts WHERE id=?", (fact_id,))
        return existed

    # -- idempotency ------------------------------------------------------------
    def get_tool_execution(self, key: str) -> Optional[dict]:
        row = self._one("SELECT result_json FROM tool_executions WHERE idempotency_key=?", (key,))
        return json.loads(row["result_json"]) if row else None

    def record_tool_execution(self, key: str, tool: str, result: dict) -> None:
        self._write(
            "INSERT OR IGNORE INTO tool_executions (idempotency_key, tool, result_json, created_at) VALUES (?,?,?,?)"
            if self.backend == "sqlite" else
            "INSERT INTO tool_executions (idempotency_key, tool, result_json, created_at) VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
            (key, tool, json.dumps(result), now_iso()),
        )

    # -- local action stores (synthetic side effects only) ----------------------
    def _insert(self, table: str, values: dict) -> dict:
        cols = ", ".join(values.keys())
        marks = ", ".join("?" for _ in values)
        self._write(f"INSERT INTO {table} ({cols}) VALUES ({marks})", tuple(values.values()))
        return values

    def create_ticket(self, title: str, body: str, priority: str) -> dict:
        return self._insert("tickets", {"id": new_id("tkt"), "title": title, "body": body,
                                        "priority": priority, "status": "open", "created_at": now_iso()})

    def list_tickets(self) -> list[dict]:
        return self._rows("SELECT * FROM tickets ORDER BY created_at DESC")

    def save_draft(self, kind: str, subject: str, body: str) -> dict:
        return self._insert("drafts", {"id": new_id("drf"), "kind": kind, "subject": subject,
                                       "body": body, "status": "draft", "created_at": now_iso()})

    def list_drafts(self) -> list[dict]:
        return self._rows("SELECT * FROM drafts ORDER BY created_at DESC")

    def send_to_outbox(self, recipient: str, subject: str, body: str) -> dict:
        # Local outbox only — this system never sends real email.
        return self._insert("outbox", {"id": new_id("msg"), "recipient": recipient, "subject": subject,
                                       "body": body, "status": "sent_local_outbox", "created_at": now_iso()})

    def list_outbox(self) -> list[dict]:
        return self._rows("SELECT * FROM outbox ORDER BY created_at DESC")

    def schedule_followup(self, title: str, due_days: int) -> dict:
        return self._insert("followups", {"id": new_id("fol"), "title": title, "due_days": due_days,
                                          "status": "scheduled", "created_at": now_iso()})

    def approve_expense(self, description: str, amount: float) -> dict:
        return self._insert("expense_ledger", {"id": new_id("exp"), "description": description,
                                               "amount": amount, "status": "approved_local_ledger",
                                               "created_at": now_iso()})

    def list_expenses(self) -> list[dict]:
        return self._rows("SELECT * FROM expense_ledger ORDER BY created_at DESC")

    # -- preferences (approval modes etc.) --------------------------------------
    def get_preference(self, key: str, default: str = "") -> str:
        row = self._one("SELECT value FROM preferences WHERE key=?", (key,))
        return row["value"] if row else default

    def set_preference(self, key: str, value: str) -> None:
        if self.backend == "sqlite":
            self._write("INSERT INTO preferences (key, value, updated_at) VALUES (?,?,?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                        (key, value, now_iso()))
        else:
            self._write("INSERT INTO preferences (key, value, updated_at) VALUES (?,?,?) "
                        "ON CONFLICT (key) DO UPDATE SET value=EXCLUDED.value, updated_at=EXCLUDED.updated_at",
                        (key, value, now_iso()))
