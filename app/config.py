"""Runtime configuration. Everything is env-driven with zero-setup defaults:
deterministic planner, SQLite, in-process queue, local ChromaDB memory.
No API key is required for the full demo/eval path."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("DATA_DIR", ROOT / "data" / "runtime")))
    corpus_dir: Path = field(default_factory=lambda: Path(os.environ.get("CORPUS_DIR", ROOT / "data" / "corpus")))
    metrics_csv: Path = field(default_factory=lambda: Path(os.environ.get("METRICS_CSV", ROOT / "data" / "metrics.csv")))
    database_url: str = field(default_factory=lambda: os.environ.get("DATABASE_URL", ""))  # postgres://… optional
    planner_mode: str = field(default_factory=lambda: os.environ.get("PLANNER_MODE", "deterministic"))  # deterministic|llm
    llm_base_url: str = field(default_factory=lambda: os.environ.get("LLM_BASE_URL", ""))  # e.g. his llm-gateway /v1
    llm_api_key: str = field(default_factory=lambda: os.environ.get("LLM_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", ""))
    rag_base_url: str = field(default_factory=lambda: os.environ.get("RAG_BASE_URL", ""))  # optional hybrid-rag-pipeline
    queue_backend: str = field(default_factory=lambda: os.environ.get("QUEUE_BACKEND", "inprocess"))  # inprocess|celery|sync
    redis_url: str = field(default_factory=lambda: os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    # Per-run budgets (guardrails). Exceeding any of these escalates to a human.
    max_steps: int = field(default_factory=lambda: _int("MAX_STEPS", 12))
    max_tool_calls: int = field(default_factory=lambda: _int("MAX_TOOL_CALLS", 20))
    max_wall_seconds: int = field(default_factory=lambda: _int("MAX_WALL_SECONDS", 120))
    max_llm_tokens: int = field(default_factory=lambda: _int("MAX_LLM_TOKENS", 20000))
    tool_timeout_seconds: float = field(default_factory=lambda: float(os.environ.get("TOOL_TIMEOUT_SECONDS", "10")))
    tool_output_cap_chars: int = field(default_factory=lambda: _int("TOOL_OUTPUT_CAP_CHARS", 4000))
    escalation_timeout_hours: int = field(default_factory=lambda: _int("ESCALATION_TIMEOUT_HOURS", 72))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "orchestrator.db"

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_base_url and self.llm_model)


def load_settings(**overrides) -> Settings:
    s = Settings()
    for k, v in overrides.items():
        setattr(s, k, v)
    s.data_dir.mkdir(parents=True, exist_ok=True)
    return s
