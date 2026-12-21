"""Celery wiring for the compose stack (Redis broker). Imported only when
QUEUE_BACKEND=celery; celery/redis are optional dependencies
(requirements-optional.txt). The worker builds its own Runtime against the
shared DATABASE_URL so checkpoints/approvals are visible to the API."""
from __future__ import annotations

import os

try:
    from celery import Celery

    celery_app = Celery("orchestrator",
                        broker=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
                        backend=os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
    _runtime = None

    @celery_app.task(name="orchestrator.execute_run")
    def execute_run_task(run_id: str) -> str:
        global _runtime
        if _runtime is None:
            from .config import load_settings
            from .graph import Runtime

            _runtime = Runtime(load_settings())
        state = _runtime.execute_run(run_id)
        return state.get("status", "unknown")

except ImportError:  # celery not installed in zero-setup mode
    celery_app = None

    def execute_run_task(run_id: str):  # type: ignore
        raise RuntimeError("celery not installed; pip install -r requirements-optional.txt")
