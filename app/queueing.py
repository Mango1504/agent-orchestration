"""Async execution. Default: in-process worker thread (zero infrastructure).
QUEUE_BACKEND=celery dispatches to Redis+Celery (compose stack).
QUEUE_BACKEND=sync runs inline (tests/eval). Active backend shows in /ready."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor


class Dispatcher:
    def __init__(self, runtime, backend: str):
        self.runtime = runtime
        self.backend = backend
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="orchestrator")
        self._futures: dict[str, object] = {}

    def dispatch(self, run_id: str) -> str:
        if self.backend == "sync":
            self.runtime.execute_run(run_id)
            return "sync"
        if self.backend == "celery":
            from .celery_app import execute_run_task

            execute_run_task.delay(run_id)
            return "celery"
        self._futures[run_id] = self._pool.submit(self._safe_execute, run_id)
        return "inprocess"

    def _safe_execute(self, run_id: str) -> None:
        try:
            self.runtime.execute_run(run_id)
        except Exception as exc:  # never let a worker thread die silently
            try:
                row = self.runtime.store.get_run(run_id)
                if row:
                    state = row["state"]
                    state.update(status="failed", phase="done", error=f"worker error: {exc}")
                    self.runtime.store.save_checkpoint(run_id, state)
                    self.runtime.store.add_trace(run_id, "run_failed", "worker", {"error": str(exc)})
            except Exception:
                pass

    def wait(self, run_id: str, timeout: float = 30) -> None:
        future = self._futures.get(run_id)
        if future is not None:
            future.result(timeout=timeout)
