"""Prometheus metrics, hand-rendered (no extra dependency). Counters and
latency histograms live in-process; run/approval gauges come from the store
so they survive restarts."""
from __future__ import annotations

import threading
from collections import Counter, defaultdict

BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


class MetricsRegistry:
    def __init__(self):
        self._lock = threading.Lock()
        self.counters: Counter = Counter()
        self.histograms: dict[str, list[float]] = defaultdict(list)

    def inc(self, name: str, labels: dict | None = None, value: float = 1.0) -> None:
        key = (name, tuple(sorted((labels or {}).items())))
        with self._lock:
            self.counters[key] += value

    def observe(self, name: str, seconds: float) -> None:
        with self._lock:
            self.histograms[name].append(seconds)

    def render(self, store) -> str:
        lines: list[str] = []
        by_status = store.runs_by_status()
        total_runs = sum(by_status.values()) or 0
        lines.append("# HELP orchestrator_runs Runs by status")
        lines.append("# TYPE orchestrator_runs gauge")
        for status, n in sorted(by_status.items()):
            lines.append(f'orchestrator_runs{{status="{status}"}} {n}')
        stats = store.approval_stats()
        lines.append("# HELP orchestrator_approvals_total Approval gates created")
        lines.append("# TYPE orchestrator_approvals_total gauge")
        lines.append(f"orchestrator_approvals_total {stats['total']}")
        lines.append(f"orchestrator_approvals_pending {stats['pending']}")
        lines.append(f"orchestrator_approval_wait_seconds_avg {stats['avg_wait_seconds']:.3f}")
        escalation_rate = (stats["total"] / total_runs) if total_runs else 0.0
        lines.append(f"orchestrator_escalation_rate {escalation_rate:.4f}")
        with self._lock:
            counters = list(self.counters.items())
            histograms = {k: list(v) for k, v in self.histograms.items()}
        for (name, labels), value in sorted(counters):
            label_str = ",".join(f'{k}="{v}"' for k, v in labels)
            lines.append(f"{name}{{{label_str}}} {value}" if label_str else f"{name} {value}")
        for name, values in sorted(histograms.items()):
            lines.append(f"# TYPE {name} histogram")
            for bucket in BUCKETS:
                count = sum(1 for v in values if v <= bucket)
                lines.append(f'{name}_bucket{{le="{bucket}"}} {count}')
            lines.append(f'{name}_bucket{{le="+Inf"}} {len(values)}')
            lines.append(f"{name}_sum {sum(values):.4f}")
            lines.append(f"{name}_count {len(values)}")
        return "\n".join(lines) + "\n"
