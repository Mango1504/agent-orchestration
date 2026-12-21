"""Synthetic company data the agents work on: a small markdown corpus
(searchable with citations) and monthly metrics. All data is invented
("Northwind Labs") — no real company, customer, or personal data."""
from __future__ import annotations

import csv
import math
import re
from collections import Counter
from pathlib import Path

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("the a an and or of to in for on is are was were what why how did do does with from by at as it this that".split())


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 2]


class Corpus:
    """Heading-section chunks + BM25-style scoring. Deliberately small and
    dependency-free; the Researcher can optionally call the hybrid-rag
    service instead (RAG_BASE_URL) — see agents.py."""

    def __init__(self, corpus_dir: Path):
        self.chunks: list[dict] = []
        for path in sorted(Path(corpus_dir).glob("*.md")):
            text = path.read_text()
            title = path.stem.replace("-", " ").title()
            section = "Overview"
            buf: list[str] = []
            for line in text.splitlines():
                if line.startswith("# "):
                    title = line[2:].strip()
                elif line.startswith("## "):
                    if buf:
                        self._add(path.name, title, section, buf)
                    section, buf = line[3:].strip(), []
                elif line.strip():
                    buf.append(line.strip())
            if buf:
                self._add(path.name, title, section, buf)
        self._df = Counter()
        for c in self.chunks:
            for t in set(tokens(c["text"] + " " + c["section"] + " " + c["title"])):
                self._df[t] += 1

    def _add(self, doc: str, title: str, section: str, lines: list[str]) -> None:
        self.chunks.append({"doc": doc, "title": title, "section": section, "text": " ".join(lines)})

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        q = tokens(query)
        if not q or not self.chunks:
            return []
        n = len(self.chunks)
        scored = []
        for c in self.chunks:
            tf = Counter(tokens(c["text"] + " " + c["section"] + " " + c["title"]))
            score = 0.0
            for t in q:
                if tf[t]:
                    idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                    score += idf * (tf[t] / (tf[t] + 1.5))
            if score > 0:
                scored.append({**c, "score": round(score, 4),
                               "citation": f"[{c['title']} § {c['section']}]"})
        return sorted(scored, key=lambda x: -x["score"])[:top_k]


class Metrics:
    METRICS = ("churn_rate", "revenue", "travel_spend", "support_tickets", "signups")
    QUARTERS = {"Q1": (0, 3), "Q2": (3, 6), "Q3": (6, 9), "Q4": (9, 12)}

    def __init__(self, csv_path: Path):
        with open(csv_path, newline="") as f:
            self.rows = list(csv.DictReader(f))
        for r in self.rows:
            for m in self.METRICS:
                r[m] = float(r[m])

    def query(self, metric: str, period: str = "all") -> dict:
        if metric not in self.METRICS:
            raise ValueError(f"unknown metric '{metric}'; known: {', '.join(self.METRICS)}")
        rows = self.rows
        label = "2025 (all months)"
        p = period.strip().upper()
        if p in self.QUARTERS:
            a, b = self.QUARTERS[p]
            rows, label = self.rows[a:b], f"{p} 2025"
        elif re.fullmatch(r"2025-\d{2}", period.strip()):
            rows = [r for r in self.rows if r["month"] == period.strip()]
            label = period.strip()
            if not rows:
                raise ValueError(f"no data for period {period}")
        values = [r[metric] for r in rows]
        peak = max(rows, key=lambda r: r[metric])
        first, last = values[0], values[-1]
        return {
            "metric": metric, "period": label,
            "months": [r["month"] for r in rows], "values": values,
            "total": round(sum(values), 2), "average": round(sum(values) / len(values), 2),
            "peak_month": peak["month"], "peak_value": peak[metric],
            "first": first, "last": last,
            "change_pct": round(100 * (last - first) / first, 1) if first else None,
        }
