"""Persistent memory, three kinds:
(a) working/checkpoint state per run — in store.runs (survives restart);
(b) episodic — past runs/outcomes/decisions in store.episodic_memory;
(c) semantic — facts/preferences in ChromaDB (hashing embeddings, no model
    download) with an in-memory fallback, mirrored in store.semantic_facts
    for listing/forgetting/provenance.
Memory writes are explicit and auditable (trace events), and retrieved
memory is labelled with provenance and never overrides current evidence."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from .corpus import tokens
from .store import Store

DIMS = 128


def embed(text: str) -> list[float]:
    vec = [0.0] * DIMS
    for tok in tokens(text):
        h = int(hashlib.sha256(tok.encode()).hexdigest()[:8], 16)
        vec[h % DIMS] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class SemanticMemory:
    def __init__(self, store: Store, data_dir: Path):
        self.store = store
        self.backend = "inmemory"
        self._collection = None
        self._local: dict[str, tuple[str, list[float]]] = {}
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(data_dir / "chroma"))
            self._collection = client.get_or_create_collection(
                "semantic-memory", metadata={"hnsw:space": "cosine"})
            self.backend = "chromadb"
            # Rehydrate the in-memory mirror list is unnecessary; DB mirror is source for listing.
        except Exception:
            self._collection = None
            self.backend = "inmemory"

    def remember(self, text: str, source_run_id: str | None, provenance: str) -> str:
        fact_id = self.store.add_semantic_fact(text, source_run_id, provenance)
        vec = embed(text)
        if self._collection is not None:
            self._collection.add(ids=[fact_id], documents=[text], embeddings=[vec],
                                 metadatas=[{"source_run_id": source_run_id or "", "provenance": provenance}])
        else:
            self._local[fact_id] = (text, vec)
        return fact_id

    def recall(self, query: str, top_k: int = 3, min_score: float = 0.15) -> list[dict]:
        qv = embed(query)
        facts = {f["id"]: f for f in self.store.list_semantic_facts()}
        if not facts:
            return []
        results: list[dict] = []
        if self._collection is not None:
            try:
                res = self._collection.query(query_embeddings=[qv], n_results=min(top_k, len(facts)))
                for fid, dist in zip(res["ids"][0], res["distances"][0]):
                    score = 1.0 - float(dist)
                    if fid in facts and score >= min_score:
                        results.append({**facts[fid], "score": round(score, 4)})
                return results
            except Exception:
                pass  # fall through to local scoring over the DB mirror
        for fid, fact in facts.items():
            score = _cosine(qv, embed(fact["text"]))
            if score >= min_score:
                results.append({**fact, "score": round(score, 4)})
        return sorted(results, key=lambda x: -x["score"])[:top_k]

    def forget(self, fact_id: str) -> bool:
        existed = self.store.delete_semantic_fact(fact_id)
        self._local.pop(fact_id, None)
        if self._collection is not None:
            try:
                self._collection.delete(ids=[fact_id])
            except Exception:
                pass
        return existed

    def list_facts(self) -> list[dict]:
        return self.store.list_semantic_facts()
