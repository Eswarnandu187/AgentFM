"""SQLite implementation of the Memory Protocol (contracts/memory.py).

Retrieval is hybrid: FTS5 bm25 keyword relevance + vector similarity
(knowledge/vectors.py) + entity overlap, then weighted with confidence and recency.
"""
from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import datetime

from ..contracts.common import Provenance, TrustLevel, utcnow
from ..contracts.memory import (MemoryKind, MemoryQuery, MemoryRecord, MemoryScope, ScoredMemory,
                                visible)
from ..infra.db import Database

_COLS = ("id project_id kind scope content summary trust source_type source_ref confidence tags "
         "entity_ids version supersedes superseded_by deleted_reason content_hash created_at").split()


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def fts_query(text: str) -> str | None:
    words = [w for w in re.findall(r"[A-Za-z0-9_]{2,}", text.lower())][:24]
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words)) or None


class SQLiteMemoryStore:
    def __init__(self, db: Database, vectors=None, min_similarity: float = 0.25):
        self.db, self.vectors, self.min_similarity = db, vectors, min_similarity

    def _index(self, r: MemoryRecord) -> None:
        if self.vectors is not None:  # outside the DB transaction: embedding may call the network
            self.vectors.add(r.id, r.project_id, f"{r.summary}\n{r.content}"[:6000])

    # -- writes ---------------------------------------------------------------
    def put(self, record: MemoryRecord) -> str:
        existing = self.db.one(
            "SELECT id FROM memories WHERE content_hash=? AND superseded_by IS NULL "
            "AND deleted_reason IS NULL", (record.content_hash,))
        if existing:
            return existing["id"]
        with self.db.tx():
            self._insert(record)
        self._index(record)
        return record.id

    def _insert(self, r: MemoryRecord) -> None:
        vals = (r.id, r.project_id, r.kind.value, r.scope.value, r.content, r.summary,
                r.provenance.trust.value, r.provenance.source_type, r.provenance.source_ref,
                r.confidence, json.dumps(list(r.tags)), json.dumps(list(r.entity_ids)), r.version,
                r.supersedes, r.superseded_by, r.deleted_reason, r.content_hash,
                r.created_at.isoformat())
        self.db.execute(f"INSERT INTO memories({','.join(_COLS)}) VALUES ({','.join('?' * len(_COLS))})", vals)
        self.db.execute("INSERT INTO memories_fts(memory_id, content, tags) VALUES (?,?,?)",
                        (r.id, f"{r.summary}\n{r.content}", " ".join(r.tags)))

    def supersede(self, old_id: str, new: MemoryRecord) -> str:
        if new.supersedes != old_id:
            raise ValueError("new.supersedes must equal old_id (use record.next_version())")
        with self.db.tx():
            self._insert(new)
            self.db.execute("UPDATE memories SET superseded_by=? WHERE id=?", (new.id, old_id))
            self.db.execute("DELETE FROM memories_fts WHERE memory_id=?", (old_id,))
        if self.vectors is not None:
            self.vectors.remove(old_id)
        self._index(new)
        return new.id

    def adjust_confidence(self, memory_id: str, delta: float, evidence_ref: str) -> MemoryRecord:
        old = self.get(memory_id)
        if old is None:
            raise KeyError(memory_id)
        conf = min(1.0, max(0.0, old.confidence + delta))
        trust = old.provenance.trust
        if delta > 0 and trust is TrustLevel.AGENT_GENERATED and conf >= 0.8:
            trust = TrustLevel.VERIFIED
        new = old.next_version(confidence=conf, provenance=replace(
            old.provenance, trust=trust, source_ref=evidence_ref))
        self.supersede(old.id, new)
        return new

    def forget(self, memory_id: str, reason: str) -> None:
        with self.db.tx():
            self.db.execute("UPDATE memories SET deleted_reason=? WHERE id=?", (reason, memory_id))
            self.db.execute("DELETE FROM memories_fts WHERE memory_id=?", (memory_id,))
        if self.vectors is not None:
            self.vectors.remove(memory_id)

    # -- reads ----------------------------------------------------------------
    def get(self, memory_id: str) -> MemoryRecord | None:
        row = self.db.one("SELECT * FROM memories WHERE id=?", (memory_id,))
        return self._row(row) if row else None

    def query(self, q: MemoryQuery) -> list[ScoredMemory]:
        scores: dict[str, tuple[float, set[str]]] = {}
        match = fts_query(q.text) if q.text else None
        if match:
            for row in self.db.query(
                    "SELECT memory_id, bm25(memories_fts) AS s FROM memories_fts "
                    "WHERE memories_fts MATCH ? ORDER BY s LIMIT ?", (match, q.limit * 5)):
                kw = 1.0 / (1.0 + max(0.0, row["s"] + 10.0) / 10.0)  # bm25 is negative; lower = better
                scores[row["memory_id"]] = (kw, {"keyword"})
        if q.text and self.vectors is not None:
            for mid, sim in self.vectors.search(q.text, q.project_id, q.limit * 5):
                if sim < self.min_similarity:
                    break
                s, m = scores.get(mid, (0.0, set()))
                both = 0.1 if s > 0 else 0.0  # found by keyword AND meaning: stronger signal
                scores[mid] = (max(s, sim) + both, m | {"vector"})
        if q.entity_ids:
            for row in self.db.query("SELECT id, entity_ids FROM memories WHERE superseded_by IS NULL"):
                overlap = set(json.loads(row["entity_ids"] or "[]")) & set(q.entity_ids)
                if overlap:
                    s, m = scores.get(row["id"], (0.0, set()))
                    scores[row["id"]] = (s + 0.3 * len(overlap), m | {"graph"})
        if not q.text and not q.entity_ids:
            for row in self.db.query(
                    "SELECT id FROM memories WHERE superseded_by IS NULL AND deleted_reason IS NULL "
                    "AND (project_id=? OR scope='global') ORDER BY created_at DESC LIMIT ?",
                    (q.project_id, q.limit * 5)):
                scores[row["id"]] = (0.2, {"recent"})
        out: list[ScoredMemory] = []
        now = utcnow()
        for mid, (s, matched) in scores.items():
            rec = self.get(mid)
            if rec is None or not visible(rec, q):
                continue
            if q.entity_ids and not q.text and not set(rec.entity_ids) & set(q.entity_ids):
                continue
            age_days = (now - rec.created_at).total_seconds() / 86400
            score = 0.6 * min(1.0, s) + 0.3 * rec.confidence + 0.1 / (1.0 + age_days)
            text = rec.summary or rec.content
            out.append(ScoredMemory(rec, round(score, 4), estimate_tokens(text), tuple(sorted(matched))))
        out.sort(key=lambda m: m.score, reverse=True)
        return out[:q.limit]

    def count(self, project_id: str | None = None) -> int:
        if project_id:
            return self.db.scalar("SELECT COUNT(*) FROM memories WHERE project_id=? AND superseded_by IS NULL "
                                  "AND deleted_reason IS NULL", (project_id,))
        return self.db.scalar("SELECT COUNT(*) FROM memories WHERE superseded_by IS NULL AND deleted_reason IS NULL")

    @staticmethod
    def _row(row) -> MemoryRecord:
        return MemoryRecord(
            project_id=row["project_id"], kind=MemoryKind(row["kind"]), content=row["content"],
            provenance=Provenance(TrustLevel(row["trust"]), row["source_type"], row["source_ref"]),
            summary=row["summary"] or "", scope=MemoryScope(row["scope"]), confidence=row["confidence"],
            tags=tuple(json.loads(row["tags"] or "[]")), entity_ids=tuple(json.loads(row["entity_ids"] or "[]")),
            id=row["id"], version=row["version"], supersedes=row["supersedes"],
            superseded_by=row["superseded_by"], deleted_reason=row["deleted_reason"],
            created_at=datetime.fromisoformat(row["created_at"]))
