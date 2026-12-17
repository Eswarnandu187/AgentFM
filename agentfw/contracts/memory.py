"""Memory Protocol: how information is stored, updated and retrieved.

Invariants
1. Append-only: records are never edited in place. An update writes a new
   version and marks the old one `superseded_by`. History stays auditable.
2. Content-addressed dedupe: identical (project, kind, content) -> same record.
3. Forgetting is a soft delete with a reason; hard deletion is a retention job.
4. Retrieval returns scores and a token estimate so the Context Engine can
   pack a budget. The store decides *what matches*; the Context Engine
   decides *what the model sees*.
5. Untrusted records are excluded from retrieval unless explicitly requested.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from typing import Protocol, runtime_checkable

from .common import Provenance, TrustLevel, new_id, stable_hash, utcnow


class MemoryKind(str, Enum):
    FACT = "fact"                      # "FastAPI 0.115 requires pydantic>=2"
    EPISODE = "episode"                # what happened in a run
    ERROR_SOLUTION = "error_solution"  # error signature -> fix that worked
    FAILED_APPROACH = "failed_approach"  # what did NOT work (feeds loop prevention)
    DECISION = "decision"              # architecture/tech choice + rationale
    PREFERENCE = "preference"          # user preference
    OBSERVATION = "observation"        # environment / innovation-engine observation


class MemoryScope(str, Enum):
    PROJECT = "project"                # visible only inside its project
    GLOBAL = "global"                  # reusable across projects (no secrets, no user code)


@dataclass(frozen=True)
class MemoryRecord:
    project_id: str | None
    kind: MemoryKind
    content: str
    provenance: Provenance
    summary: str = ""
    scope: MemoryScope = MemoryScope.PROJECT
    confidence: float = 0.5            # 0..1, raised by verification, lowered by contradiction
    tags: tuple[str, ...] = ()
    entity_ids: tuple[str, ...] = ()   # links into the knowledge/code graph
    id: str = field(default_factory=lambda: new_id("MEM"))
    version: int = 1
    supersedes: str | None = None
    superseded_by: str | None = None
    deleted_reason: str | None = None
    created_at: datetime = field(default_factory=utcnow)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if self.scope is MemoryScope.PROJECT and not self.project_id:
            raise ValueError("project-scoped memory needs project_id")

    @property
    def content_hash(self) -> str:
        return stable_hash([self.project_id, self.kind.value, self.content])

    @property
    def is_live(self) -> bool:
        return self.superseded_by is None and self.deleted_reason is None

    def next_version(self, **changes) -> "MemoryRecord":
        """Build the record that will supersede this one."""
        return replace(self, id=new_id("MEM"), version=self.version + 1,
                       supersedes=self.id, superseded_by=None,
                       created_at=utcnow(), **changes)


@dataclass(frozen=True)
class MemoryQuery:
    project_id: str | None
    text: str | None = None            # hybrid: FTS5 keyword + vector
    kinds: tuple[MemoryKind, ...] = ()
    tags: tuple[str, ...] = ()
    entity_ids: tuple[str, ...] = ()   # graph-neighbourhood expansion
    min_confidence: float = 0.0
    include_global: bool = True
    include_untrusted: bool = False
    include_history: bool = False      # superseded versions
    limit: int = 20


@dataclass(frozen=True)
class ScoredMemory:
    record: MemoryRecord
    score: float                       # fused relevance, 0..1
    token_estimate: int
    matched_by: tuple[str, ...]        # ("keyword", "vector", "graph", "tag")


@runtime_checkable
class MemoryStore(Protocol):
    def put(self, record: MemoryRecord) -> str:
        """Insert. If a live record with the same content_hash exists, return its id."""
    def get(self, memory_id: str) -> MemoryRecord | None: ...
    def supersede(self, old_id: str, new: MemoryRecord) -> str:
        """Write `new` (must have supersedes=old_id) and close `old_id`."""
    def adjust_confidence(self, memory_id: str, delta: float, evidence_ref: str) -> MemoryRecord: ...
    def forget(self, memory_id: str, reason: str) -> None: ...
    def query(self, q: MemoryQuery) -> list[ScoredMemory]: ...


def visible(record: MemoryRecord, q: MemoryQuery) -> bool:
    """Reference filter every MemoryStore.query implementation must apply."""
    if not q.include_history and not record.is_live:
        return False
    if record.deleted_reason is not None:
        return False
    if record.scope is MemoryScope.PROJECT and record.project_id != q.project_id:
        return False  # project isolation
    if record.scope is MemoryScope.GLOBAL and not q.include_global:
        return False
    if record.provenance.trust is TrustLevel.EXTERNAL_UNTRUSTED and not q.include_untrusted:
        return False
    if record.confidence < q.min_confidence:
        return False
    if q.kinds and record.kind not in q.kinds:
        return False
    if q.tags and not set(q.tags) & set(record.tags):
        return False
    return True
