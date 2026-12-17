"""Shared primitives used by every contract.

Design rules that apply everywhere:
- Every record carries Provenance, so trust is never inferred from content.
- IDs are prefixed strings (MEM_, TASK_, ...) so they are readable in logs.
- Timestamps are UTC and timezone-aware.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

CONTRACT_VERSION = "0.1.0"


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def stable_hash(obj: Any) -> str:
    """Deterministic hash of JSON-serialisable data (dedupe, cache keys, loop detection)."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class TrustLevel(str, Enum):
    """Where information came from. Ordered from most to least trusted.

    EXTERNAL_UNTRUSTED content (web pages, API responses, crawled docs) may be
    stored and quoted, but must never be rendered into a prompt as instructions.
    """
    SYSTEM = "system"                  # framework code / config
    USER = "user"                      # the human operator
    VERIFIED = "verified"              # agent claim confirmed by a test/execution
    AGENT_GENERATED = "agent_generated"
    EXTERNAL_UNTRUSTED = "external_untrusted"

    @property
    def rank(self) -> int:
        return list(TrustLevel).index(self)


@dataclass(frozen=True)
class Provenance:
    trust: TrustLevel
    source_type: str                   # "user_chat", "web", "tool:pytest", "agent:planner", ...
    source_ref: str | None = None      # URL, event_id, file path, ...
    run_id: str | None = None
    captured_at: datetime = field(default_factory=utcnow)


@dataclass
class Usage:
    """Resource accounting attached to model calls, tool calls and agent results."""
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_calls: int = 0
    wall_ms: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.model_calls + other.model_calls,
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cached_calls + other.cached_calls,
            self.wall_ms + other.wall_ms,
            self.cost_usd + other.cost_usd,
        )


@dataclass(frozen=True)
class Evidence:
    """Proof that something happened. Completion claims require evidence, not assertions."""
    kind: str                          # "test_run", "command_exit", "diff", "review", "llm_judge"
    ref: str                           # event_id / artifact_id / test_result_id
    passed: bool
    summary: str = ""
    criterion_id: str | None = None    # which acceptance criterion this supports
