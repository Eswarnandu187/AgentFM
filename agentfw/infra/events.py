"""Structured event log: every agent action, tool call and decision is an event."""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from ..contracts.common import Usage, new_id, utcnow
from .db import Database

_SECRET_PATTERNS = [
    re.compile(r"(nvapi-|sk-|sk_live_|ghp_|gho_|xox[bap]-|AKIA)[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)(\"?(api[_-]?key|token|secret|password|authorization)\"?\s*[:=]\s*\"?)([^\s\",]+)"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+"),
]


def redact(text: str) -> str:
    text = _SECRET_PATTERNS[0].sub(lambda m: m.group(1) + "***REDACTED***", text)
    text = _SECRET_PATTERNS[1].sub(lambda m: m.group(1) + "***REDACTED***", text)
    return _SECRET_PATTERNS[2].sub("Bearer ***REDACTED***", text)


Listener = Callable[[dict], None]


class EventLog:
    def __init__(self, db: Database):
        self.db = db
        self._listeners: list[Listener] = []

    def subscribe(self, fn: Listener) -> None:
        self._listeners.append(fn)

    def emit(self, action: str, *, run_id: str | None = None, task_id: str | None = None,
             agent: str = "system", status: str = "ok", model: str | None = None,
             duration_ms: int = 0, usage: Usage | None = None, refs: list[str] | tuple = (),
             detail: Any = None) -> str:
        u = usage or Usage()
        detail_s = redact(detail if isinstance(detail, str) else json.dumps(detail, default=str)) \
            if detail is not None else None
        ev = dict(id=new_id("EVT"), run_id=run_id, task_id=task_id, agent=agent, action=action,
                  status=status, model=model, duration_ms=duration_ms, model_calls=u.model_calls,
                  input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                  refs=json.dumps(list(refs)), detail=detail_s, at=utcnow().isoformat())
        self.db.execute(f"INSERT INTO events({','.join(ev)}) VALUES ({','.join('?' * len(ev))})",
                        tuple(ev.values()))
        for fn in self._listeners:
            try:
                fn(ev)
            except Exception:
                pass
        return ev["id"]

    def for_run(self, run_id: str, limit: int = 1000) -> list[dict]:
        return [dict(r) for r in self.db.query(
            "SELECT * FROM events WHERE run_id=? ORDER BY at, rowid LIMIT ?", (run_id, limit))]
