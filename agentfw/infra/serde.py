"""JSON (de)serialisation for contract dataclasses."""
from __future__ import annotations

import dataclasses
import json
from datetime import datetime
from enum import Enum
from typing import Any

from ..contracts.common import Evidence, Usage
from ..contracts.task import (AcceptanceCriterion, Attempt, Budget, Task, TaskKind, TaskState,
                              VerificationMethod)


def to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = [to_jsonable(v) for v in obj]
        return sorted(items, key=str) if isinstance(obj, (set, frozenset)) else items
    return obj


def dumps(obj: Any) -> str:
    return json.dumps(to_jsonable(obj), ensure_ascii=False)


def _dt(v: str | None) -> datetime:
    return datetime.fromisoformat(v) if v else datetime.now()


def usage_from(d: dict | None) -> Usage:
    return Usage(**d) if d else Usage()


def evidence_from(d: dict) -> Evidence:
    return Evidence(**d)


def task_from_dict(d: dict) -> Task:
    return Task(
        project_id=d["project_id"], title=d["title"], objective=d["objective"],
        kind=TaskKind(d["kind"]),
        acceptance=[AcceptanceCriterion(c["description"], VerificationMethod(c["method"]),
                                        c.get("check_ref"), c["id"]) for c in d["acceptance"]],
        parent_id=d.get("parent_id"), depends_on=list(d.get("depends_on", [])),
        priority=d.get("priority", 50), required_capabilities=list(d.get("required_capabilities", [])),
        assigned_agent=d.get("assigned_agent"), skill_ref=d.get("skill_ref"),
        budget=Budget(**d["budget"]) if d.get("budget") else Budget(),
        usage=usage_from(d.get("usage")),
        attempts=[Attempt(a["approach"], a["outcome"], a.get("error_signature", ""),
                          usage_from(a.get("usage")), a.get("agent", ""), _dt(a.get("at")))
                  for a in d.get("attempts", [])],
        state=TaskState(d["state"]), checkpoint_ref=d.get("checkpoint_ref"),
        id=d["id"], created_at=_dt(d.get("created_at")), updated_at=_dt(d.get("updated_at")),
        files=d.get("files", []), effort=d.get("effort", "code"),
    )
