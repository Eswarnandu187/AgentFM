"""Failure classification -> recovery action (design doc section 7)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class RecoveryAction(str, Enum):
    RETRY_WITH_FEEDBACK = "retry_with_feedback"  # same task, error goes into context
    WAIT_CAPACITY = "wait_capacity"              # rate limit / quota: AWAITING_CAPACITY
    FALLBACK_MODEL = "fallback_model"            # gateway tries the next approved model
    REDUCE_CONTEXT = "reduce_context"            # repack a smaller context packet
    REPLAN = "replan"                            # architecture wrong / loop detected
    ASK_USER = "ask_user"                        # missing info, approval needed
    RESTORE_ENV = "restore_env"                  # dependency conflict
    BLOCK = "block"                              # stop spending; needs a human


@dataclass(frozen=True)
class Diagnosis:
    category: str
    action: RecoveryAction
    hint: str


_RULES: list[tuple[str, re.Pattern, RecoveryAction, str]] = [
    ("syntax", re.compile(r"SyntaxError|IndentationError|TabError"), RecoveryAction.RETRY_WITH_FEEDBACK,
     "Fix the syntax at the reported line; rewrite the whole file if edits are tangled."),
    ("import", re.compile(r"ModuleNotFoundError|ImportError|No module named"), RecoveryAction.RESTORE_ENV,
     "A dependency is missing: use the standard library, or request approval to install it."),
    ("dependency_conflict", re.compile(r"ResolutionImpossible|version conflict|incompatible", re.I),
     RecoveryAction.RESTORE_ENV, "Pin compatible versions or restore the last checkpoint."),
    ("test_failure", re.compile(r"AssertionError|FAILED|failures=|errors=|Traceback"),
     RecoveryAction.RETRY_WITH_FEEDBACK, "Read the failing assertion and fix the requirement it checks."),
    ("rate_limit", re.compile(r"rate.?limit|429|quota", re.I), RecoveryAction.WAIT_CAPACITY,
     "Queue and retry after the provider's retry-after."),
    ("model_unavailable", re.compile(r"ModelUnavailable|503|502|connection refused", re.I),
     RecoveryAction.FALLBACK_MODEL, "Use an approved fallback model."),
    ("context_overflow", re.compile(r"context length|too many tokens|ContextOverflow", re.I),
     RecoveryAction.REDUCE_CONTEXT, "Repack the context with a smaller budget."),
    ("git_conflict", re.compile(r"CONFLICT \(|merge conflict", re.I), RecoveryAction.ASK_USER,
     "Coordinate the conflicting changes before continuing."),
    ("out_of_memory", re.compile(r"MemoryError|Killed|out of memory|OOM", re.I), RecoveryAction.REPLAN,
     "Reduce workload size or change strategy."),
    ("timeout", re.compile(r"TIMEOUT|timed out", re.I), RecoveryAction.RETRY_WITH_FEEDBACK,
     "The command hung; avoid blocking calls / infinite loops."),
]


def diagnose(error_type: str | None, text: str) -> Diagnosis:
    if error_type == "approval_pending":
        return Diagnosis("approval", RecoveryAction.ASK_USER, "Waiting for the user to approve.")
    if error_type == "permission_denied":
        return Diagnosis("permission", RecoveryAction.REPLAN, "That action is not permitted; find another way.")
    if error_type == "loop":
        return Diagnosis("loop", RecoveryAction.REPLAN, "Same approach failed with the same error repeatedly.")
    if error_type == "missing_information":
        return Diagnosis("missing_information", RecoveryAction.ASK_USER, "Ask the user or trigger research.")
    for cat, rx, action, hint in _RULES:
        if rx.search(text or "") or rx.search(error_type or ""):
            return Diagnosis(cat, action, hint)
    return Diagnosis("unknown", RecoveryAction.RETRY_WITH_FEEDBACK, "Investigate the error output.")
