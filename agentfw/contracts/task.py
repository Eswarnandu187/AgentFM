"""Task Protocol: how tasks are represented, scheduled, verified and recovered.

Invariants
1. State only changes through `transition()`, which validates against
   TRANSITIONS and returns a TransitionEvent to persist in the same DB
   transaction as the new state.
2. DONE requires passing Evidence for every acceptance criterion.
   The worker that did the work cannot be the one that verifies it.
3. Every attempt is fingerprinted (approach + error). Repeating a
   fingerprint trips loop detection instead of burning more model calls.
4. Budgets are hard limits checked by the scheduler, not suggestions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from .common import Evidence, Usage, new_id, stable_hash, utcnow


class TaskState(str, Enum):
    PENDING = "pending"                # created, dependencies not met
    READY = "ready"                    # schedulable
    RUNNING = "running"
    VERIFYING = "verifying"            # work done, independent check in progress
    AWAITING_APPROVAL = "awaiting_approval"
    AWAITING_CAPACITY = "awaiting_capacity"  # API quota / rate limit
    BLOCKED = "blocked"                # missing info, failed dependency, loop detected
    PAUSED = "paused"                  # by user
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


S = TaskState
TERMINAL = {S.DONE, S.FAILED, S.CANCELLED}

TRANSITIONS: dict[TaskState, set[TaskState]] = {
    S.PENDING: {S.READY, S.BLOCKED, S.CANCELLED, S.PAUSED},
    S.READY: {S.RUNNING, S.PENDING, S.CANCELLED, S.PAUSED},
    S.RUNNING: {S.VERIFYING, S.AWAITING_APPROVAL, S.AWAITING_CAPACITY,
                S.BLOCKED, S.PAUSED, S.FAILED, S.CANCELLED, S.READY},  # READY = crash requeue
    S.VERIFYING: {S.DONE, S.READY, S.BLOCKED, S.FAILED},  # READY = verification failed, retry
    S.AWAITING_APPROVAL: {S.RUNNING, S.CANCELLED, S.BLOCKED},
    S.AWAITING_CAPACITY: {S.READY, S.CANCELLED, S.PAUSED},
    S.BLOCKED: {S.READY, S.CANCELLED, S.FAILED},
    S.PAUSED: {S.READY, S.CANCELLED},
    S.DONE: set(), S.FAILED: set(), S.CANCELLED: set(),
}


class TaskKind(str, Enum):
    REQUIREMENTS = "requirements"
    PLAN = "plan"
    IMPLEMENT = "implement"
    TEST = "test"
    RESEARCH = "research"
    REVIEW = "review"
    EXPERIMENT = "experiment"          # innovation engine


class VerificationMethod(str, Enum):
    TEST = "test"                      # named tests must pass
    COMMAND = "command"                # command exits 0
    FILE_EQUALS = "file_equals"        # exact text match via read_file
    SCHEMA = "schema"                  # output validates
    REVIEW = "review"                  # evaluator agent / human review
    LLM_JUDGE = "llm_judge"            # last resort; lowest weight


@dataclass(frozen=True)
class AcceptanceCriterion:
    description: str
    method: VerificationMethod
    check_ref: str | None = None       # test id / command / schema id
    id: str = field(default_factory=lambda: new_id("AC"))


@dataclass(frozen=True)
class Budget:
    max_model_calls: int = 40
    max_tokens: int = 200_000
    max_wall_s: int = 1800
    max_attempts: int = 4

    def exceeded_by(self, used: Usage, attempts: int) -> list[str]:
        out = []
        if used.model_calls > self.max_model_calls: out.append("model_calls")
        if used.input_tokens + used.output_tokens > self.max_tokens: out.append("tokens")
        if used.wall_ms > self.max_wall_s * 1000: out.append("wall_time")
        if attempts > self.max_attempts: out.append("attempts")
        return out


_ERRLINE = re.compile(r"^[A-Za-z_.]*(Error|Exception|Exit|Failure)\b.*")
_VOLATILE = re.compile(r"0x[0-9a-f]+|\d+|/tmp/\S+|[A-Za-z]:\\\S+", re.I)


def error_signature(error_text: str) -> str:
    """Normalise an error so 'same error, different line number/address' matches."""
    lines = [l.strip() for l in error_text.strip().splitlines() if l.strip()]
    errs = [l for l in lines if _ERRLINE.match(l)]
    best = (errs or lines or [""])[-1]
    return _VOLATILE.sub("#", best).strip()


@dataclass(frozen=True)
class Attempt:
    approach: str                      # short description of the strategy tried
    outcome: str                       # "success" | "failure"
    error_signature: str = ""
    usage: Usage = field(default_factory=Usage)
    agent: str = ""
    at: datetime = field(default_factory=utcnow)

    @property
    def fingerprint(self) -> str:
        return stable_hash([self.approach.strip().lower(), self.error_signature])


@dataclass
class Task:
    project_id: str
    title: str
    objective: str
    kind: TaskKind
    acceptance: list[AcceptanceCriterion]
    parent_id: str | None = None
    depends_on: list[str] = field(default_factory=list)
    priority: int = 50                 # 0 highest
    required_capabilities: list[str] = field(default_factory=list)
    assigned_agent: str | None = None
    skill_ref: str | None = None       # skill being reused, if any
    budget: Budget = field(default_factory=Budget)
    usage: Usage = field(default_factory=Usage)
    attempts: list[Attempt] = field(default_factory=list)
    state: TaskState = TaskState.PENDING
    checkpoint_ref: str | None = None  # git commit + DB checkpoint id
    id: str = field(default_factory=lambda: new_id("TASK"))
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)
    files: list[str] = field(default_factory=list)
    effort: str = "code"


@dataclass(frozen=True)
class TransitionEvent:
    task_id: str
    from_state: TaskState
    to_state: TaskState
    reason: str
    actor: str
    at: datetime = field(default_factory=utcnow)
    id: str = field(default_factory=lambda: new_id("EVT"))


class IllegalTransition(RuntimeError):
    pass


def transition(task: Task, to: TaskState, reason: str, actor: str,
               evidence: list[Evidence] | None = None) -> TransitionEvent:
    if to not in TRANSITIONS[task.state]:
        raise IllegalTransition(f"{task.state.value} -> {to.value}")
    if to is S.DONE:
        missing = unverified_criteria(task, evidence or [])
        if missing:
            raise IllegalTransition(f"cannot complete; unverified criteria: {missing}")
        if task.assigned_agent and actor == task.assigned_agent:
            raise IllegalTransition("a task cannot be verified by the agent that did it")
    if to is S.READY and task.state in (S.RUNNING, S.VERIFYING) and is_looping(task):
        raise IllegalTransition("loop detected: same approach failed with same error; "
                                "move to BLOCKED and re-plan")
    ev = TransitionEvent(task.id, task.state, to, reason, actor)
    task.state, task.updated_at = to, ev.at
    return ev


def unverified_criteria(task: Task, evidence: list[Evidence]) -> list[str]:
    passed = {e.criterion_id for e in evidence if e.passed}
    return [c.id for c in task.acceptance if c.id not in passed]


def is_looping(task: Task, repeat_threshold: int = 2) -> bool:
    """True if any failed (approach, error) fingerprint occurred `repeat_threshold` times."""
    counts: dict[str, int] = {}
    for a in task.attempts:
        if a.outcome == "failure":
            counts[a.fingerprint] = counts.get(a.fingerprint, 0) + 1
            if counts[a.fingerprint] >= repeat_threshold:
                return True
    return False


def ready_tasks(tasks: list[Task]) -> list[Task]:
    """Reference scheduling rule: PENDING tasks whose dependencies are all DONE,
    ordered by priority. Independent ready tasks may run in parallel."""
    by_id = {t.id: t for t in tasks}
    out = [t for t in tasks if t.state is S.PENDING
           and all(by_id.get(d) and by_id[d].state is S.DONE for d in t.depends_on)]
    return sorted(out, key=lambda t: (t.priority, t.created_at))


def find_cycle(tasks: list[Task]) -> list[str] | None:
    """Planner output must be a DAG; returns a cycle if one exists."""
    graph = {t.id: t.depends_on for t in tasks}
    WHITE, GREY, BLACK = 0, 1, 2
    color = {k: WHITE for k in graph}
    stack: list[str] = []

    def visit(n: str) -> list[str] | None:
        color[n] = GREY; stack.append(n)
        for m in graph.get(n, []):
            if color.get(m) == GREY:
                return stack[stack.index(m):] + [m]
            if color.get(m) == WHITE and (c := visit(m)):
                return c
        color[n] = BLACK; stack.pop()
        return None

    for n in graph:
        if color[n] == WHITE and (c := visit(n)):
            return c
    return None
