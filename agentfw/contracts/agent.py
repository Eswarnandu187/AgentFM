"""Agent Protocol: how agents communicate and exchange results.

Agents never call each other directly. Every message goes through the
Orchestrator's bus, which persists it as an event, so any run can be
replayed and any decision traced to its inputs (memory ids, tool calls).

Agents are stateless between messages: everything they need arrives in the
AgentContext (a context packet built by the Context Engine), and everything
they produce leaves in an AgentResult. That is what makes crash recovery
possible without asking an LLM to reconstruct history.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from .common import Evidence, Usage, new_id, utcnow
from .tool import Permission


class AgentRole(str, Enum):
    REQUIREMENTS = "requirements"
    PLANNER = "planner"
    WORKER = "worker"
    EVALUATOR = "evaluator"
    RESEARCHER = "researcher"
    SUPERVISOR = "supervisor"
    KNOWLEDGE_GAINER = "knowledge_gainer"
    INNOVATOR = "innovator"


class MessageType(str, Enum):
    ASSIGN = "assign"                  # orchestrator -> agent: do this task
    RESULT = "result"                  # agent -> orchestrator
    PROGRESS = "progress"
    QUESTION = "question"              # needs info from user or another role
    APPROVAL_REQUEST = "approval_request"
    CANCEL = "cancel"


@dataclass(frozen=True)
class AgentMessage:
    type: MessageType
    sender: str                        # "orchestrator" or agent id
    recipient: str
    run_id: str
    task_id: str
    payload: dict[str, Any]
    correlation_id: str | None = None  # id of the message being answered
    memory_refs: tuple[str, ...] = ()
    artifact_refs: tuple[str, ...] = ()
    id: str = field(default_factory=lambda: new_id("MSG"))
    at: datetime = field(default_factory=utcnow)


@dataclass(frozen=True)
class ContextSection:
    name: str                          # "objective", "project_knowledge", "source_code", ...
    content: str
    source_ids: tuple[str, ...]        # memory/node/event ids it was built from
    tokens: int
    untrusted: bool = False


@dataclass(frozen=True)
class AgentContext:
    """Built by the Context Engine for exactly one task step."""
    task_id: str
    run_id: str
    sections: tuple[ContextSection, ...]
    token_budget: int
    allowed_tools: tuple[str, ...]     # tool refs; executor still re-authorizes
    granted_permissions: frozenset[Permission]
    usage_remaining: Usage

    @property
    def tokens_used(self) -> int:
        return sum(s.tokens for s in self.sections)


class ResultStatus(str, Enum):
    COMPLETED = "completed"            # claims done; Evaluator still verifies
    NEEDS_INPUT = "needs_input"
    NEEDS_APPROVAL = "needs_approval"
    FAILED = "failed"
    PARTIAL = "partial"


@dataclass(frozen=True)
class FailureReport:
    category: str                      # maps to recovery table: "syntax", "test", "rate_limit", ...
    error_signature: str
    approach: str
    detail: str = ""


@dataclass(frozen=True)
class ProposedMemory:
    """Agents propose memories; the Knowledge Gainer decides what is stored."""
    kind: str
    content: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentResult:
    task_id: str
    agent_id: str
    status: ResultStatus
    summary: str                       # human-readable decision summary (not chain of thought)
    outputs: dict[str, Any] = field(default_factory=dict)
    artifacts: tuple[str, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    failures: tuple[FailureReport, ...] = ()
    proposed_memories: tuple[ProposedMemory, ...] = ()
    follow_up_tasks: tuple[dict[str, Any], ...] = ()  # planner validates before creating
    confidence: float = 0.5
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        if self.status is ResultStatus.FAILED and not self.failures:
            raise ValueError("FAILED results must include a FailureReport")
        if self.status is ResultStatus.COMPLETED and not (self.evidence or self.artifacts):
            raise ValueError("COMPLETED results must include evidence or artifacts")


@dataclass(frozen=True)
class AgentCard:
    """Registry entry: what an agent is and may do."""
    agent_id: str
    role: AgentRole
    version: str
    capabilities: frozenset[str]       # task kinds / skills it can take
    max_permissions: frozenset[Permission]
    default_models: tuple[str, ...] = ()


@runtime_checkable
class Agent(Protocol):
    card: AgentCard
    async def handle(self, msg: AgentMessage, ctx: AgentContext) -> AgentResult: ...


@runtime_checkable
class MessageBus(Protocol):
    async def send(self, msg: AgentMessage) -> None:
        """Persist as event, then deliver. At-least-once; handlers must dedupe on msg.id."""
    async def history(self, task_id: str) -> list[AgentMessage]: ...
