"""Tool Protocol: how tools are described, authorized, registered and executed.

Invariants
1. Permissions are enforced by `authorize()` in the executor, never by prompts.
2. A tool's permissions are declared in its spec; a call cannot widen them.
3. No principal can register a tool needing permissions it does not hold
   itself, and agent-created tools always need human approval (no self-grant).
4. Tools with EXTERNAL side effects must be idempotent or carry an
   idempotency key, so crash recovery cannot repeat them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from .common import Usage, new_id, stable_hash


class Permission(str, Enum):
    READ_WORKSPACE = "read_workspace"
    WRITE_WORKSPACE = "write_workspace"
    EXEC_SANDBOX = "exec_sandbox"
    NETWORK_PUBLIC = "network_public"
    READ_OUTSIDE_WORKSPACE = "read_outside_workspace"
    WRITE_OUTSIDE_WORKSPACE = "write_outside_workspace"
    INSTALL_DEPENDENCY = "install_dependency"
    DELETE_USER_FILES = "delete_user_files"
    GIT_PUSH_REMOTE = "git_push_remote"
    SYSTEM_CONFIG = "system_config"
    USE_CREDENTIAL = "use_credential"
    PRODUCTION_DATA = "production_data"


class Decision(str, Enum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


# Defaults from the design doc. Projects may tighten; loosening needs the user.
DEFAULT_POLICY: dict[Permission, Decision] = {
    Permission.READ_WORKSPACE: Decision.ALLOW,
    Permission.WRITE_WORKSPACE: Decision.ALLOW,
    Permission.EXEC_SANDBOX: Decision.ALLOW,
    Permission.NETWORK_PUBLIC: Decision.ALLOW,
    Permission.READ_OUTSIDE_WORKSPACE: Decision.REQUIRE_APPROVAL,
    Permission.WRITE_OUTSIDE_WORKSPACE: Decision.REQUIRE_APPROVAL,
    Permission.INSTALL_DEPENDENCY: Decision.REQUIRE_APPROVAL,
    Permission.DELETE_USER_FILES: Decision.REQUIRE_APPROVAL,
    Permission.GIT_PUSH_REMOTE: Decision.REQUIRE_APPROVAL,
    Permission.SYSTEM_CONFIG: Decision.REQUIRE_APPROVAL,
    Permission.USE_CREDENTIAL: Decision.REQUIRE_APPROVAL,  # plus per-credential scoping
    Permission.PRODUCTION_DATA: Decision.DENY,
}

_STRICTNESS = {Decision.ALLOW: 0, Decision.REQUIRE_APPROVAL: 1, Decision.DENY: 2}


class SideEffect(str, Enum):
    NONE = "none"          # pure read / compute
    LOCAL = "local"        # workspace files, sandbox; undoable via git checkpoint
    EXTERNAL = "external"  # network writes, pushes, emails: not undoable


class ToolStatus(str, Enum):
    DRAFT = "draft"
    VALIDATED = "validated"    # its tests passed in the sandbox
    REGISTERED = "registered"  # approved and callable
    DEPRECATED = "deprecated"


@dataclass(frozen=True)
class ExecutionLimits:
    timeout_s: float = 60
    max_memory_mb: int = 1024
    max_output_bytes: int = 1_000_000
    network: bool = False


@dataclass(frozen=True)
class ToolSpec:
    name: str
    version: str
    description: str
    input_schema: dict[str, Any]       # JSON Schema; MCP-compatible
    output_schema: dict[str, Any]
    permissions: frozenset[Permission]
    side_effect: SideEffect
    idempotent: bool
    limits: ExecutionLimits = ExecutionLimits()
    tests: tuple[str, ...] = ()        # test ids that must pass before VALIDATED
    created_by: str = "system"         # "system", "user", or "agent:<name>"
    status: ToolStatus = ToolStatus.DRAFT

    def __post_init__(self) -> None:
        if Permission.NETWORK_PUBLIC in self.permissions and not self.limits.network:
            raise ValueError("NETWORK_PUBLIC permission requires limits.network=True")
        if self.limits.network and Permission.NETWORK_PUBLIC not in self.permissions:
            raise ValueError("network access must be declared as a permission")

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"


@dataclass(frozen=True)
class ToolCall:
    tool: str                          # "name@version"
    args: dict[str, Any]
    requested_by: str                  # agent id
    task_id: str
    run_id: str
    idempotency_key: str | None = None
    call_id: str = field(default_factory=lambda: new_id("CALL"))

    def default_idempotency_key(self) -> str:
        return stable_hash([self.task_id, self.tool, self.args])


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    ok: bool
    output: Any = None
    error_type: str | None = None      # "timeout", "permission_denied", "schema_violation", ...
    error: str | None = None
    usage: Usage = field(default_factory=Usage)
    output_truncated: bool = False


@dataclass(frozen=True)
class AuthorizationResult:
    decision: Decision
    reasons: tuple[str, ...]


def authorize(spec: ToolSpec, call: ToolCall,
              policy: dict[Permission, Decision] = DEFAULT_POLICY,
              approved_permissions: frozenset[Permission] = frozenset()) -> AuthorizationResult:
    """Strictest decision across the tool's declared permissions.

    `approved_permissions` are grants the user gave for this specific call.
    DENY can never be approved away here.
    """
    if spec.status is not ToolStatus.REGISTERED:
        return AuthorizationResult(Decision.DENY, (f"{spec.ref} is {spec.status.value}",))
    if call.tool != spec.ref:
        return AuthorizationResult(Decision.DENY, ("call/spec version mismatch",))
    if spec.side_effect is SideEffect.EXTERNAL and not spec.idempotent and not call.idempotency_key:
        return AuthorizationResult(Decision.DENY, ("external side effect needs idempotency_key",))
    worst, reasons = Decision.ALLOW, []
    for p in sorted(spec.permissions, key=lambda p: p.value):
        d = policy.get(p, Decision.DENY)   # unknown permission -> deny
        if d is Decision.REQUIRE_APPROVAL and p in approved_permissions:
            d = Decision.ALLOW
        if d is not Decision.ALLOW:
            reasons.append(f"{p.value}: {d.value}")
        if _STRICTNESS[d] > _STRICTNESS[worst]:
            worst = d
    return AuthorizationResult(worst, tuple(reasons))


class RegistrationError(PermissionError):
    pass


def check_registration(spec: ToolSpec, registrant: str,
                       registrant_grants: frozenset[Permission],
                       human_approved: bool) -> None:
    """Raise unless `spec` may move to REGISTERED. Enforces the no-self-grant rule."""
    if spec.status is not ToolStatus.VALIDATED:
        raise RegistrationError("only VALIDATED tools (tests passed) can be registered")
    if not spec.tests:
        raise RegistrationError("tools must ship with tests")
    excess = spec.permissions - registrant_grants
    if excess:
        raise RegistrationError(f"{registrant} cannot grant {sorted(p.value for p in excess)}")
    if registrant.startswith("agent:") and not human_approved:
        raise RegistrationError("agent-created tools require human approval")


@runtime_checkable
class ToolRegistry(Protocol):
    def register(self, spec: ToolSpec, registrant: str, human_approved: bool) -> ToolSpec: ...
    def get(self, ref: str) -> ToolSpec | None: ...
    def search(self, need: str, limit: int = 5) -> list[ToolSpec]: ...
    def deprecate(self, ref: str, reason: str) -> None: ...


@runtime_checkable
class ToolExecutor(Protocol):
    async def execute(self, call: ToolCall) -> ToolResult:
        """Validate args against input_schema, authorize, run in sandbox under
        limits, validate output_schema, emit a tool_call event. Never raises
        for tool failure; returns ok=False with error_type."""
