"""Model Protocol: how LLM providers (hosted NIM, local Ollama/llama.cpp, ...) plug in.

Agents never talk to providers. They send ModelRequests to the Model Gateway,
which: (1) checks the response cache by cache_key, (2) coalesces identical
in-flight requests, (3) picks a provider by capability + capacity + cost,
(4) falls back along an approved chain, (5) records Usage.

Untrusted content is passed as role="data" messages, which providers must
render inside clearly delimited blocks, never as system/user instructions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlsplit

from .common import TrustLevel, Usage, stable_hash


class Capability(str, Enum):
    CHAT = "chat"
    TOOL_CALLING = "tool_calling"
    JSON_SCHEMA = "json_schema"
    CODE = "code"
    EMBEDDING = "embedding"
    VISION = "vision"
    LONG_CONTEXT = "long_context"


@dataclass(frozen=True)
class RateLimits:
    requests_per_min: int | None = None
    tokens_per_min: int | None = None
    requests_per_day: int | None = None


@dataclass(frozen=True)
class ModelSpec:
    model_id: str                      # "nim/nemotron-...", "ollama/qwen2.5-coder:7b"
    provider: str
    capabilities: frozenset[Capability]
    context_window: int
    max_output_tokens: int
    local: bool
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0
    rate_limits: RateLimits = RateLimits()


Role = Literal["system", "user", "assistant", "tool", "data"]


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str
    trust: TrustLevel = TrustLevel.SYSTEM
    name: str | None = None            # tool name for role="tool"
    image_urls: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.trust is TrustLevel.EXTERNAL_UNTRUSTED and self.role != "data":
            raise ValueError("untrusted content must use role='data'")
        if self.image_urls and self.role != "user":
            raise ValueError("Only user messages can include images")
        for url in self.image_urls:
            parts = urlsplit(url)
            if parts.scheme != "https" or not parts.hostname or parts.username is not None:
                raise ValueError("Images require an HTTPS URL without credentials")


class Priority(int, Enum):
    INTERACTIVE = 0                    # user is waiting
    TASK = 1
    BACKGROUND = 2                     # research / innovation; first to be deferred


@dataclass(frozen=True)
class ModelRequest:
    messages: tuple[ChatMessage, ...]
    required: frozenset[Capability] = frozenset({Capability.CHAT})
    response_schema: dict[str, Any] | None = None
    tools: tuple[dict[str, Any], ...] = ()
    max_output_tokens: int = 2048
    temperature: float | None = 0.0  # None selects model-specific sampling defaults
    seed: int | None = None
    preferred_models: tuple[str, ...] = ()   # ordered; gateway may still fall back
    allow_fallback: bool = True
    cacheable: bool = True             # False for anything that must be fresh
    priority: Priority = Priority.TASK
    component: str = "unknown"         # "planner", "evaluator", ... for usage tracking
    task_id: str | None = None

    @property
    def cache_key(self) -> str:
        """Identical requests from different workers collapse to one call.
        Excludes routing/accounting fields that don't change the answer."""
        return stable_hash({
            "m": [(m.role, m.content, m.name, m.image_urls) for m in self.messages],
            "schema": self.response_schema, "tools": self.tools,
            "max": self.max_output_tokens, "t": self.temperature, "seed": self.seed,
            "cap": sorted(c.value for c in self.required),
        })

    @property
    def deterministic(self) -> bool:
        return self.temperature == 0.0


@dataclass(frozen=True)
class ModelResponse:
    model_id: str
    content: str
    tool_calls: tuple[dict[str, Any], ...] = ()
    parsed: Any = None                 # set when response_schema validated
    finish_reason: Literal["stop", "length", "tool_calls", "error"] = "stop"
    usage: Usage = field(default_factory=Usage)
    cached: bool = False


# Typed errors drive Failure Recovery; never string-match provider messages.
class ModelError(Exception):
    retryable = False

class RateLimited(ModelError):
    retryable = True
    def __init__(self, retry_after_s: float | None = None):
        super().__init__(f"rate limited, retry after {retry_after_s}s")
        self.retry_after_s = retry_after_s

class ModelUnavailable(ModelError):
    retryable = True

class ContextOverflow(ModelError):
    """Not retryable as-is: the Context Engine must repack a smaller packet."""

class InvalidResponse(ModelError):
    """Output failed response_schema validation; one repair retry is allowed."""
    retryable = True


@dataclass(frozen=True)
class Health:
    available: bool
    latency_ms: float | None = None
    remaining_requests: int | None = None
    detail: str = ""


@runtime_checkable
class ModelProvider(Protocol):
    @property
    def models(self) -> list[ModelSpec]: ...
    async def complete(self, model_id: str, req: ModelRequest) -> ModelResponse:
        """Raise a ModelError subclass on failure."""
    async def embed(self, model_id: str, texts: list[str]) -> list[list[float]]: ...
    async def health(self) -> Health: ...
    def count_tokens(self, model_id: str, text: str) -> int: ...


@runtime_checkable
class ModelGateway(Protocol):
    async def complete(self, req: ModelRequest) -> ModelResponse: ...
    def usage_since(self, since_iso: str, component: str | None = None) -> Usage: ...


def eligible(spec: ModelSpec, req: ModelRequest, prompt_tokens: int) -> bool:
    """Reference routing filter."""
    return (req.required <= spec.capabilities
            and (Capability.VISION in spec.capabilities or not any(m.image_urls for m in req.messages))
            and prompt_tokens + req.max_output_tokens <= spec.context_window
            and req.max_output_tokens <= spec.max_output_tokens)
