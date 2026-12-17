"""Routing policy for the FreeLLMAPI NIM snapshot and existing live presets.

Bucket assignments are scheduling preferences, not benchmarks. Keep specialist
endpoints visible in discovery but out of the general-purpose agent pool.
"""
from dataclasses import dataclass

from ..contracts.model import ModelSpec


@dataclass(frozen=True)
class Profile:
    tier: str
    context: int = 32_768  # conservative budget when the catalog has no figure
    tools: bool = False
    vision: bool = False
    output_limit: int = 32_768


KIMI = "moonshotai/kimi-k3.1-pro"
MINIMAX = "minimaxai/minimax-m3.1-flash"
LAGUNA = "poolside/laguna-xs-2.1"
SHARED_MODELS = (KIMI, MINIMAX, LAGUNA)
ALIASES = {model.split("/")[1]: model for model in SHARED_MODELS}


def canonical_model(model: str) -> str:
    return ALIASES.get(model, model)


# https://freellmapi.co/free-nvidia-api (2026-12-14, 18 named rows)
CATALOG = {
    "nvidia/nemotron-3-ultra-550b-a55b": Profile("reason", 1_000_000, True),
    "mistralai/mistral-large-4-1t-a52b": Profile("reason"),
    "nvidia/nemotron-3-super-120b-a12b": Profile("reason", 262_000, True),
    "stepfun-ai/step-5-preview": Profile("reason"),
    LAGUNA: Profile("code", 262_000, tools=True, output_limit=8192),
    "nvidia/nemotron-3.5-lightning-30b-a3b": Profile("research", 1_000_000, True),
    "z-ai/glm-5.3-flash": Profile("research", 1_000_000, True),
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning": Profile("research", 262_000, vision=True),
    MINIMAX: Profile("small", 262_000, tools=True, vision=True, output_limit=16_384),
    "nvidia/nemotron-3.5-bolt-e4b": Profile("small"),
    "openai/gpt-oss-20b": Profile("small", 131_000, True),
    "google/diffusiongemma-26b-a4b-it": Profile("small", 262_000, vision=True),
    "meta/llama-3.2-90b-vision-instruct": Profile("research", 131_000, True, True),
    "nvidia/ising-calibration-1.5-31b": Profile("calibration", 131_000, vision=True),
    "nvidia/riva-translate-4b-instruct-v2": Profile("translation", 33_000),
    "nvidia/nemotron-3.5-content-safety": Profile("safety", 131_000),
    "nvidia/llama-3.1-nemoguard-8b-content-safety": Profile("safety", 131_000),
    "nvidia/llama-3.1-nemoguard-8b-topic-control": Profile("safety", 131_000),
    # Current safety endpoint and additional presets from the original framework.
    "nvidia/llama-3.1-nemotron-safety-guard-8b-v3": Profile("safety"),
    KIMI: Profile("reason", 128_000, vision=True, output_limit=16_384),
    "nvidia/nemotron-3.5-super-vl-120b-a12b": Profile("reason", 128_000, vision=True),
    "qwen/qwen4-35b-a3b": Profile("code", 128_000),
}

ORDER = {
    "small": ("local", "small", "code", "research", "reason"),
    "research": ("research", "code", "reason", "local", "small"),
    "code": ("code", "reason", "research", "local", "small"),
    "reason": ("reason", "code", "research", "local", "small"),
}
NIM_PREFERRED = [m for m, profile in CATALOG.items() if profile.tier in ORDER]


def route(specs: list[ModelSpec], role: str, effort: str = "", learned: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Keep learned preferences within a tier. Use different first choices for review and design."""
    tier = effort or {"requirements": "small", "researcher": "research", "worker": "code"}.get(role, "reason")
    order = ORDER[tier]
    preferred = {"planner": ("nvidia/nemotron-3-ultra-550b-a55b", KIMI),
                 "evaluator": ("nvidia/nemotron-3.5-super-vl-120b-a12b",)}.get(role, ())
    ranks = {m: i for i, m in enumerate(learned)}

    def rank(spec):
        group = "local" if spec.local else CATALOG.get(spec.model_id, Profile("code")).tier
        preference = preferred.index(spec.model_id) if spec.model_id in preferred else len(preferred)
        return (order.index(group), preference, ranks.get(spec.model_id, len(ranks)))

    return tuple(s.model_id for s in sorted(specs, key=rank))
