"""Context Engine: decides what the model sees for one task step.

Memory stores information; this module selects and packs it into a token
budget. Allocations are per role and adapt: sections that need less than
their share give the leftover to sections that were truncated, in priority
order. Untrusted content is never mixed into instructions; it is rendered
as separate role="data" messages.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..contracts.agent import AgentContext, ContextSection
from ..contracts.common import TrustLevel, Usage
from ..contracts.memory import MemoryKind, MemoryQuery
from ..contracts.model import ChatMessage
from ..contracts.task import Task
from ..contracts.tool import Permission
from .memory_store import SQLiteMemoryStore, estimate_tokens
from .skills import SkillLibrary

# role -> ordered (section, weight). Order = priority for leftover budget.
ALLOCATIONS: dict[str, list[tuple[str, float]]] = {
    "requirements": [("objective", .30), ("project_knowledge", .25), ("environment", .20),
                     ("project_structure", .25)],
    "researcher": [("objective", .15), ("requirements", .15), ("environment", .10), ("source_code", .20),
                   ("project_structure", .10), ("project_knowledge", .15), ("untrusted_research", .15)],
    "planner": [("objective", .15), ("requirements", .15), ("findings", .20), ("skills", .10),
                ("environment", .10), ("project_knowledge", .10), ("previous_errors", .05),
                ("project_structure", .15)],
    "worker": [("objective", .15), ("source_code", .25), ("previous_errors", .15), ("tool_results", .10),
               ("project_knowledge", .10), ("project_structure", .05), ("untrusted_research", .05),
               ("requirements", .05), ("findings", .10)],
    "evaluator": [("objective", .20), ("requirements", .20), ("source_code", .25), ("tool_results", .15),
                  ("findings", .10), ("environment", .10)],
    "supervisor": [("objective", .20), ("requirements", .25), ("environment", .10),
                   ("findings", .15), ("tool_results", .30)],
}


@dataclass
class ContextInputs:
    """Run-level material the orchestrator already has."""
    requirements: str = ""
    environment: str = ""
    project_structure: str = ""
    tool_results: str = ""
    findings: str = ""


class ContextEngine:
    def __init__(self, memory: SQLiteMemoryStore | None, skills: SkillLibrary | None,
                 code_search: Callable[[str, int], str] | None, project_id: str, token_budget: int = 6000):
        self.memory, self.skills, self.code_search = memory, skills, code_search
        self.project_id, self.token_budget = project_id, token_budget

    # -- section builders -------------------------------------------------------
    def _objective(self, task: Task) -> str:
        crit = "\n".join(f"- [{c.method.value}] {c.description}" + (f" (check: {c.check_ref})" if c.check_ref else "")
                         for c in task.acceptance)
        return f"Task: {task.title}\nKind: {task.kind.value}\nObjective: {task.objective}\nAcceptance criteria:\n{crit}"

    def _knowledge(self, task: Task) -> tuple[str, list[str]]:
        if not self.memory:
            return "", []
        hits = self.memory.query(MemoryQuery(
            project_id=self.project_id, text=f"{task.title} {task.objective}",
            kinds=(MemoryKind.FACT, MemoryKind.DECISION, MemoryKind.PREFERENCE, MemoryKind.OBSERVATION),
            limit=8))
        return "\n".join(f"- ({h.record.kind.value}, conf {h.record.confidence:.1f}) {h.record.summary or h.record.content}"
                         for h in hits), [h.record.id for h in hits]

    def _errors(self, task: Task) -> tuple[str, list[str]]:
        lines, ids = [], []
        failed = [a for a in task.attempts if a.outcome == "failure"]
        for a in failed[-4:]:
            lines.append(f"- Previous attempt FAILED. Approach: {a.approach!r}. Error: {a.error_signature}")
        if failed:
            lines.append("Do not repeat a failed approach; change strategy.")
        if self.memory:
            sigs = " ".join(a.error_signature for a in failed) or task.objective
            for h in self.memory.query(MemoryQuery(project_id=self.project_id, text=sigs,
                                                   kinds=(MemoryKind.ERROR_SOLUTION,), limit=4)):
                lines.append(f"- Known fix from past work: {h.record.content}")
                ids.append(h.record.id)
        return "\n".join(lines), ids

    def _skills(self, task: Task) -> tuple[str, list[str]]:
        if not self.skills:
            return "", []
        found = self.skills.find(f"{task.title} {task.objective}")
        import json as _json
        return "\n".join(f"- Skill {s['name']} v{s['version']} (success {s['success_rate']}): "
                         f"{_json.dumps(s['body'])}" for s in found), [s["id"] for s in found]

    def _untrusted(self, task: Task) -> tuple[str, list[str]]:
        if not self.memory:
            return "", []
        hits = self.memory.query(MemoryQuery(project_id=self.project_id, text=task.objective,
                                             include_untrusted=True, limit=4))
        hits = [h for h in hits if h.record.provenance.trust is TrustLevel.EXTERNAL_UNTRUSTED]
        return "\n\n".join(f"[source: {h.record.provenance.source_ref}]\n{h.record.content}" for h in hits), \
            [h.record.id for h in hits]

    # -- packing ----------------------------------------------------------------
    def build(self, task: Task, role: str, inputs: ContextInputs, *, run_id: str,
              allowed_tools: tuple[str, ...] = (), permissions: frozenset[Permission] = frozenset(),
              budget_scale: float = 1.0) -> AgentContext:
        budget = int(self.token_budget * budget_scale)
        raw: dict[str, tuple[str, list[str]]] = {}
        for name, _ in ALLOCATIONS[role]:
            if name == "objective":
                raw[name] = (self._objective(task), [task.id])
            elif name == "requirements":
                raw[name] = (inputs.requirements, [])
            elif name == "findings":
                raw[name] = (inputs.findings, [])
            elif name == "environment":
                raw[name] = (inputs.environment, [])
            elif name == "project_structure":
                raw[name] = (inputs.project_structure, [])
            elif name == "tool_results":
                raw[name] = (inputs.tool_results, [])
            elif name == "project_knowledge":
                raw[name] = self._knowledge(task)
            elif name == "previous_errors":
                raw[name] = self._errors(task)
            elif name == "skills":
                raw[name] = self._skills(task)
            elif name == "source_code":
                raw[name] = (self.code_search(f"{task.title} {task.objective}", budget * 4)
                             if self.code_search else "", [])
            elif name == "untrusted_research":
                raw[name] = self._untrusted(task)
        need = {n: estimate_tokens(t) if t else 0 for n, (t, _) in raw.items()}
        give = {n: min(need[n], int(w * budget)) for n, w in ALLOCATIONS[role]}
        leftover = budget - sum(give.values())
        for n, _ in ALLOCATIONS[role]:  # redistribute in priority order
            if leftover <= 0:
                break
            extra = min(leftover, need[n] - give[n])
            give[n] += extra
            leftover -= extra
        sections = []
        for n, _ in ALLOCATIONS[role]:
            text, ids = raw[n]
            if not text or give[n] <= 0:
                continue
            if need[n] > give[n]:
                text = text[: give[n] * 4 - 20] + "\n…[truncated]"
            sections.append(ContextSection(n, text, tuple(ids), min(need[n], give[n]),
                                           untrusted=(n in ("untrusted_research", "findings", "tool_results"))))
        return AgentContext(task.id, run_id, tuple(sections), budget, allowed_tools, permissions,
                            Usage(model_calls=max(0, task.budget.max_model_calls - task.usage.model_calls)))


def render(ctx: AgentContext) -> list[ChatMessage]:
    trusted = "\n\n".join(f"## {s.name.replace('_', ' ').title()}\n{s.content}"
                          for s in ctx.sections if not s.untrusted)
    msgs = [ChatMessage("user", trusted, TrustLevel.SYSTEM)]
    for s in ctx.sections:
        if s.untrusted:
            msgs.append(ChatMessage("data", s.content, TrustLevel.EXTERNAL_UNTRUSTED, name=s.name))
    return msgs
