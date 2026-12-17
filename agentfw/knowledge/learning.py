"""Knowledge Gainer: Level 1 (knowledge) and Level 2 (behaviour) learning.

- Every failed-then-fixed task becomes an ERROR_SOLUTION memory (verified,
  because the evaluator passed the fix).
- Every failed approach becomes a FAILED_APPROACH memory (loop prevention
  across tasks).
- Agent-proposed memories are stored as AGENT_GENERATED, never as verified.
- A fully completed run becomes (a new version of) a skill.
"""
from __future__ import annotations

import json

from ..contracts.agent import AgentResult
from ..contracts.common import Provenance, TrustLevel
from ..contracts.memory import MemoryKind, MemoryRecord
from ..contracts.task import Task, TaskState, VerificationMethod
from .memory_store import SQLiteMemoryStore
from .skills import SkillLibrary


class KnowledgeGainer:
    def __init__(self, memory: SQLiteMemoryStore, skills: SkillLibrary | None, project_id: str):
        self.memory, self.skills, self.project_id = memory, skills, project_id

    def on_task_done(self, task: Task, result: AgentResult | None, run_id: str) -> list[str]:
        ids: list[str] = []
        success = next((a for a in reversed(task.attempts) if a.outcome == "success"), None)
        for a in task.attempts:
            if a.outcome != "failure":
                continue
            ids.append(self.memory.put(MemoryRecord(
                self.project_id, MemoryKind.FAILED_APPROACH,
                f"For '{task.title}', approach {a.approach!r} failed with: {a.error_signature}",
                Provenance(TrustLevel.VERIFIED, "evaluator", task.id, run_id),
                confidence=0.8, tags=("failed_approach", task.kind.value))))
            if success:
                ids.append(self.memory.put(MemoryRecord(
                    self.project_id, MemoryKind.ERROR_SOLUTION,
                    f"Error: {a.error_signature} | Failed: {a.approach} | Fix that passed verification: "
                    f"{success.approach}",
                    Provenance(TrustLevel.VERIFIED, "evaluator", task.id, run_id),
                    summary=f"{a.error_signature} -> {success.approach}",
                    confidence=0.85, tags=("error_solution", task.kind.value))))
        if result:
            for pm in result.proposed_memories:
                try:
                    kind = MemoryKind(pm.kind)
                except ValueError:
                    kind = MemoryKind.FACT
                ids.append(self.memory.put(MemoryRecord(
                    self.project_id, kind, pm.content,
                    Provenance(TrustLevel.AGENT_GENERATED, f"agent:{result.agent_id}", task.id, run_id),
                    confidence=0.6, tags=tuple(pm.tags))))
        return ids

    def on_task_failed(self, task: Task, run_id: str) -> list[str]:
        return [self.memory.put(MemoryRecord(
            self.project_id, MemoryKind.FAILED_APPROACH,
            f"Task '{task.title}' ended {task.state.value}; approach {a.approach!r} failed with: {a.error_signature}",
            Provenance(TrustLevel.VERIFIED, "orchestrator", task.id, run_id), confidence=0.7,
            tags=("failed_approach",))) for a in task.attempts if a.outcome == "failure"]

    def on_run_done(self, objective: str, tasks: list[Task], skill_used: str | None = None) -> str | None:
        if not self.skills:
            return None
        ok = bool(tasks) and all(t.state is TaskState.DONE for t in tasks)
        if skill_used:
            self.skills.record_use(skill_used, ok)
        if not ok:
            return None
        key_of = {t.id: f"t{i + 1}" for i, t in enumerate(tasks)}
        body = {"tasks": [{
            "key": key_of[t.id], "title": t.title, "kind": t.kind.value, "objective": t.objective,
            "files": t.files, "effort": t.effort,
            "depends_on": [key_of[d] for d in t.depends_on if d in key_of],
            "acceptance": [{"description": c.description, "method": c.method.value,
                            "check": json.loads(c.check_ref) if c.method is VerificationMethod.FILE_EQUALS else c.check_ref}
                           for c in t.acceptance]} for t in tasks],
            "attempts_needed": sum(len(t.attempts) for t in tasks)}
        name = " ".join(objective.split()[:8])
        return self.skills.save(name, objective, body)
