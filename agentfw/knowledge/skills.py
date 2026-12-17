"""Skill Library: validated, reusable workflows (not facts).

A skill body is a task template: {"inputs": [...], "tasks": [{title, kind,
objective, depends_on, acceptance}], "required_tools": [...], "verification": ...}.
The planner receives matching skills in its context and adapts them instead
of planning from scratch.
"""
from __future__ import annotations

import json

from ..contracts.common import new_id, utcnow
from ..infra.db import Database
from .memory_store import fts_query


class SkillLibrary:
    def __init__(self, db: Database):
        self.db = db

    def save(self, name: str, trigger: str, body: dict) -> str:
        prev = self.db.one("SELECT id, version FROM skills WHERE name=? ORDER BY version DESC LIMIT 1", (name,))
        if prev and json.loads(self.db.scalar("SELECT body FROM skills WHERE id=?", (prev["id"],))) == body:
            return prev["id"]
        sid, ver = new_id("SKILL"), (prev["version"] + 1 if prev else 1)
        with self.db.tx():
            self.db.execute("INSERT INTO skills(id, name, version, trigger, body, created_at) VALUES (?,?,?,?,?,?)",
                            (sid, name, ver, trigger, json.dumps(body), utcnow().isoformat()))
            self.db.execute("INSERT INTO skills_fts(skill_id, name, trigger) VALUES (?,?,?)", (sid, name, trigger))
        return sid

    def find(self, text: str, limit: int = 3) -> list[dict]:
        q = fts_query(text)
        if not q:
            return []
        rows = self.db.query("SELECT skill_id, bm25(skills_fts) AS s FROM skills_fts WHERE skills_fts MATCH ? "
                             "ORDER BY s LIMIT ?", (q, limit * 3))
        out, seen = [], set()
        for r in rows:
            s = dict(self.db.one("SELECT * FROM skills WHERE id=?", (r["skill_id"],)))
            if s["name"] in seen:
                continue
            seen.add(s["name"])
            s["body"] = json.loads(s["body"])
            s["success_rate"] = (s["successes"] / s["uses"]) if s["uses"] else None
            out.append(s)
        return out[:limit]

    def record_use(self, skill_id: str, success: bool) -> None:
        self.db.execute("UPDATE skills SET uses=uses+1, successes=successes+? WHERE id=?",
                        (1 if success else 0, skill_id))

    def all(self) -> list[dict]:
        return [dict(r) for r in self.db.query("SELECT id, name, version, uses, successes FROM skills")]
