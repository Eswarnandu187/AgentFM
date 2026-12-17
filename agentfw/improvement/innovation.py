"""Innovation Engine: observations -> improvement proposals in the Idea Palette.

Lifecycle: proposed -> experimenting -> accepted | rejected. This module
only ever creates `proposed` ideas with the evidence that triggered them.
Nothing here modifies the framework: accepting an idea is a human decision,
validated by benchmarks and version control.
"""
from __future__ import annotations

import json
from collections import Counter

from ..contracts.common import new_id, utcnow
from ..infra.db import Database

STATUSES = ("proposed", "experimenting", "accepted", "rejected")


class InnovationEngine:
    def __init__(self, db: Database, project_id: str, code_index=None, max_workers: int = 1):
        self.db, self.project_id, self.code_index, self.max_workers = db, project_id, code_index, max_workers

    def add(self, title: str, body: str, category: str, evidence: dict, origin: str = "agent") -> str | None:
        iid = new_id("IDEA")
        cur = self.db.execute("INSERT OR IGNORE INTO ideas(id, project_id, origin, title, body, category, status, "
                              "evidence, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                              (iid, self.project_id, origin, title, body, category, "proposed",
                               json.dumps(evidence, default=str), utcnow().isoformat()))
        return iid if cur.rowcount else None

    def set_status(self, idea_id: str, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(status)
        self.db.execute("UPDATE ideas SET status=? WHERE id=?", (status, idea_id))

    def list(self, status: str | None = None) -> list[dict]:
        sql, p = "SELECT * FROM ideas WHERE project_id=?", [self.project_id]
        if status:
            sql += " AND status=?"; p.append(status)
        return [dict(r) for r in self.db.query(sql + " ORDER BY created_at", p)]

    def analyze(self, run_id: str) -> list[str]:
        new: list[str | None] = []
        # 1. repeated identical model requests
        dup = self.db.one("SELECT SUM(cached) hits, COUNT(DISTINCT cache_key) keys, COUNT(*) n FROM api_usage "
                          "WHERE run_id=?", (run_id,))
        repeats = self.db.query("SELECT cache_key, COUNT(*) n FROM api_usage WHERE run_id=? AND cached=0 AND ok=1 "
                                "GROUP BY cache_key HAVING n > 1", (run_id,))
        if (dup["hits"] or 0) > 0 or repeats:
            new.append(self.add("Reduce repeated API requests",
                                f"{dup['hits'] or 0} requests were served from cache/coalescing and {len(repeats)} "
                                "identical requests still reached a provider. Consider caching non-deterministic "
                                "requests per task, or sharing planner output across workers.",
                                "api_efficiency", {"cache_hits": dup["hits"], "uncached_repeats": len(repeats)}))
        # 2. repeated error signatures
        sigs: Counter = Counter()
        for r in self.db.query("SELECT body FROM tasks WHERE project_id=?", (self.project_id,)):
            for a in json.loads(r["body"])["attempts"]:
                if a["outcome"] == "failure" and a.get("error_signature"):
                    sigs[a["error_signature"]] += 1
        for sig, n in sigs.most_common(3):
            if n >= 2:
                new.append(self.add(f"Add a deterministic check for: {sig[:80]}",
                                    f"This error occurred {n} times across tasks. A lint rule, template or skill "
                                    "step could prevent it without an LLM call.", "memory_quality",
                                    {"signature": sig, "count": n}))
        # 3. independent tasks executed serially
        tasks = [json.loads(r["body"]) for r in self.db.query("SELECT body FROM tasks WHERE run_id=?", (run_id,))]
        roots = [t for t in tasks if not t["depends_on"]]
        if len(roots) >= 2 and self.max_workers == 1:
            new.append(self.add("Parallelize independent tasks",
                                f"{len(roots)} tasks have no mutual dependencies but max_workers=1.",
                                "execution_speed", {"tasks": [t["title"] for t in roots]}))
        # 4. a component dominating token spend
        comp = self.db.query("SELECT component, SUM(input_tokens+output_tokens) t FROM api_usage WHERE run_id=? "
                             "GROUP BY component ORDER BY t DESC", (run_id,))
        total = sum(r["t"] or 0 for r in comp)
        if comp and total and (comp[0]["t"] or 0) / total > 0.6 and len(comp) > 1:
            new.append(self.add(f"Reduce inference cost of the {comp[0]['component']} component",
                                f"It used {comp[0]['t']} of {total} tokens. Check whether a deterministic step, a "
                                "smaller local model or a tighter context packet gives equivalent results.",
                                "resource_usage", {"component": comp[0]["component"], "share": comp[0]["t"] / total}))
        # 5. possibly unused code
        if self.code_index:
            unused = self.code_index.unused_functions()
            if unused:
                new.append(self.add("Review possibly unused functions",
                                    "No call or test references these functions: " + ", ".join(unused[:10]),
                                    "code_quality", {"functions": unused[:50]}))
        return [i for i in new if i]
