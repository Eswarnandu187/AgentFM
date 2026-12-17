"""Learning level 3: improve trainable components from verified experience.

Two parts, both built from what the framework already records:

1. ModelRouter: learns, per agent role, which model gets work verified. Every
   task outcome is evidence for the model that did the work; the router keeps a
   Beta(1 + verified, 1 + rejected) estimate per model and orders models by it.
   Models with too little evidence keep their default order, so new models still
   get tried. Nothing is fine-tuned: this is a statistical router.

2. export_dataset: writes verified trajectories (the exact prompt and reply of
   the worker attempt that passed independent verification, plus planner output
   of fully completed runs) as chat-format JSONL, ready for supervised
   fine-tuning of a model elsewhere. Rejected attempts are excluded.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..infra.db import Database


@dataclass
class ModelStats:
    model_id: str
    verified: int
    rejected: int

    @property
    def n(self) -> int:
        return self.verified + self.rejected

    @property
    def score(self) -> float:  # posterior mean of Beta(1 + verified, 1 + rejected)
        return (1 + self.verified) / (2 + self.n)


class ModelRouter:
    def __init__(self, db: Database, min_evidence: int = 3):
        self.db, self.min_evidence = db, min_evidence

    def stats(self, component: str = "worker") -> list[ModelStats]:
        """Attribute each attempt's outcome to the model that produced that attempt."""
        per: dict[str, ModelStats] = {}
        for row in self.db.query("SELECT body FROM tasks"):
            task = json.loads(row["body"])
            prev = None
            for a in task["attempts"]:
                end = a.get("at")
                sql = ("SELECT model_id, COUNT(*) n FROM api_usage WHERE task_id=? AND component=? AND ok=1 "
                       "AND cached=0 AND at<=?") + (" AND at>?" if prev else "") + " GROUP BY model_id ORDER BY n DESC"
                params = [task["id"], component, end] + ([prev] if prev else [])
                top = self.db.one(sql, params)
                prev = end
                if not top:
                    continue
                s = per.setdefault(top["model_id"], ModelStats(top["model_id"], 0, 0))
                if a["outcome"] == "success":
                    s.verified += 1
                else:
                    s.rejected += 1
        return sorted(per.values(), key=lambda s: -s.score)

    def choose(self, candidates: list[str], component: str = "worker") -> tuple[str, ...]:
        """Order `candidates`: proven models by score, models with little evidence keep default order."""
        known = {s.model_id: s for s in self.stats(component)}
        default_rank = {m: i for i, m in enumerate(candidates)}

        def key(m: str):
            s = known.get(m)
            if s and s.n >= self.min_evidence:
                return (-s.score, default_rank[m])
            return (-0.5, default_rank[m])  # uninformed prior: between good and bad models
        return tuple(sorted(candidates, key=key))


def export_dataset(db: Database, path: Path, include_planner: bool = True) -> dict:
    """Write verified trajectories as JSONL ({"messages": [...], "metadata": {...}}). Returns counts."""
    n_worker = n_planner = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as out:
        for row in db.query("SELECT body, run_id FROM tasks WHERE state='done'"):
            task = json.loads(row["body"])
            attempts = task["attempts"]
            win = next((i for i, a in enumerate(attempts) if a["outcome"] == "success"), None)
            if win is None:
                continue
            start = attempts[win - 1]["at"] if win > 0 else "0000"
            end = attempts[win]["at"]
            traces = db.query("SELECT * FROM model_traces WHERE task_id=? AND component='worker' AND at>? AND at<=? "
                              "AND finish_reason!='length' ORDER BY id", (task["id"], start, end))
            for t in traces:
                msgs = [{"role": "user" if m["role"] == "data" else m["role"], "content": m["content"]}
                        for m in json.loads(t["request"])]
                msgs.append({"role": "assistant", "content": t["response"]})
                out.write(json.dumps({"messages": msgs, "metadata": {
                    "kind": "worker", "task": task["title"], "model": t["model_id"], "run_id": row["run_id"],
                    "verified_by": "evaluator", "retries_before_success": win}}, ensure_ascii=False) + "\n")
                n_worker += 1
        if include_planner:
            for run in db.query("SELECT id FROM runs WHERE status='completed'"):
                for t in db.query("SELECT * FROM model_traces WHERE run_id=? AND component='planner' "
                                  "AND finish_reason!='length' ORDER BY id DESC LIMIT 1", (run["id"],)):
                    msgs = [{"role": "user" if m["role"] == "data" else m["role"], "content": m["content"]}
                            for m in json.loads(t["request"])]
                    msgs.append({"role": "assistant", "content": t["response"]})
                    out.write(json.dumps({"messages": msgs, "metadata": {
                        "kind": "planner", "model": t["model_id"], "run_id": run["id"],
                        "verified_by": "all tasks verified"}}, ensure_ascii=False) + "\n")
                    n_planner += 1
    return {"path": str(path), "worker_examples": n_worker, "planner_examples": n_planner,
            "exported_at": datetime.now().isoformat(timespec="seconds")}
