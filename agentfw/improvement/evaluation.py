"""Evaluation of the agent itself: run metrics and ablation experiments."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Callable

from ..contracts.common import new_id, utcnow
from ..infra.db import Database


def run_metrics(db: Database, run_id: str) -> dict:
    states = {r["state"]: r["n"] for r in db.query(
        "SELECT state, COUNT(*) n FROM tasks WHERE run_id=? GROUP BY state", (run_id,))}
    bodies = [json.loads(r["body"]) for r in db.query("SELECT body FROM tasks WHERE run_id=?", (run_id,))]
    total = sum(states.values())
    done = states.get("done", 0)
    with_fail = [b for b in bodies if any(a["outcome"] == "failure" for a in b["attempts"])]
    recovered = [b for b in with_fail if b["state"] == "done"]
    verif = db.query("SELECT status FROM events WHERE run_id=? AND action='verification'", (run_id,))
    false_comp = sum(1 for v in verif if v["status"] != "ok")
    u = db.one("SELECT SUM(CASE WHEN cached=0 AND ok=1 THEN 1 ELSE 0 END) calls, SUM(cached) hits, "
               "SUM(CASE WHEN ok=0 THEN 1 ELSE 0 END) errors, SUM(input_tokens) tin, SUM(output_tokens) tout "
               "FROM api_usage WHERE run_id=?", (run_id,))
    calls, hits = u["calls"] or 0, u["hits"] or 0
    tc = db.one("SELECT COUNT(*) n, SUM(CASE WHEN decision='deny' THEN 1 ELSE 0 END) denied, "
                "SUM(CASE WHEN decision='pending' THEN 1 ELSE 0 END) pending FROM tool_calls WHERE run_id=?", (run_id,))
    run = db.one("SELECT created_at, finished_at FROM runs WHERE id=?", (run_id,))
    by_comp = {r["component"]: r["tokens"] for r in db.query(
        "SELECT component, SUM(input_tokens+output_tokens) tokens FROM api_usage WHERE run_id=? GROUP BY component",
        (run_id,))}
    return {
        "tasks_total": total, "tasks_done": done, "task_states": states,
        "success_rate": round(done / total, 3) if total else 0.0,
        "attempts": sum(len(b["attempts"]) for b in bodies),
        "recovery_rate": round(len(recovered) / len(with_fail), 3) if with_fail else None,
        "false_completion_rate": round(false_comp / len(verif), 3) if verif else None,
        "model_calls": calls, "cache_hits": hits,
        "cache_hit_rate": round(hits / (calls + hits), 3) if calls + hits else None,
        "model_errors": u["errors"] or 0,
        "model_calls_per_success": round(calls / done, 2) if done else None,
        "tokens_in": u["tin"] or 0, "tokens_out": u["tout"] or 0, "tokens_by_component": by_comp,
        "tool_calls": tc["n"] or 0, "tool_calls_denied": tc["denied"] or 0, "tool_calls_pending": tc["pending"] or 0,
        "started": run["created_at"] if run else None, "finished": run["finished_at"] if run else None,
    }


def run_ablation(objectives: list[str], configs: dict[str, dict], provider_factory: Callable[[], list],
                 base_dir: Path, setup_workspace: Callable[[Path], None] | None = None) -> dict:
    """Run every objective under every config in fresh workspaces; same tasks, models, budgets.

    configs: {"baseline": {"use_memory": False, "use_skills": False, "use_codeintel": False}, "full": {}}
    Results are stored in <base_dir>/evaluation.db (evaluation_runs).
    """
    from ..control.orchestrator import Orchestrator
    from ..infra.config import Config

    results: dict[str, dict] = {}
    for name, overrides in configs.items():
        per = []
        for i, obj in enumerate(objectives):
            ws = base_dir / name / f"task{i}"
            ws.mkdir(parents=True, exist_ok=True)
            if setup_workspace:
                setup_workspace(ws)
            orch = Orchestrator(Config.load(ws, network_probe=False, **overrides), providers=provider_factory())
            try:
                per.append(asyncio.run(orch.start_run(obj))["metrics"])
            finally:
                orch.close()
        agg = {k: round(sum((m.get(k) or 0) for m in per) / len(per), 3) for k in
               ("success_rate", "model_calls", "cache_hit_rate", "attempts", "tokens_in", "tokens_out")}
        results[name] = {"overrides": overrides, "mean": agg, "runs": per}
    db = Database(base_dir / "evaluation.db")
    eid = new_id("EVAL")
    db.execute("INSERT INTO evaluation_runs(id, name, config, metrics, at) VALUES (?,?,?,?,?)",
               (eid, "ablation", json.dumps(configs), json.dumps(results, default=str), utcnow().isoformat()))
    db.close()
    return {"id": eid, "results": results}
