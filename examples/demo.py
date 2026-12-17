"""End-to-end offline demo.

    python examples/demo.py [workspace_dir]

A scripted model plays the LLM; everything else is the real framework:
requirements -> plan -> worker writes buggy code -> evaluator runs the tests
and rejects it -> the error goes into the next context -> worker fixes it ->
evaluator verifies -> git checkpoint -> README task (depends on the first)
-> lessons stored in memory -> skill saved -> improvement ideas proposed.
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentfw.control.orchestrator import Orchestrator  # noqa: E402
from agentfw.contracts.memory import MemoryKind, MemoryQuery  # noqa: E402
from agentfw.demo import OBJECTIVE, demo_provider  # noqa: E402
from agentfw.infra.config import Config  # noqa: E402

SHOW = {"run_started", "task_created", "transition", "tool_call", "verification", "run_finished"}


def printer(ev: dict) -> None:
    if ev["action"] not in SHOW:
        return
    d = json.loads(ev["detail"]) if ev["detail"] and ev["detail"].startswith("{") else {}
    if ev["action"] == "transition":
        print(f"  [{ev['agent']:>12}] {d.get('title', '')[:32]:<32} {d['from']:>10} -> {d['to']:<18} {d['reason'][:70]}")
    elif ev["action"] == "tool_call":
        print(f"  [{ev['agent']:>12}] tool {d['tool']:<22} {ev['status']}")
    elif ev["action"] == "verification":
        print(f"  [{ev['agent']:>12}] verification: {ev['status']} - {d.get('summary', '')[:80]}")
    else:
        print(f"  [{ev['agent']:>12}] {ev['action']} {json.dumps(d)[:110]}")


def main(workspace: str | None = None) -> dict:
    ws = Path(workspace) if workspace else Path(tempfile.mkdtemp(prefix="agentfw-demo-"))
    print(f"Workspace: {ws}\nObjective: {OBJECTIVE}\n")
    orch = Orchestrator(Config.load(ws, network_probe=False, max_workers=2), providers=[demo_provider()],
                        on_event=printer)
    try:
        result = asyncio.run(orch.start_run(OBJECTIVE))
        print(f"\nRun {result['run_id']}: {result['status']}")
        for t in result["tasks"]:
            print(f"  - {t['title']}: {t['state']} after {t['attempts']} attempt(s)")
        m = result["metrics"]
        print("\nMetrics:")
        for k in ("success_rate", "attempts", "recovery_rate", "false_completion_rate", "model_calls",
                  "cache_hit_rate", "model_calls_per_success", "tool_calls", "tool_calls_denied"):
            print(f"  {k:<24} {m[k]}")
        print("\nLessons in memory:")
        for h in orch.memory.query(MemoryQuery(orch.project_id, kinds=(MemoryKind.ERROR_SOLUTION,), limit=3)):
            print(f"  - {h.record.content[:150]}")
        print(f"\nSkill saved: {result['skill_saved']}")
        print("Ideas proposed:")
        for i in orch.innovation.list():
            print(f"  - [{i['category']}] {i['title']}")
        print(f"\nImpact of changing divide(): {orch.code.impacted('divide')}")
        print(f"Files: {sorted(p.name for p in ws.iterdir() if not p.name.startswith('.'))}")
        return result
    finally:
        orch.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
