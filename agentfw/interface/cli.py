"""Command-line interface.

    python -m agentfw run "objective" -w ./myproject --provider nim
    python -m agentfw status [RUN_ID] -w ./myproject
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from ..execution.tools import ApprovalRequest
from ..infra.config import Config


def console_approver(req: ApprovalRequest) -> bool | None:
    if not sys.stdin.isatty():
        return None  # park the task; approve later with `approve`
    print(f"\n*** Approval needed: {req.tool} wants {', '.join(req.permissions)}")
    print(f"    args: {json.dumps(req.args)[:400]}")
    ans = input("    Allow? [y/N/later] ").strip().lower()
    return True if ans == "y" else None if ans == "later" else False


def live(ev: dict) -> None:
    if ev["action"] == "model_call":
        print(f"[{ev['agent']}] {ev['model']} ({ev['status']})")
    if ev["action"] in ("transition", "verification", "run_finished", "task_created", "research",
                        "plan_review", "plan_invalid", "supervision", "build_batch", "integration_check"):
        d = json.loads(ev["detail"]) if ev["detail"] and ev["detail"].startswith("{") else {}
        if ev["action"] == "transition":
            print(f"[{ev['agent']}] {d.get('title', '')}: {d['from']} -> {d['to']} ({d['reason'][:80]})")
        else:
            print(f"[{ev['agent']}] {ev['action']}: {json.dumps(d)[:140]}")


def _orch(args, approver=None, on_event=None):
    from ..control.orchestrator import Orchestrator
    cfg = Config.load(args.workspace, provider=getattr(args, "provider", None), model=getattr(args, "model", None),
                      max_workers=getattr(args, "workers", None), sandbox=getattr(args, "sandbox", None))
    providers = None
    if args.command in ("status", "events", "approvals", "approve", "deny", "ideas", "stats", "index", "impact",
                        "env", "runs", "tools", "serve", "mcp", "learn"):
        providers = []  # these commands never call a model
    return Orchestrator(cfg, providers=providers, approver=approver, on_event=on_event)


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    from pathlib import Path
    from ..infra.config import load_dotenv
    # .env next to the agentfw package, then in the current folder; shell variables win.
    load_dotenv(Path(__file__).resolve().parents[2] / ".env", Path.cwd() / ".env")
    ap = argparse.ArgumentParser(prog="agentfw", description="Autonomous coding agent framework")
    ap.add_argument("-w", "--workspace", default=".", help="project folder the agent works in")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="start a run for an objective")
    r.add_argument("objective")
    for p in (r, sub.add_parser("resume", help="resume an interrupted or parked run")):
        p.add_argument("--provider", choices=["auto", "nim", "ollama", "demo"])
        p.add_argument("--model")
        p.add_argument("--workers", type=int)
        p.add_argument("--sandbox", choices=["local", "docker"])
    sub.choices["resume"].add_argument("run_id")
    sub.add_parser("runs", help="list runs")
    s = sub.add_parser("status", help="run status"); s.add_argument("run_id", nargs="?")
    e = sub.add_parser("events", help="event log of a run"); e.add_argument("run_id"); e.add_argument("--limit", type=int, default=200)
    st = sub.add_parser("stats", help="evaluation metrics of a run"); st.add_argument("run_id")
    sub.add_parser("approvals", help="pending approvals")
    for name in ("approve", "deny"):
        sub.add_parser(name).add_argument("approval_id")
    i = sub.add_parser("ideas", help="Idea Palette"); i.add_argument("add", nargs="?"); i.add_argument("text", nargs="?")
    sub.add_parser("env", help="environment scan (no LLM)")
    sub.add_parser("index", help="index the codebase graph")
    sub.add_parser("tools", help="registered tools")
    im = sub.add_parser("impact", help="what may break if SYMBOL changes"); im.add_argument("symbol")
    sub.add_parser("mcp", help="serve the tools to MCP clients over stdio")
    lr = sub.add_parser("learn", help="learned model routing stats; export fine-tuning data")
    lr.add_argument("--export", metavar="FILE.jsonl")
    sub.add_parser("models", help="models NVIDIA NIM serves now, and which ones agentfw will use")
    sv = sub.add_parser("serve", help="web UI and JSON API on 127.0.0.1"); sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    sv.add_argument("--projects", action="store_true", help="serve child project folders and enable project creation")
    args = ap.parse_args(argv)

    if args.command == "serve":
        from .api import serve
        serve(args.workspace, args.port, open_browser=not args.no_browser, projects=args.projects)
        return 0

    if args.command in ("run", "resume"):
        try:
            orch = _orch(args, console_approver, live)
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        try:
            res = asyncio.run(orch.start_run(args.objective) if args.command == "run" else orch.resume(args.run_id))
            print(f"\nRun {res['run_id']}: {res['status']}" + (f" ({res['reason']})" if res.get("reason") else ""))
            _print({"tasks": res["tasks"], "metrics": res["metrics"]})
            if res["status"] == "awaiting_approval":
                print("Pending approvals:"); _print(orch.pending_approvals())
                print(f"Approve with: python -m agentfw -w {args.workspace} approve <id>, then resume {res['run_id']}")
            return 0 if res["status"] == "completed" else 2
        finally:
            orch.close()

    if args.command == "models":
        from ..models.catalog import CATALOG, NIM_PREFERRED
        from ..models.providers import nim_catalogue
        catalogue = nim_catalogue()
        if catalogue is None:
            print("NIM discovery unavailable. Showing the bundled snapshot.")
        print("Routing tiers and specialist endpoints (excluded from agent chat)")
        for m, profile in CATALOG.items():
            status = "unknown" if catalogue is None else "listed" if m in catalogue else "absent"
            print(f"  {status:<8} {profile.tier:<12} {m} {'(specialist)' if m not in NIM_PREFERRED else ''}")
        if catalogue is None:
            return 0
        print(f"\nAll {len(catalogue)} models NIM serves:")
        for m in catalogue:
            print(f"  {m}")
        return 0

    orch = _orch(args)
    try:
        c = args.command
        if c == "runs":
            _print(orch.runs())
        elif c == "status":
            rid = args.run_id or (orch.runs()[0]["id"] if orch.runs() else None)
            _print(orch.status(rid) if rid else {"runs": []})
        elif c == "events":
            for ev in orch.events.for_run(args.run_id, args.limit):
                print(f"{ev['at'][11:19]} {ev['agent']:>12} {ev['action']:<14} {ev['status']:<12} {(ev['detail'] or '')[:120]}")
        elif c == "stats":
            from ..improvement.evaluation import run_metrics
            _print(run_metrics(orch.db, args.run_id))
        elif c == "approvals":
            _print(orch.pending_approvals())
        elif c in ("approve", "deny"):
            ok = orch.executor.decide(args.approval_id, c == "approve")
            print("recorded" if ok else "no pending approval with that id")
        elif c == "ideas":
            if args.add == "add" and args.text:
                print(orch.innovation.add(args.text, "", "user", {}, origin="user") or "already exists")
            else:
                _print(orch.innovation.list())
        elif c == "env":
            from ..capabilities.environment import summarize
            env = orch.scan_environment()
            print(summarize(env)); _print({k: v for k, v in env.items() if k != "python_packages"})
        elif c == "index":
            changed = orch.code.refresh() if orch.code else []
            _print({"changed": changed, **orch.graph.stats(orch.project_id),
                    "possibly_unused": orch.code.unused_functions() if orch.code else []})
        elif c == "impact":
            orch.code.refresh()
            _print(orch.code.impacted(args.symbol))
        elif c == "tools":
            _print([{"ref": t.ref, "status": t.status.value, "permissions": sorted(p.value for p in t.permissions),
                     "side_effect": t.side_effect.value} for t in orch.registry.list()])
        elif c == "mcp":
            from .mcp_server import MCPServer
            MCPServer(orch).serve()
        elif c == "learn":
            from pathlib import Path
            from ..improvement.router import export_dataset
            for comp in ("worker", "evaluator", "planner"):
                for st in orch.router.stats(comp):
                    print(f"{comp:<10} {st.model_id:<45} verified {st.verified:>3}  rejected {st.rejected:>3}  "
                          f"score {st.score:.2f}")
            if args.export:
                _print(export_dataset(orch.db, Path(args.export)))
        return 0
    finally:
        orch.close()


if __name__ == "__main__":
    sys.exit(main())
