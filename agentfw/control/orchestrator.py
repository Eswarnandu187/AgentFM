"""Control layer: composition root, scheduler and task lifecycle.

Every state change goes through contracts.task.transition() and is
persisted (task row + transition row) in one transaction, so a crash at any
point resumes from the database: RUNNING/VERIFYING tasks are re-queued and
external side effects are protected by idempotency keys in the executor.
"""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
import hashlib
import json
import time

from ..capabilities import environment
from ..capabilities.codeintel import CodeIndexer
from ..capabilities.research import ResearchEngine
from ..contracts.agent import AgentMessage, AgentResult, MessageType, ResultStatus
from ..contracts.common import Evidence, new_id, utcnow
from ..contracts.model import ContextOverflow, InvalidResponse, ModelError, ModelUnavailable, RateLimited
from ..contracts.task import (TERMINAL, TRANSITIONS, AcceptanceCriterion, Attempt, IllegalTransition, Task, TaskKind,
                              TaskState, VerificationMethod, find_cycle, transition)
from ..execution.staging import batch, build_copy, output_path
from ..execution.checkpoints import CheckpointManager
from ..execution.sandbox import DockerSandbox, LocalSandbox
from ..execution.tools import Approver, SQLiteToolRegistry, ToolExecutor, ToolFactory
from ..improvement.evaluation import run_metrics
from ..improvement.innovation import InnovationEngine
from ..infra.config import Config
from ..infra.db import Database
from ..infra.events import EventLog
from ..infra.serde import dumps, task_from_dict
from ..intelligence.agents import (VALID_KINDS, VALID_METHODS, EvaluatorAgent, PlannerAgent, RequirementsAgent,
                                   ResearcherAgent, SupervisorAgent,
                                   WorkerAgent)
from ..knowledge.context import ContextEngine, ContextInputs
from ..knowledge.graph_store import GraphStore
from ..knowledge.learning import KnowledgeGainer
from ..knowledge.memory_store import SQLiteMemoryStore
from ..knowledge.skills import SkillLibrary
from ..models.gateway import ModelGateway
from ..models.quota import SHARED_NIM
from ..models import providers as prov
from ..models.catalog import SHARED_MODELS, canonical_model

S = TaskState


def providers_from_config(cfg: Config) -> list:
    if cfg.provider == "nim":
        if not prov.nim_configured(cfg.model):
            shared = not cfg.model or canonical_model(cfg.model) in SHARED_MODELS
            keys = "MINMAX_API_KEY or NVIDIA_API_KEY" if shared else "NVIDIA_API_KEY"
            raise RuntimeError(f"Set {keys} in the framework .env file or shell before starting NIM.")
        return [prov.nvidia_nim(cfg.model, rpm=cfg.nim_rpm)]
    if cfg.provider == "ollama":
        return [prov.ollama(cfg.model) if cfg.model else prov.ollama()]
    if cfg.provider == "auto":
        chain = []
        local = environment.ollama_models() or []
        local = [m for m in local if not any(t in m.lower() for t in ("embed", "rerank", "cloud"))]
        if prov.nim_configured(cfg.model) and cfg.model not in local:
            chain.append(prov.nvidia_nim(cfg.model, rpm=cfg.nim_rpm))
        if local and (not cfg.model or cfg.model in local or not chain):
            chain.append(prov.ollama(cfg.model or next((m for m in local if "coder" in m), local[0])))
        if chain:
            return chain
    if cfg.provider == "demo":
        from ..demo import demo_provider
        return [demo_provider()]
    raise RuntimeError("No model provider available: set MINMAX_API_KEY or NVIDIA_API_KEY, start Ollama, or use --provider demo.")


class Orchestrator:
    def __init__(self, cfg: Config, providers: list | None = None, approver: Approver | None = None,
                 on_event=None):
        self.cfg = cfg
        if providers is None:
            providers = providers_from_config(cfg)
        self.db = Database(cfg.db_path)
        self.events = EventLog(self.db)
        if on_event:
            self.events.subscribe(on_event)
        self.project_id = self._ensure_project()
        # knowledge
        self.memory = SQLiteMemoryStore(self.db, self._vector_index())
        self.graph = GraphStore(self.db)
        self.skills = SkillLibrary(self.db)
        # capabilities
        self.code = CodeIndexer(self.db, self.graph, self.project_id, cfg.workspace) if cfg.use_codeintel else None
        self.research = ResearchEngine(self.db, self.memory, self.project_id, cfg.research_allowed_domains,
                                       cfg.research_max_bytes)
        # execution
        if cfg.sandbox == "docker":
            from ..execution.sandbox import docker_status
            ok, detail = docker_status()
            if not ok:
                raise RuntimeError(f"--sandbox docker: {detail}")
            DockerSandbox(cfg.workspace, cfg.docker_image).ensure_image()
        self.sandbox = (DockerSandbox(cfg.workspace, cfg.docker_image) if cfg.sandbox == "docker"
                        else LocalSandbox(cfg.workspace))
        self.registry = SQLiteToolRegistry(self.db)
        code_search = self.code.search if self.code else None
        self.executor = ToolExecutor(self.db, self.registry, self.events, cfg.workspace, self.sandbox,
                                     approver=approver, code_search=code_search, research=self.research,
                                     command_timeout_s=cfg.command_timeout_s)
        self.tool_factory = ToolFactory(self.registry, self.sandbox, cfg.workspace, cfg.state_dir)
        self.checkpoints = CheckpointManager(self.db, cfg.workspace, cfg.git_checkpoints)
        # models
        self.gateway = ModelGateway(self.db, providers,
                                    self.events, record_traces=cfg.record_traces, nim_concurrency=cfg.nim_concurrency,
                                    nim_budget=SHARED_NIM)
        # knowledge engines
        self.context = ContextEngine(self.memory if cfg.use_memory else None,
                                     self.skills if cfg.use_skills else None, code_search, self.project_id,
                                     cfg.token_budget)
        self.gainer = KnowledgeGainer(self.memory, self.skills if cfg.use_skills else None, self.project_id)
        self.innovation = InnovationEngine(self.db, self.project_id, self.code, cfg.max_workers)
        # agents
        self.requirements_agent = RequirementsAgent("requirements", self.gateway)
        self.researcher = ResearcherAgent(self.gateway, self.executor, self.research, cfg.research_sources)
        self.supervisor = SupervisorAgent("supervisor", self.gateway)
        self.planner = PlannerAgent("planner", self.gateway)
        self.workers = [WorkerAgent(f"worker-{i + 1}", self.gateway, self.executor, cfg.worker_max_rounds)
                        for i in range(max(1, cfg.max_workers))]
        self.evaluator = EvaluatorAgent("evaluator", self.gateway, self.executor, self.code)
        from ..improvement.router import ModelRouter
        self.router = ModelRouter(self.db)
        # scheduler state (in-memory; derived from DB on resume)
        self._capacity_until: dict[str, float] = {}
        self._capacity_waits: dict[str, int] = {}
        self._scale: dict[str, float] = {}
        self._rr = 0
        self._env_text = ""
        self._requirements_text = ""
        self._findings = self._guidance = ""

    def _vector_index(self):
        from ..knowledge.vectors import VectorIndex, make_embedder
        kind = self.cfg.embedder
        if kind == "off":
            return None
        if kind == "auto":
            kind = "hash"
        return VectorIndex(self.db, make_embedder(kind, self.cfg.nim_rpm, self.cfg.nim_concurrency))

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------ setup
    def _ensure_project(self) -> str:
        pid = "PRJ_" + hashlib.sha256(str(self.cfg.workspace).lower().encode()).hexdigest()[:10]
        self.db.execute("INSERT OR IGNORE INTO projects(id, name, workspace, created_at) VALUES (?,?,?,?)",
                        (pid, self.cfg.project_name, str(self.cfg.workspace), utcnow().isoformat()))
        return pid

    def scan_environment(self) -> dict:
        env = environment.scan(self.cfg.workspace, self.cfg.network_probe)
        self.db.execute("INSERT OR REPLACE INTO environment(project_id, snapshot, at) VALUES (?,?,?)",
                        (self.project_id, json.dumps(env), utcnow().isoformat()))
        self._env_text = environment.summarize(env)
        return env

    def _structure(self) -> str:
        if self.code:
            return self.code.structure()
        return "\n".join(sorted(p.relative_to(self.cfg.workspace).as_posix() for p in self.cfg.workspace.rglob("*")
                                if p.is_file() and ".agentfw" not in p.parts and ".git" not in p.parts)[:200])

    def _inputs(self, tool_results: str = "") -> ContextInputs:
        return ContextInputs(self._requirements_text, self._env_text, self._structure(), tool_results, self._findings)

    # ------------------------------------------------------------------ persistence
    def _save(self, task: Task, run_id: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO tasks(id, project_id, run_id, parent_id, state, priority, body, "
                        "updated_at) VALUES (?,?,?,?,?,?,?,?)",
                        (task.id, task.project_id, run_id, task.parent_id, task.state.value, task.priority,
                         dumps(task), utcnow().isoformat()))

    def _load(self, task_id: str) -> Task:
        return task_from_dict(json.loads(self.db.scalar("SELECT body FROM tasks WHERE id=?", (task_id,))))

    def tasks(self, run_id: str) -> list[Task]:
        return [task_from_dict(json.loads(r["body"])) for r in
                self.db.query("SELECT body FROM tasks WHERE run_id=? ORDER BY rowid", (run_id,))]

    def _move(self, task: Task, to: TaskState, reason: str, actor: str, run_id: str,
              evidence: list[Evidence] | None = None) -> None:
        ev = transition(task, to, reason, actor, evidence)
        with self.db.tx():
            self._save(task, run_id)
            self.db.execute("INSERT INTO task_transitions(id, task_id, from_state, to_state, reason, actor, at) "
                            "VALUES (?,?,?,?,?,?,?)", (ev.id, task.id, ev.from_state.value, ev.to_state.value,
                                                       reason[:1000], actor, ev.at.isoformat()))
        self.events.emit("transition", run_id=run_id, task_id=task.id, agent=actor,
                         detail={"from": ev.from_state.value, "to": to.value, "reason": reason[:300],
                                 "title": task.title})

    # ------------------------------------------------------------------ planning
    def _pseudo_task(self, title: str, objective: str, kind: TaskKind) -> Task:
        return Task(self.project_id, title, objective, kind, [])

    def queue_run(self, objective: str, config: Config) -> str:
        run_id = new_id("RUN")
        self.db.execute("INSERT INTO runs(id, project_id, objective, status, config, created_at) VALUES (?,?,?,?,?,?)",
                        (run_id, self.project_id, objective, "queued", json.dumps(config.as_dict()),
                         utcnow().isoformat()))
        return run_id

    async def start_run(self, objective: str, *, queued_id: str | None = None) -> dict:
        self._findings = self._guidance = self.supervisor.pinned = ""
        run_id = queued_id or self.queue_run(objective, self.cfg)
        if not self.db.execute("UPDATE runs SET status='planning' WHERE id=? AND status='queued' AND objective=?",
                               (run_id, objective)).rowcount:
            raise ValueError("This run is not queued")
        self.events.emit("run_started", run_id=run_id, detail={"objective": objective})
        self.scan_environment()
        if self.code:
            changed = self.code.refresh()
            self.events.emit("code_indexed", run_id=run_id, detail={"changed": len(changed), **self.graph.stats(self.project_id)})
        try:
            # requirements
            rt = self._pseudo_task("Clarify requirements", objective, TaskKind.REQUIREMENTS)
            ctx = self.context.build(rt, "requirements", self._inputs(), run_id=run_id)
            res = await self.requirements_agent.handle(self._msg(run_id, rt.id, "requirements"), ctx)
            self._log_result(run_id, res, "requirements")
            self._requirements_text = "\n".join(f"- {r}" for r in res.outputs.get("requirements", []))
            self.db.execute("INSERT INTO requirements(id, run_id, body, created_at) VALUES (?,?,?,?)",
                            (new_id("REQ"), run_id, json.dumps(res.outputs), utcnow().isoformat()))
            self.gainer.on_task_done(rt, res, run_id)
            self.db.execute("INSERT INTO coordination(run_id) VALUES (?)", (run_id,))
            err = await self._plan(run_id, objective, res.outputs)
            if err:
                return self._finish(run_id, objective, "failed", err)
        except ModelError as e:
            return self._finish(run_id, objective, "failed",
                                f"model provider error during planning: {type(e).__name__}: {e}")
        self._skill_used = None
        found = self.skills.find(objective, 1) if self.cfg.use_skills else []
        if found:
            self._skill_used = found[0]["id"]
        self.db.execute("UPDATE runs SET status='running' WHERE id=?", (run_id,))
        self._apply_routes(run_id)
        return await self._execute(run_id, objective)

    async def _plan(self, run_id: str, objective: str, requirements: dict) -> str:
        feedback, previous = "", ""
        question = requirements.get("questions", [])
        for attempt in range(self.cfg.plan_attempts):
            if attempt == 0 or question:
                topic = self._pseudo_task("Investigate alternatives", objective, TaskKind.RESEARCH)
                ctx = self.context.build(topic, "researcher", self._inputs(), run_id=run_id)
                msg = self._msg(run_id, topic.id, "researcher", {"questions": question, "feedback": feedback})
                research = await self.researcher.handle(msg, ctx)
                self._log_result(run_id, research, "research")
                reports = json.loads(self._findings or "[]")
                self._findings = json.dumps([research.outputs, *reports[:2]])
                self.db.execute("UPDATE coordination SET research=? WHERE run_id=?", (self._findings, run_id))
            question = ""
            pt = self._pseudo_task("Plan the work", objective, TaskKind.PLAN)
            ctx = self.context.build(pt, "planner", self._inputs(), run_id=run_id)
            payload = {"workers": self.cfg.max_workers, "replan_reason": feedback, "previous": previous}
            plan = await self.planner.handle(self._msg(run_id, pt.id, "planner", payload), ctx)
            self._log_result(run_id, plan, "plan")
            previous = json.dumps(plan.outputs)[:12000]
            try:
                tasks = self._validate(plan.outputs.get("tasks"))
            except (ValueError, TypeError, OverflowError, OSError) as e:
                feedback = str(e)
                self.events.emit("plan_invalid", run_id=run_id, status="failed", detail={"reason": feedback})
                continue
            ctx = self.context.build(pt, "evaluator", self._inputs(), run_id=run_id)
            verdict = await self.evaluator.review_plan(self._msg(run_id, pt.id, "evaluator",
                                                                 {"plan": plan.outputs}), ctx)
            self._log_result(run_id, verdict, "plan_review")
            if verdict.status is not ResultStatus.COMPLETED:
                feedback, question = verdict.summary, verdict.outputs.get("question")
                continue
            with self.db.tx():
                self.db.execute("UPDATE coordination SET plan=? WHERE run_id=?", (json.dumps(plan.outputs), run_id))
                for t in tasks:
                    self._save(t, run_id)
                    self.events.emit("task_created", run_id=run_id, task_id=t.id, agent="planner",
                                     detail={"title": t.title, "depends_on": t.depends_on, "files": t.files,
                                             "effort": t.effort, "checks": [c.check_ref for c in t.acceptance]})
            return ""
        return f"plan rejected after {self.cfg.plan_attempts} attempts: {feedback}"

    def _validate(self, spec) -> list[Task]:
        if not isinstance(spec, list) or not 1 <= len(spec) <= 100 or not all(isinstance(t, dict) for t in spec):
            raise ValueError("expected 1-100 task objects")
        keys = [t.get("key") or f"t{i+1}" for i, t in enumerate(spec)]
        if not all(isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
            raise ValueError("task keys must be unique strings")
        ids = {k: new_id("TASK") for k in keys}
        tasks = []
        for key, t in zip(keys, spec):
            deps = t.get("depends_on", [])
            if not isinstance(deps, list) or any(d not in ids for d in deps):
                raise ValueError(f"unknown dependency for {key}")
            kind = t.get("kind", "implement")
            if kind not in VALID_KINDS or not isinstance(t.get("objective"), str) or not t["objective"].strip():
                raise ValueError(f"invalid task kind or missing objective for {key}")
            files = t.get("files", [])
            if not isinstance(files, list) or not all(isinstance(p, str) for p in files):
                raise ValueError(f"expected a list of file paths for {key}")
            root = self.cfg.workspace.resolve()
            files = [output_path(root, p).relative_to(root).as_posix() for p in files]
            effort = t.get("effort", "small" if files and all(p.endswith(".md") for p in files) else "code")
            if effort not in ("small", "code", "reason"):
                raise ValueError(f"invalid effort for {key}")
            acc = []
            if not isinstance(t.get("acceptance"), list) or not t["acceptance"]:
                raise ValueError(f"missing acceptance criteria for {key}")
            for c in t["acceptance"]:
                if not isinstance(c, dict) or not c.get("description") or c.get("method") not in VALID_METHODS:
                    raise ValueError(f"invalid criterion for {key}")
                method = VerificationMethod(c["method"])
                check = c.get("check") or c.get("check_ref")
                if method is VerificationMethod.FILE_EQUALS:
                    if (not isinstance(check, dict) or not isinstance(check.get("path"), str)
                            or not isinstance(check.get("text"), str)):
                        raise ValueError(f"file_equals needs path and text for {key}")
                    output_path(root, check["path"])
                    check = json.dumps({"path": check["path"], "text": check["text"]})
                elif method not in (VerificationMethod.REVIEW, VerificationMethod.LLM_JUDGE):
                    if not isinstance(check, str) or not check.strip():
                        raise ValueError(f"missing runnable check for {key}")
                elif check:
                    raise ValueError(f"review criteria use a description and a null check for {key}")
                acc.append(AcceptanceCriterion(str(c["description"]), method, check))
            tasks.append(Task(self.project_id, str(t.get("title", key)), t["objective"], TaskKind(kind), acc,
                              depends_on=[ids[d] for d in deps], priority=int(t.get("priority", 50)),
                              files=files, effort=effort, id=ids[key]))
        if find_cycle(tasks):
            raise ValueError("plan has a dependency cycle")
        return tasks

    # ------------------------------------------------------------------ scheduling loop
    async def _execute(self, run_id: str, objective: str) -> dict:
        try:
            reason = await self._loop(run_id, objective)
        except ModelError as e:
            reason = f"supervision unavailable: {e}"
        except (OSError, ValueError) as e:
            reason = f"could not prepare build: {e}"
        if reason:
            return self._finish(run_id, objective, "incomplete", reason)
        return self._finish(run_id, objective)

    async def _supervise(self, run_id, objective, tasks, selected, integration=None):
        review = self._pseudo_task("Oversee implementation", objective, TaskKind.REVIEW)
        ctx = self.context.build(review, "supervisor", self._inputs(self._guidance), run_id=run_id)
        plan = self.db.scalar("SELECT plan FROM coordination WHERE run_id=?", (run_id,))
        records = self.db.query("SELECT task_id, detail FROM events WHERE run_id=? AND action='verification' "
                                "ORDER BY rowid DESC LIMIT 20", (run_id,))
        payload = {"stage": "final integration" if integration is not None else "next batch",
                   "plan": json.loads(plan or "{}"), "next": [t.id for t in selected],
                   "verification": [dict(r) for r in records], "integration": integration,
                   "tasks": [{"id": t.id, "title": t.title, "state": t.state.value,
                              "last_error": t.attempts[-1].error_signature if t.attempts else ""}
                             for t in tasks]}
        result = await self.supervisor.handle(self._msg(run_id, review.id, "supervisor", payload), ctx)
        self._guidance = result.summary
        self.db.execute("UPDATE coordination SET supervisor=?, guidance=? WHERE run_id=?",
                        (self.supervisor.pinned, self._guidance, run_id))
        self._log_result(run_id, result, "supervision")
        return result.status is ResultStatus.COMPLETED

    async def _integration(self, run_id, tasks):
        checks = {}
        for task in tasks:
            for c in task.acceptance:
                if c.method in (VerificationMethod.COMMAND, VerificationMethod.TEST,
                                VerificationMethod.SCHEMA, VerificationMethod.FILE_EQUALS):
                    key = ("file " if c.method is VerificationMethod.FILE_EQUALS else "command ") + (c.check_ref or "")
                    if c.check_ref and key not in checks:
                        msg = self._msg(run_id, task.id, "evaluator")
                        check = self.evaluator.check_file if c.method is VerificationMethod.FILE_EQUALS else self.evaluator._run
                        ok, output, ref = await check(c.check_ref, msg)
                        checks[key] = {"passed": ok, "output": output[-400:], "ref": ref}
                        self.events.emit("integration_check", run_id=run_id, agent="evaluator", task_id=task.id,
                                         status="ok" if ok else "failed", refs=[ref], detail=checks[key])
        return checks

    async def _loop(self, run_id: str, objective: str) -> str:
        while True:
            tasks = self.tasks(run_id)
            by_id = {t.id: t for t in tasks}
            approved = set()
            propagated = False
            for t in tasks:
                if t.state is S.PENDING:
                    deps = [by_id[d] for d in t.depends_on]
                    bad = [d for d in deps if d.state in (S.FAILED, S.CANCELLED, S.BLOCKED)]
                    if bad:
                        self._move(t, S.BLOCKED, f"dependency '{bad[0].title}' is {bad[0].state.value}",
                                   "scheduler", run_id)
                        propagated = True
                    elif all(d.state is S.DONE for d in deps):
                        self._move(t, S.READY, "dependencies satisfied", "scheduler", run_id)
                elif t.state is S.AWAITING_CAPACITY and time.monotonic() >= self._capacity_until.get(t.id, 0):
                    self._move(t, S.READY, "capacity window elapsed", "scheduler", run_id)
                elif t.state is S.AWAITING_APPROVAL:
                    st = self.db.scalar("SELECT status FROM approvals WHERE task_id=? ORDER BY created_at DESC "
                                        "LIMIT 1", (t.id,))
                    if st == "approved":
                        approved.add(t.id)
                    elif st == "denied":
                        self._move(t, S.BLOCKED, "approval denied", "user", run_id)
                        propagated = True
            ready = sorted((t for t in tasks if t.state is S.READY or t.id in approved),
                           key=lambda t: (t.priority, t.created_at))
            selected = batch(ready, self.cfg.max_workers)
            if not selected:
                if propagated:
                    continue
                waiting = [t for t in tasks if t.state is S.AWAITING_CAPACITY]
                if waiting:
                    delay = max(0.05, min(self._capacity_until.get(t.id, 0) for t in waiting) - time.monotonic())
                    await asyncio.sleep(delay)
                    continue
                if tasks and all(t.state is S.DONE for t in tasks):
                    checks = await self._integration(run_id, tasks)
                    approved_final = await self._supervise(run_id, objective, tasks, [], checks)
                    if any(not check["passed"] for check in checks.values()):
                        return "integration checks failed"
                    if not approved_final:
                        return "supervisor held delivery: " + self._guidance
                return ""
            if not await self._supervise(run_id, objective, tasks, selected):
                return "supervisor held execution: " + self._guidance
            self.events.emit("build_batch", run_id=run_id, agent="scheduler",
                             model=self.supervisor.pinned, detail={"tasks": [t.id for t in selected]})
            with ExitStack() as copies:
                # Snapshot the same verified baseline for every parallel worker.
                stages = [copies.enter_context(build_copy(self.cfg.workspace, t.files))
                          if len(selected) > 1 else None for t in selected]
                outcomes = await asyncio.gather(*(self._run_task(run_id, t.id, stage)
                                                  for t, stage in zip(selected, stages)), return_exceptions=True)
            for scheduled, exc in zip(selected, outcomes):
                if isinstance(exc, BaseException):
                    import traceback
                    self.events.emit("task_crashed", run_id=run_id, task_id=scheduled.id, status="error",
                                     detail="".join(traceback.format_exception(exc))[-4000:])
                    t = self._load(scheduled.id)
                    if t.state not in TERMINAL and S.FAILED in TRANSITIONS[t.state]:
                        self._move(t, S.FAILED, f"internal error: {exc!r}"[:500], "orchestrator", run_id)
                    elif t.state is not S.DONE:
                        return f"could not start {t.title}: {exc}"

    def _apply_routes(self, run_id: str) -> None:
        """Learning level 3: order models per role by verified track record."""
        if not self.cfg.use_router:
            return
        candidates = [s.model_id for _, s in self.gateway.models()]
        if len(candidates) < 2:
            return
        for agents, comp in ((self.workers, "worker"), ([self.evaluator], "evaluator")):
            route = self.router.choose(candidates, comp)
            for a in agents:
                a.route = route
        self.events.emit("routing", run_id=run_id, detail={"worker": list(self.workers[0].route)})

    def _pick_worker(self) -> WorkerAgent:
        w = self.workers[self._rr % len(self.workers)]
        self._rr += 1
        return w

    def _msg(self, run_id: str, task_id: str, recipient: str, payload: dict | None = None) -> AgentMessage:
        m = AgentMessage(MessageType.ASSIGN, "orchestrator", recipient, run_id, task_id, payload or {})
        self.events.emit("assign", run_id=run_id, task_id=task_id, agent=recipient, refs=[m.id])
        return m

    def _log_result(self, run_id: str, r: AgentResult, action: str) -> None:
        self.events.emit(action, run_id=run_id, task_id=r.task_id, agent=r.agent_id,
                         status="ok" if r.status is ResultStatus.COMPLETED else r.status.value, usage=r.usage,
                         refs=[e.ref for e in r.evidence], detail={"summary": r.summary[:500],
                                                                    "failures": [f.error_signature for f in r.failures]})

    async def _run_task(self, run_id: str, task_id: str, stage=None) -> None:
        task = self._load(task_id)
        self._move(task, S.RUNNING, "scheduled", "scheduler", run_id)
        over = task.budget.exceeded_by(task.usage, len(task.attempts))
        if over:
            self._move(task, S.FAILED, f"budget exceeded: {over}", "scheduler", run_id)
            self.gainer.on_task_failed(task, run_id)
            return
        worker = self._pick_worker()
        evaluator = self.evaluator
        if stage:
            sandbox = (DockerSandbox(stage.work, self.cfg.docker_image) if self.cfg.sandbox == "docker"
                       else LocalSandbox(stage.work))
            executor = ToolExecutor(self.db, self.registry, self.events, stage.work, sandbox,
                                    approver=self.executor.approver, policy=self.executor.policy,
                                    research=self.research, code_search=self.executor.code_search,
                                    command_timeout_s=self.cfg.command_timeout_s)
            isolated = WorkerAgent(worker.card.agent_id, self.gateway, executor, self.cfg.worker_max_rounds)
            isolated.route = worker.route
            worker = isolated
            evaluator = EvaluatorAgent("evaluator", self.gateway, executor)
            evaluator.route = self.evaluator.route
        task.assigned_agent = worker.card.agent_id
        self._save(task, run_id)
        feedback = self.db.scalar("SELECT detail FROM events WHERE task_id=? AND action='verification' "
                                  "AND status='failed' ORDER BY rowid DESC LIMIT 1", (task.id,))
        guidance = self._guidance + ("\nLast failed check:\n" + feedback if feedback else "")
        ctx = self.context.build(task, "worker", self._inputs(guidance), run_id=run_id,
                                 allowed_tools=tuple(s.ref for s in self.registry.list()),
                                 permissions=worker.card.max_permissions, budget_scale=self._scale.get(task.id, 1.0))
        try:
            effort = "reason" if task.attempts else task.effort
            result = await worker.handle(self._msg(run_id, task.id, worker.card.agent_id,
                                                   {"effort": effort, "files": task.files}), ctx)
        except (RateLimited, ModelUnavailable) as e:
            n = self._capacity_waits[task.id] = self._capacity_waits.get(task.id, 0) + 1
            if n > 3:
                task.attempts.append(Attempt("model call", "failure", type(e).__name__, agent=worker.card.agent_id))
                self._move(task, S.FAILED, f"no model capacity after {n - 1} waits: {e}", "scheduler", run_id)
                return
            wait = getattr(e, "retry_after_s", None) or self.cfg.capacity_wait_s * n
            self._capacity_until[task.id] = time.monotonic() + wait
            self._move(task, S.AWAITING_CAPACITY, f"{type(e).__name__}: retry in {wait:.0f}s", "gateway", run_id)
            return
        except ContextOverflow as e:
            self._scale[task.id] = self._scale.get(task.id, 1.0) / 2
            task.attempts.append(Attempt("full context", "failure", "ContextOverflow", agent=worker.card.agent_id))
            return self._retry_or_block(task, run_id, f"context overflow; repacking at {self._scale[task.id]:.2f}x")
        except InvalidResponse as e:
            task.attempts.append(Attempt("model output", "failure", f"InvalidResponse: {e}"[:200],
                                         agent=worker.card.agent_id))
            return self._retry_or_block(task, run_id, "model returned invalid JSON twice")
        task.usage = task.usage + result.usage
        self._log_result(run_id, result, "work")
        approach = result.outputs.get("approach", "unspecified")
        if result.status is ResultStatus.NEEDS_APPROVAL:
            self._move(task, S.AWAITING_APPROVAL, result.summary, worker.card.agent_id, run_id)
            return
        if result.status is not ResultStatus.COMPLETED:
            f = result.failures[0] if result.failures else None
            task.attempts.append(Attempt(approach, "failure", f.error_signature if f else result.status.value,
                                         result.usage, worker.card.agent_id))
            return self._retry_or_block(task, run_id, result.summary)
        # independent verification
        self._move(task, S.VERIFYING, "worker reports completion", worker.card.agent_id, run_id)
        payload = {"acceptance": [{"id": c.id, "description": c.description, "method": c.method.value,
                                   "check_ref": c.check_ref} for c in task.acceptance],
                   "changed_files": task.files or list(result.artifacts), "approach": approach}
        if self.code and not stage:
            self.code.refresh()  # the evaluator must see the code the worker just wrote
        ectx = self.context.build(task, "evaluator", self._inputs(), run_id=run_id)
        try:
            verdict = await evaluator.handle(self._msg(run_id, task.id, "evaluator", payload), ectx)
        except (RateLimited, ModelUnavailable, InvalidResponse) as e:
            task.attempts.append(Attempt(approach, "failure", f"evaluator: {type(e).__name__}", agent="evaluator"))
            return self._retry_or_block(task, run_id, f"verification could not run: {e}")
        task.usage = task.usage + verdict.usage
        self.events.emit("verification", run_id=run_id, task_id=task.id, agent="evaluator",
                         status="ok" if verdict.status is ResultStatus.COMPLETED else "failed",
                         refs=[e.ref for e in verdict.evidence],
                         detail={"summary": verdict.summary, "evidence": [e.summary for e in verdict.evidence][:5]})
        if verdict.status is ResultStatus.COMPLETED:
            if stage:
                try:
                    stage.publish()
                except (OSError, ValueError) as exc:
                    task.attempts.append(Attempt(approach, "failure", str(exc)[:300], agent="integration"))
                    return self._retry_or_block(task, run_id, f"publication failed: {exc}")
            task.attempts.append(Attempt(approach, "success", "", result.usage, worker.card.agent_id))
            self._move(task, S.DONE, verdict.summary, "evaluator", run_id, list(verdict.evidence))
            try:
                task.checkpoint_ref = self.checkpoints.create(run_id, task.id, f"agentfw: {task.title} [{task.id}]")
                self._save(task, run_id)
            except Exception as e:
                self.events.emit("checkpoint", run_id=run_id, task_id=task.id, status="error", detail=str(e))
            if self.code:
                self.code.refresh()
            self.gainer.on_task_done(task, result, run_id)
            return
        f = verdict.failures[0]
        task.attempts.append(Attempt(approach, "failure", f.error_signature, result.usage, worker.card.agent_id))
        self._retry_or_block(task, run_id, f"verification failed ({f.category}): {f.error_signature}")

    def _retry_or_block(self, task: Task, run_id: str, reason: str) -> None:
        if len(task.attempts) >= task.budget.max_attempts:
            self._move(task, S.FAILED, f"attempt budget exhausted: {reason}", "orchestrator", run_id)
            self.gainer.on_task_failed(task, run_id)
            return
        try:
            self._move(task, S.READY, f"retry: {reason}", "orchestrator", run_id)
        except IllegalTransition as e:
            self._move(task, S.BLOCKED, f"{e}; last: {reason}", "orchestrator", run_id)
            self.gainer.on_task_failed(task, run_id)

    # ------------------------------------------------------------------ resume / finish
    async def resume(self, run_id: str) -> dict:
        row = self.db.one("SELECT objective FROM runs WHERE id=?", (run_id,))
        if not row:
            raise KeyError(run_id)
        self._env_text = environment.summarize(json.loads(self.db.scalar(
            "SELECT snapshot FROM environment WHERE project_id=?", (self.project_id,)) or "null") or
            environment.scan(self.cfg.workspace, False))
        req = self.db.scalar("SELECT body FROM requirements WHERE run_id=?", (run_id,))
        self._requirements_text = "\n".join(f"- {r}" for r in json.loads(req)["requirements"]) if req else ""
        state = self.db.one("SELECT * FROM coordination WHERE run_id=?", (run_id,))
        self._findings = (state["research"] or "") if state else ""
        self._guidance = (state["guidance"] or "") if state else ""
        self.supervisor.pinned = (state["supervisor"] or "") if state else ""
        if state is None:
            self.db.execute("INSERT INTO coordination(run_id) VALUES (?)", (run_id,))
        if req and not self.tasks(run_id):
            try:
                err = await self._plan(run_id, row["objective"], json.loads(req))
            except ModelError as e:
                err = f"could not resume planning: {e}"
            if err:
                return self._finish(run_id, row["objective"], "failed", err)
        for t in self.tasks(run_id):
            if t.state in (S.RUNNING, S.VERIFYING):
                self._move(t, S.READY, "recovered after interruption", "orchestrator", run_id)
        self.db.execute("UPDATE runs SET status='running', finished_at=NULL WHERE id=?", (run_id,))
        self.events.emit("run_resumed", run_id=run_id)
        self._skill_used = None
        self._apply_routes(run_id)
        return await self._execute(run_id, row["objective"])

    def _finish(self, run_id: str, objective: str, status: str | None = None, reason: str = "") -> dict:
        tasks = self.tasks(run_id)
        if status is None:
            if tasks and all(t.state is S.DONE for t in tasks):
                status = "completed"
            elif any(t.state is S.AWAITING_APPROVAL for t in tasks):
                status = "awaiting_approval"
            else:
                status = "incomplete"
        self.db.execute("UPDATE runs SET status=?, finished_at=? WHERE id=?", (status, utcnow().isoformat(), run_id))
        skill = self.gainer.on_run_done(objective, tasks, getattr(self, "_skill_used", None)) if status == "completed" else None
        ideas = self.innovation.analyze(run_id)
        self.events.emit("run_finished", run_id=run_id, status=status,
                         detail={"reason": reason, "skill_saved": skill, "ideas": len(ideas)})
        return {"run_id": run_id, "status": status, "reason": reason,
                "tasks": [{"id": t.id, "title": t.title, "state": t.state.value, "attempts": len(t.attempts)}
                          for t in tasks],
                "metrics": run_metrics(self.db, run_id), "ideas": ideas, "skill_saved": skill}

    # ------------------------------------------------------------------ status
    def runs(self) -> list[dict]:
        return [dict(r) for r in self.db.query("SELECT id, objective, status, created_at, finished_at FROM runs "
                                               "ORDER BY created_at DESC")]

    def status(self, run_id: str) -> dict:
        run = self.db.one("SELECT * FROM runs WHERE id=?", (run_id,))
        if not run:
            raise KeyError(run_id)
        coordination = self.db.one("SELECT supervisor, guidance, research, plan FROM coordination WHERE run_id=?",
                                   (run_id,))
        decisions = dict(coordination) if coordination else {}
        if coordination:
            decisions["plan"] = json.loads(coordination["plan"] or "{}")
            decisions["research"] = json.loads(coordination["research"] or "[]")
        return {"run": {k: run[k] for k in ("id", "objective", "status", "created_at", "finished_at")},
                "coordination": decisions,
                "tasks": [{"id": t.id, "title": t.title, "state": t.state.value, "attempts": len(t.attempts),
                           "effort": t.effort, "files": t.files,
                           "depends_on": t.depends_on, "checkpoint": t.checkpoint_ref} for t in self.tasks(run_id)],
                "metrics": run_metrics(self.db, run_id)}

    def pending_approvals(self) -> list[dict]:
        return [dict(r) for r in self.db.query("SELECT id, run_id, task_id, tool, permissions, args, created_at "
                                               "FROM approvals WHERE status='pending' ORDER BY created_at")]
