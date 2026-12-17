"""Intelligence layer for research, planning, supervised builds and review.

Run context arrives as an AgentContext
(built by the Context Engine) plus the message payload; all output leaves as
an AgentResult. Agents never talk to each other or to providers directly.
"""
from __future__ import annotations

import json
from typing import Any

from ..contracts.agent import (AgentCard, AgentContext, AgentMessage, AgentResult, AgentRole, FailureReport,
                               ProposedMemory, ResultStatus)
from ..contracts.common import Evidence, TrustLevel, Usage
from ..contracts.model import ChatMessage, InvalidResponse, ModelRequest, Priority
from ..contracts.task import TaskKind, VerificationMethod, error_signature
from ..contracts.tool import Permission, ToolCall
from ..execution.recovery import diagnose
from ..execution.staging import output_path
from ..knowledge.context import render
from ..models.catalog import route

P = Permission

SYSTEM = {
    "requirements": (
        "You are the Requirements agent of an autonomous coding framework. Turn the user's objective into "
        "precise, testable requirements. Reply with JSON: {\"requirements\": [str], \"assumptions\": [str], "
        "\"questions\": [str], \"memories\": [{\"kind\": \"decision|fact|preference\", \"content\": str}]}"),
    "researcher": (
        "Investigate missing knowledge using the objective, repository, prior evidence and supplied sources. "
        "Look for a less obvious alternative and a way to falsify it. Distinguish observations from hypotheses. "
        "Never invent a citation or claim to have run an experiment. Respond with one JSON object."),
    "supervisor": (
        "Oversee one build across all waves. Check progress against the original objective and approved plan. "
        "Inspect failed attempts, interface compatibility and verification evidence. Give short concrete guidance "
        "for the next workers. Hold unsafe or incompatible work. At final review hold any uncovered requirement. "
        "Return JSON {\"approve\": bool, \"guidance\": str}. You cannot waive checks or run tools."),
    "planner": (
        "You are the Planner. Decompose the objective into a small DAG of tasks. Each task must be "
        "independently verifiable. Compare the research alternatives against the user's constraints. "
        "Define shared interfaces in task objectives. Split independent work by exact output file paths. "
        "Use effort small for routine edits, code for normal implementation and reason for hard design or debugging. "
        "Reply with JSON: {\"architecture\": str, \"tradeoffs\": str, \"tasks\": [{\"key\": \"t1\", "
        "\"files\": [\"relative/path\"], \"effort\": \"small|code|reason\", "
        "\"title\": str, \"kind\": \"implement|test|research|review\", \"objective\": str, \"depends_on\": "
        "[keys], \"priority\": int, \"acceptance\": [{\"description\": str, \"method\": \"command|test|file_equals|review\", "
        "\"check\": str|object|null}]}]}. When exact text is specified, prefer file_equals with check "
        "{\"path\": str, \"text\": str} to compare it directly. For review use null and describe the file evidence. For test or command "
        "supply a command exiting zero on success. Respect user restrictions on tools. "
        "Checks run from the workspace root as a "
        "plain argument list with NO shell: never use &&, ||, |, ;, redirection, `set`, `export` or "
        "environment variables. Match this repository's language, tooling and test layout. Include an integration "
        "check when components interact. Keep checks repeatable and free of external side effects."),
    "worker": (
        "You are a Worker. Complete the task by calling the supplied tools. Write complete files. "
        "Commands run from the workspace root "
        "as a plain argument list with NO shell: no &&, |, ;, 2>&1, redirection, cat, sed, wc, ls or grep "
        "(use read_file and list_files instead). Code runs on the user's OS (often Windows): always open text "
        "files with encoding='utf-8'. Inspect existing files before editing. Reply with JSON: {\"approach\": "
        "\"one-line strategy\", \"actions\": [{\"tool\": str, \"args\": {}}], \"done\": bool, \"summary\": str, "
        "\"memories\": [{\"kind\": \"fact|decision\", \"content\": str}]}. Set done=false to see tool results "
        "and continue."),
    "evaluator": (
        "You are the Evaluator. Assess the requested plan or criterion independently against the evidence. "
        "Reply with JSON: {\"pass\": bool, \"reason\": str}"),
}


class LLMAgent:
    role: AgentRole

    def __init__(self, agent_id: str, gateway, preferred_models: tuple[str, ...] = (),
                 permissions: frozenset[Permission] = frozenset()):
        self.gateway = gateway
        self.card = AgentCard(agent_id, self.role, "0.1", frozenset({self.role.value}), permissions,
                              preferred_models)
        self.route: tuple[str, ...] = ()  # model order chosen by the learned router (improvement/router.py)
        self.pinned = ""
        self.last_model = ""

    def _messages(self, ctx: AgentContext, instruction: str) -> tuple[ChatMessage, ...]:
        return (ChatMessage("system", SYSTEM[self.role.value]), *render(ctx), ChatMessage("user", instruction))

    async def ask(self, msgs: tuple[ChatMessage, ...], task_id: str, run_id: str,
                  max_tokens: int = 8192, effort: str = "") -> tuple[Any, Usage, str]:
        order = route([s for _, s in self.gateway.models()], self.role.value, effort, self.route)
        req = ModelRequest(msgs, response_schema={"type": "object"}, max_output_tokens=max_tokens,
                           temperature=None if self.role == AgentRole.WORKER else 0.0,
                           preferred_models=(self.pinned,) if self.pinned else self.card.default_models or order,
                           allow_fallback=not self.pinned, component=self.role.value,
                           cacheable=self.role not in (AgentRole.WORKER, AgentRole.SUPERVISOR),
                           task_id=task_id, priority=Priority.TASK)
        data, resp = await self.gateway.complete_json(req, run_id=run_id)
        self.last_model = resp.model_id
        if not isinstance(data, dict):
            raise InvalidResponse(f"expected a JSON object, got {type(data).__name__}")
        return data, resp.usage, resp.content

    @staticmethod
    def _memories(data: dict) -> tuple[ProposedMemory, ...]:
        return tuple(ProposedMemory(m.get("kind", "fact"), m["content"]) for m in data.get("memories", [])
                     if isinstance(m, dict) and m.get("content"))


def untrusted(text: str, source: str) -> ChatMessage:
    return ChatMessage("data", text, TrustLevel.EXTERNAL_UNTRUSTED, name=source)


class ResearcherAgent(LLMAgent):
    role = AgentRole.RESEARCHER

    def __init__(self, gateway, executor, engine, limit: int):
        super().__init__("researcher", gateway, permissions=frozenset({P.NETWORK_PUBLIC}))
        self.executor, self.engine, self.limit = executor, engine, limit

    async def handle(self, msg: AgentMessage, ctx: AgentContext) -> AgentResult:
        domains = self.engine.allowed if self.limit else []
        instr = (f"Identify the most important knowledge gap. Open questions: {msg.payload.get('questions')}. "
                 f"Review feedback: {msg.payload.get('feedback', '')}. "
                 f"Suggest up to {self.limit} public documentation URLs on {domains} only when needed. "
                 'Never put project details in URLs. Return JSON {"question": str, "urls": [str]}.')
        gap, usage, _ = await self.ask(self._messages(ctx, instr), msg.task_id, msg.run_id, 2048, "small")
        question = str(gap.get("question") or "Which approach best satisfies the objective?")[:1000]
        tid = self.engine.add_topic(question, msg.run_id)
        sources, unavailable = {}, []
        urls = gap.get("urls")
        for url in urls[:self.limit] if isinstance(urls, list) else []:
            if not isinstance(url, str) or url in sources:
                continue
            result = await self.executor.execute(ToolCall("http_get", {"url": url}, "researcher",
                                                          msg.task_id, msg.run_id))
            if result.ok and result.output["untrusted_text"].strip():
                sources[url] = result.output["untrusted_text"]
            else:
                unavailable.append(url)
        evidence = tuple(untrusted(text, url) for url, text in sources.items())
        instr = (f"Investigate {question}. Unavailable sources: {unavailable}. Compare at least two approaches "
                 "when meaningful. Include a novel testable improvement and concrete checks for the planner. "
                 'Return JSON {"findings": [str], "alternatives": [str], "experiment": str, '
                 '"contradictions": [str], "unknowns": [str]}. Label unsourced claims as hypotheses.')
        messages = (ChatMessage("system", SYSTEM["researcher"]), *render(ctx), *evidence, ChatMessage("user", instr))
        data, u, _ = await self.ask(messages, msg.task_id, msg.run_id)
        if not data.get("findings") or not data.get("alternatives"):
            raise InvalidResponse("research needs findings and alternatives")
        report = {k: data.get(k, []) for k in ("findings", "alternatives", "experiment", "contradictions", "unknowns")}
        report.update(question=question, sources=list(sources), unavailable=unavailable, verification="untested")
        status = "inconclusive" if unavailable or report["unknowns"] or report["contradictions"] else "resolved"
        self.engine.update_topic(tid, status=status, findings=json.dumps(report), sources=list(sources),
                                 contradictions=report["contradictions"])
        return AgentResult(msg.task_id, "researcher", ResultStatus.COMPLETED, question,
                           outputs=report, artifacts=(tid,), usage=usage + u)


class SupervisorAgent(LLMAgent):
    role = AgentRole.SUPERVISOR

    async def handle(self, msg: AgentMessage, ctx: AgentContext) -> AgentResult:
        stage = msg.payload["stage"]
        messages = (ChatMessage("system", SYSTEM["supervisor"]), *render(ctx),
                    untrusted(json.dumps(msg.payload), "build_status"),
                    ChatMessage("user", f"Review {stage}. Return your JSON decision."))
        data, usage, _ = await self.ask(messages, msg.task_id, msg.run_id)
        self.pinned = self.last_model
        guidance = str(data.get("guidance") or "")[:2000]
        ok = data.get("approve") is True
        return AgentResult(msg.task_id, "supervisor", ResultStatus.COMPLETED if ok else ResultStatus.NEEDS_INPUT,
                           guidance, outputs={"approve": ok, "model": self.pinned}, artifacts=("decision",),
                           usage=usage)


class RequirementsAgent(LLMAgent):
    role = AgentRole.REQUIREMENTS

    async def handle(self, msg: AgentMessage, ctx: AgentContext) -> AgentResult:
        data, usage, _ = await self.ask(self._messages(ctx, "Produce the requirements JSON now."),
                                        msg.task_id, msg.run_id)
        if not isinstance(data.get("requirements"), list):
            raise InvalidResponse("expected requirements array")
        reqs = [str(r) for r in data["requirements"]]
        return AgentResult(msg.task_id, self.card.agent_id, ResultStatus.COMPLETED,
                           f"{len(reqs)} requirements", outputs={
                               "requirements": reqs, "assumptions": data.get("assumptions", []),
                               "questions": data.get("questions", [])},
                           artifacts=("requirements",), proposed_memories=self._memories(data), usage=usage)


class PlannerAgent(LLMAgent):
    role = AgentRole.PLANNER

    async def handle(self, msg: AgentMessage, ctx: AgentContext) -> AgentResult:
        extra = msg.payload.get("replan_reason")
        instr = f"Design a plan for up to {msg.payload['workers']} simultaneous workers. "
        if extra:
            instr += "Revise the rejected proposal to address this feedback: " + extra
        messages = self._messages(ctx, instr)
        if msg.payload.get("previous"):
            messages = (*messages[:-1], untrusted(msg.payload["previous"], "rejected_plan"), messages[-1])
        data, usage, _ = await self.ask(messages, msg.task_id, msg.run_id, 16384)
        tasks = data.get("tasks") if isinstance(data, dict) else None
        if not isinstance(tasks, list) or not tasks:
            return AgentResult(msg.task_id, self.card.agent_id, ResultStatus.FAILED, "empty plan",
                               failures=(FailureReport("planning", "empty plan", "plan"),), usage=usage)
        return AgentResult(msg.task_id, self.card.agent_id, ResultStatus.COMPLETED, f"{len(tasks)} tasks",
                           outputs={"tasks": tasks, "architecture": data.get("architecture"),
                                    "tradeoffs": data.get("tradeoffs"), "skill_used": data.get("skill_used")},
                           artifacts=("plan",), proposed_memories=self._memories(data), usage=usage)


class WorkerAgent(LLMAgent):
    role = AgentRole.WORKER

    def __init__(self, agent_id: str, gateway, executor, max_rounds: int = 8, **kw):
        super().__init__(agent_id, gateway, permissions=frozenset({P.READ_WORKSPACE, P.WRITE_WORKSPACE,
                                                                   P.EXEC_SANDBOX, P.NETWORK_PUBLIC}), **kw)
        self.executor, self.max_rounds = executor, max_rounds

    async def handle(self, msg: AgentMessage, ctx: AgentContext) -> AgentResult:
        tools = {s.name: s.input_schema for s in self.executor.registry.list() if s.ref in ctx.allowed_tools}
        instruction = (f"Available tools by name and argument schema: {json.dumps(tools)}. "
                       f"Rounds available: {self.max_rounds}. Reply with the actions JSON.")
        if msg.payload.get("files"):
            instruction += f" Only change these files: {json.dumps(msg.payload['files'])}."
        msgs = self._messages(ctx, instruction)
        usage, written, evidence, approach, summary, mems = Usage(), [], [], "", "", ()
        finished = False
        for rnd in range(self.max_rounds):
            data, u, raw = await self.ask(msgs, msg.task_id, msg.run_id, max_tokens=16384,
                                          effort=msg.payload.get("effort", "code"))
            usage = usage + u
            approach = str(data.get("approach") or approach or "unspecified")
            summary, mems = str(data.get("summary", summary)), mems + self._memories(data)
            lines = []
            actions = data.get("actions") if isinstance(data.get("actions"), list) else []
            for a in actions[:20]:
                if not isinstance(a, dict) or not isinstance(a.get("args", {}) or {}, dict):
                    lines.append(f"- invalid action {json.dumps(a)[:200]}: each action must be "
                                 '{"tool": str, "args": {...}}')
                    continue
                tool, args = str(a.get("tool", "")), a.get("args", {}) or {}
                name = tool.split("@")[0]
                files = msg.payload.get("files", [])
                if files and name in ("write_file", "delete_file"):
                    root = self.executor.ws
                    path = args.get("path")
                    try:
                        if not isinstance(path, str) or output_path(root, path) not in [root / p for p in files]:
                            raise ValueError("file outside task ownership")
                    except (OSError, ValueError) as exc:
                        return AgentResult(msg.task_id, self.card.agent_id, ResultStatus.FAILED,
                                           f"invalid file action: {path}",
                                           failures=(FailureReport("file_scope", str(exc), approach),), usage=usage)
                res = await self.executor.execute(ToolCall(tool, args, self.card.agent_id, msg.task_id, msg.run_id))
                if res.error_type == "approval_pending":
                    return AgentResult(msg.task_id, self.card.agent_id, ResultStatus.NEEDS_APPROVAL,
                                       f"waiting for approval of {tool}", outputs={"approach": approach,
                                                                                    "pending_tool": tool},
                                       artifacts=tuple(written), usage=usage)
                if res.ok:
                    evidence.append(Evidence("tool_call", res.call_id, True, f"{tool} ok"))
                    if name in ("write_file", "delete_file"):
                        written.append(args["path"])
                out = res.output if res.ok else f"ERROR {res.error_type}: {res.error}"
                lines.append(f"- {tool}({json.dumps(args)[:200]}) -> {json.dumps(out, default=str)[:1500]}")
            if data.get("done", True) or not data.get("actions"):
                finished = True
                break
            nudge = ("\nThis is your FINAL round: write every remaining file now and set done=true."
                     if rnd + 2 == self.max_rounds else "\nContinue.")
            msgs = msgs + (ChatMessage("assistant", raw), untrusted("\n".join(lines), "tool_results"),
                           ChatMessage("user", nudge + f" {self.max_rounds - rnd - 1} rounds left."))
        if not finished and not written:
            return AgentResult(msg.task_id, self.card.agent_id, ResultStatus.FAILED, "ran out of rounds",
                               outputs={"approach": approach},
                               failures=(FailureReport("out_of_rounds", "worker used every round without writing "
                                                       "any file", approach),), usage=usage)
        if not written and not evidence:
            return AgentResult(msg.task_id, self.card.agent_id, ResultStatus.FAILED, "no progress",
                               outputs={"approach": approach},
                               failures=(FailureReport("no_progress", "worker produced no actions", approach),),
                               usage=usage)
        return AgentResult(msg.task_id, self.card.agent_id, ResultStatus.COMPLETED, summary or approach,
                           outputs={"approach": approach, "files": written}, artifacts=tuple(written),
                           evidence=tuple(evidence), proposed_memories=mems, usage=usage)


class EvaluatorAgent(LLMAgent):
    """Independent verification. Deterministic checks first; the model only for review criteria."""
    role = AgentRole.EVALUATOR

    def __init__(self, agent_id: str, gateway, executor, code_index=None, **kw):
        super().__init__(agent_id, gateway, permissions=frozenset({P.READ_WORKSPACE, P.EXEC_SANDBOX}), **kw)
        self.executor, self.code_index = executor, code_index

    async def review_plan(self, msg: AgentMessage, ctx: AgentContext) -> AgentResult:
        messages = (ChatMessage("system", SYSTEM["evaluator"]), *render(ctx),
                    untrusted(json.dumps(msg.payload["plan"]), "candidate_plan"),
                    ChatMessage("user", "Before execution, review requirement coverage, research tradeoffs, "
                                "dependencies, file ownership, compatibility and meaningful checks. Reject unsafe "
                                "or incomplete plans. Give specific corrections. If more evidence is needed, "
                                'return a research question. Otherwise omit question. '
                                'JSON {"pass": bool, "reason": str, "question": str}.'))
        data, usage, _ = await self.ask(messages, msg.task_id, msg.run_id)
        ok = data.get("pass") is True
        return AgentResult(msg.task_id, "evaluator", ResultStatus.COMPLETED if ok else ResultStatus.NEEDS_INPUT,
                           str(data.get("reason") or "Missing plan verdict"), outputs=data,
                           artifacts=("plan_review",), usage=usage)

    async def _changed_sources(self, paths: list[str], msg: AgentMessage, limit: int = 40_000) -> str:
        """The evaluator reads the changed files itself rather than trusting retrieval."""
        out, used = [], 0
        for p in paths:
            res = await self.executor.execute(ToolCall("read_file", {"path": p}, self.card.agent_id,
                                                       msg.task_id, msg.run_id))
            if res.ok:
                # Preserve the distinction between Markdown delimiters and real file newlines.
                block = json.dumps({"path": p, "text": res.output, "characters": len(res.output),
                                    "truncated": res.output_truncated}, ensure_ascii=False)
            else:
                block = json.dumps({"path": p, "read_error": res.error})
            if used + len(block) > limit:
                out.append(f"### {p}\n<omitted: over the {limit}-character review limit>")
                continue
            out.append(block); used += len(block)
        return "\n\n".join(out) or "(no files changed)"

    async def _run(self, command: str, msg: AgentMessage) -> tuple[bool, str, str]:
        res = await self.executor.execute(ToolCall("run_command", {"command": command}, self.card.agent_id,
                                                   msg.task_id, msg.run_id))
        out = res.output if isinstance(res.output, dict) else {}
        text = ((out.get("stdout") or "") + "\n" + (out.get("stderr") or "")).strip() or (res.error or "")
        return res.ok, text[-3000:], res.call_id

    async def check_file(self, check: str, msg: AgentMessage) -> tuple[bool, str, str]:
        target = json.loads(check)
        res = await self.executor.execute(ToolCall("read_file", {"path": target["path"]}, self.card.agent_id,
                                                   msg.task_id, msg.run_id))
        ok = res.ok and not res.output_truncated and res.output == target["text"]
        if ok:
            detail = f"{target['path']} matches all {len(res.output)} characters"
        elif not res.ok:
            detail = res.error or "file could not be read"
        else:
            detail = f"{target['path']} expected {target['text'][:160]!r}, received {res.output[:160]!r}"
        return ok, detail, res.call_id

    async def handle(self, msg: AgentMessage, ctx: AgentContext) -> AgentResult:
        criteria = msg.payload["acceptance"]
        changed = msg.payload.get("changed_files", [])
        evidence, failures, usage, broken = [], [], Usage(), []
        for c in criteria:
            method = VerificationMethod(c["method"])
            if method is VerificationMethod.FILE_EQUALS:
                ok, text, ref = await self.check_file(c["check_ref"], msg)
                evidence.append(Evidence("file_equals", ref, ok, text, c["id"]))
                if not ok:
                    failures.append((c, text))
            elif method in (VerificationMethod.COMMAND, VerificationMethod.TEST, VerificationMethod.SCHEMA) and c.get("check_ref"):
                ok, text, ref = await self._run(c["check_ref"], msg)
                evidence.append(Evidence("command_exit", ref, ok, text[-500:], c["id"]))
                if not ok:
                    failures.append((c, text))
                    if is_broken_check(c["check_ref"], text):
                        broken.append(c["id"])
            else:
                instr = (f"Criterion: {c['description']}\nJudge only from the supplied file evidence. "
                         "Reply with the JSON verdict.")
                msgs = self._messages(ctx, instr)
                sources = untrusted(await self._changed_sources(changed, msg), "changed_files")
                data, u, _ = await self.ask((*msgs[:-1], sources, msgs[-1]), msg.task_id, msg.run_id, 4096)
                usage = usage + u
                ok = data.get("pass") is True
                evidence.append(Evidence("llm_judge", f"judge:{c['id']}", ok, str(data.get("reason", ""))[:500], c["id"]))
                if not ok:
                    failures.append((c, str(data.get("reason", ""))))
        if self.code_index and changed and not failures:  # regression test selection from the code graph
            self.code_index.refresh()
            tests = self.code_index.impacted_tests_for_files(changed)
            mods = sorted({t.split("::")[0][:-3].replace("/", ".") for t in tests if t.split("::")[0].endswith(".py")})
            if mods:
                ok, text, ref = await self._run("python -m unittest -q " + " ".join(mods), msg)
                evidence.append(Evidence("regression_tests", ref, ok, f"{len(tests)} impacted tests: {text[-300:]}"))
                if not ok:
                    failures.append(({"id": None, "description": "regression tests"}, text))
        approach = msg.payload.get("approach", "")
        if failures:
            c, text = failures[0]
            d = diagnose(None, text)
            return AgentResult(msg.task_id, self.card.agent_id, ResultStatus.FAILED,
                               f"{len(failures)} criteria failed: {c['description']}", evidence=tuple(evidence),
                               failures=tuple(FailureReport(diagnose(None, t).category, error_signature(t), approach,
                                                            t[-1500:]) for _, t in failures),
                               outputs={"diagnosis": d.category, "hint": d.hint, "broken_checks": broken},
                               usage=usage)
        return AgentResult(msg.task_id, self.card.agent_id, ResultStatus.COMPLETED, "all criteria verified",
                           evidence=tuple(evidence), usage=usage)


_CHECK_BUGS = ("AttributeError", "NameError", "SyntaxError", "TypeError", "IndentationError")


def is_broken_check(check: str, output: str) -> bool:
    """True when an inline `python -c` check crashed in its own code, not in workspace code.

    The innermost traceback frame is then File "<string>" and the error is a programming
    error. Re-running the worker cannot fix that: the check itself is wrong.
    """
    if not check or " -c " not in f" {check} ":
        return False
    frames = [l.strip() for l in output.splitlines() if l.strip().startswith('File "')]
    last_line = next((l.strip() for l in reversed(output.splitlines()) if l.strip()), "")
    return bool(frames) and frames[-1].startswith('File "<string>"') and last_line.startswith(_CHECK_BUGS)


VALID_KINDS = {k.value for k in TaskKind}
VALID_METHODS = {m.value for m in VerificationMethod}
