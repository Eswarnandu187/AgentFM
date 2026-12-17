"""Tool registry, built-in tools, tool creation and the permission-enforcing executor.

Permissions are enforced here at execution time (contracts.tool.authorize),
never by what a prompt says. Approval decisions come from an Approver
callback (console / API) or from the approvals table, so a parked task can
resume after the user approves.
"""
from __future__ import annotations

import asyncio
import dataclasses
import fnmatch
import json
import re
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

from ..contracts.common import Usage, new_id, stable_hash, utcnow
from ..contracts.tool import (DEFAULT_POLICY, AuthorizationResult, Decision, ExecutionLimits, Permission,
                              SideEffect, ToolCall, ToolResult, ToolSpec, ToolStatus, authorize,
                              check_registration)
from ..infra.db import Database
from ..infra.events import EventLog, redact
from .sandbox import LocalSandbox, PathEscape, confine

P = Permission


# ---------------------------------------------------------------- registry
def spec_to_json(s: ToolSpec) -> str:
    d = dataclasses.asdict(s)
    d["permissions"] = sorted(p.value for p in s.permissions)
    d["side_effect"], d["status"] = s.side_effect.value, s.status.value
    return json.dumps(d)


def spec_from_json(raw: str) -> ToolSpec:
    d = json.loads(raw)
    return ToolSpec(d["name"], d["version"], d["description"], d["input_schema"], d["output_schema"],
                    frozenset(Permission(p) for p in d["permissions"]), SideEffect(d["side_effect"]),
                    d["idempotent"], ExecutionLimits(**d["limits"]), tuple(d["tests"]), d["created_by"],
                    ToolStatus(d["status"]))


class SQLiteToolRegistry:
    def __init__(self, db: Database):
        self.db = db

    def _write(self, s: ToolSpec) -> None:
        self.db.execute("INSERT OR REPLACE INTO tool_registry(ref, name, version, status, spec, created_by, "
                        "registered_at) VALUES (?,?,?,?,?,?,?)",
                        (s.ref, s.name, s.version, s.status.value, spec_to_json(s), s.created_by,
                         utcnow().isoformat()))

    def register_builtin(self, s: ToolSpec) -> ToolSpec:
        s = dataclasses.replace(s, status=ToolStatus.REGISTERED, created_by="system")
        self._write(s)
        return s

    def save_draft(self, s: ToolSpec) -> None:
        self._write(s)

    def register(self, spec: ToolSpec, registrant: str, human_approved: bool,
                 registrant_grants: frozenset[Permission] = frozenset()) -> ToolSpec:
        check_registration(spec, registrant, registrant_grants, human_approved)
        s = dataclasses.replace(spec, status=ToolStatus.REGISTERED)
        self._write(s)
        return s

    def get(self, ref: str) -> ToolSpec | None:
        if "@" not in ref:  # latest registered version
            r = self.db.one("SELECT spec FROM tool_registry WHERE name=? AND status='registered' "
                            "ORDER BY registered_at DESC LIMIT 1", (ref,))
        else:
            r = self.db.one("SELECT spec FROM tool_registry WHERE ref=?", (ref,))
        return spec_from_json(r["spec"]) if r else None

    def search(self, need: str, limit: int = 5) -> list[ToolSpec]:
        words = set(re.findall(r"\w+", need.lower()))
        specs = [spec_from_json(r["spec"]) for r in self.db.query(
            "SELECT spec FROM tool_registry WHERE status='registered'")]
        specs.sort(key=lambda s: -len(words & set(re.findall(r"\w+", (s.name + " " + s.description).lower()))))
        return specs[:limit]

    def deprecate(self, ref: str, reason: str) -> None:
        s = self.get(ref)
        if s:
            self._write(dataclasses.replace(s, status=ToolStatus.DEPRECATED))

    def list(self) -> list[ToolSpec]:
        return [spec_from_json(r["spec"]) for r in self.db.query("SELECT spec FROM tool_registry ORDER BY name")]


# ---------------------------------------------------------------- schema check
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}


def validate_schema(value: Any, schema: dict, path: str = "$") -> list[str]:
    """Minimal JSON-Schema subset: type, required, properties, enum, maxLength."""
    errs: list[str] = []
    t = schema.get("type")
    if t and (not isinstance(value, _TYPES[t]) or (t in ("integer", "number") and isinstance(value, bool))):
        return [f"{path}: expected {t}"]
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: must be one of {schema['enum']}")
    if t == "string" and "maxLength" in schema and len(value) > schema["maxLength"]:
        errs.append(f"{path}: longer than {schema['maxLength']}")
    if t == "object":
        for r in schema.get("required", []):
            if r not in value:
                errs.append(f"{path}.{r}: required")
        for k, sub in schema.get("properties", {}).items():
            if k in value:
                errs += validate_schema(value[k], sub, f"{path}.{k}")
        if schema.get("additionalProperties") is False:
            errs += [f"{path}.{k}: not allowed" for k in value if k not in schema.get("properties", {})]
    return errs


def _obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


S = {"type": "string"}

# ---------------------------------------------------------------- built-ins
BUILTIN_SPECS = [
    ToolSpec("read_file", "1.0", "Read a UTF-8 text file from the workspace.", _obj({"path": S}, ["path"]),
             {"type": "string"}, frozenset({P.READ_WORKSPACE}), SideEffect.NONE, True, tests=("builtin",)),
    ToolSpec("write_file", "1.0", "Create or overwrite a text file in the workspace.",
             _obj({"path": S, "content": S}, ["path", "content"]), {"type": "string"},
             frozenset({P.WRITE_WORKSPACE}), SideEffect.LOCAL, True, tests=("builtin",)),
    ToolSpec("delete_file", "1.0", "Delete a file inside the workspace.", _obj({"path": S}, ["path"]),
             {"type": "string"}, frozenset({P.WRITE_WORKSPACE}), SideEffect.LOCAL, True, tests=("builtin",)),
    ToolSpec("list_files", "1.0", "List workspace files, optionally filtered by glob.", _obj({"glob": S}, []),
             {"type": "array"}, frozenset({P.READ_WORKSPACE}), SideEffect.NONE, True, tests=("builtin",)),
    ToolSpec("search_code", "1.0", "Search the code graph for relevant source.", _obj({"query": S}, ["query"]),
             {"type": "string"}, frozenset({P.READ_WORKSPACE}), SideEffect.NONE, True, tests=("builtin",)),
    ToolSpec("run_command", "1.0", "Run a command in the sandbox (cwd = workspace).",
             _obj({"command": S, "timeout_s": {"type": "number"}}, ["command"]), {"type": "object"},
             frozenset({P.EXEC_SANDBOX}), SideEffect.LOCAL, False, ExecutionLimits(timeout_s=120),
             tests=("builtin",)),
    ToolSpec("http_get", "1.0", "Fetch an allowlisted documentation URL (result is untrusted data).",
             _obj({"url": S}, ["url"]), {"type": "string"}, frozenset({P.NETWORK_PUBLIC}), SideEffect.NONE, True,
             ExecutionLimits(network=True, timeout_s=30), tests=("builtin",)),
]

_EXTRA_RULES: list[tuple[re.Pattern, Permission]] = [
    (re.compile(r"^(pip|pip3|uv|poetry|conda)\b.*\b(install|add)\b|-m\s+pip\s+install\b"), P.INSTALL_DEPENDENCY),
    (re.compile(r"^(npm|yarn|pnpm)\s+(install|add|i)\b"), P.INSTALL_DEPENDENCY),
    (re.compile(r"^(apt|apt-get|brew|choco|winget)\b"), P.SYSTEM_CONFIG),
    (re.compile(r"^git\s+push\b"), P.GIT_PUSH_REMOTE),
    (re.compile(r"^(curl|wget|Invoke-WebRequest)\b"), P.NETWORK_PUBLIC),
    (re.compile(r"^(rm|del|rmdir|Remove-Item)\b.*(-r|-rf|/s|-Recurse)"), P.DELETE_USER_FILES),
    (re.compile(r"^(sudo|su|chmod|chown|reg|setx|sc)\b"), P.SYSTEM_CONFIG),
]


def classify_command(command: str) -> set[Permission]:
    cmd = command.strip()
    if cmd.startswith(("python ", "python3 ", "py ")):
        rest = cmd.split(None, 1)[1] if " " in cmd else ""
        cmd = rest if rest.startswith("-m pip") else cmd
    # Commands run without a shell (argv list), so ; | && are not interpreted as chaining.
    return {perm for rx, perm in _EXTRA_RULES if rx.search(cmd)}


# ---------------------------------------------------------------- executor
@dataclass
class ApprovalRequest:
    id: str
    run_id: str
    task_id: str
    tool: str
    permissions: list[str]
    args: dict
    reasons: tuple[str, ...]


Approver = Callable[[ApprovalRequest], bool | None]  # True/False, or None = decide later
Handler = Callable[[dict, ToolCall], Awaitable[Any]]


class ToolExecutor:
    def __init__(self, db: Database, registry: SQLiteToolRegistry, events: EventLog, workspace: Path,
                 sandbox: LocalSandbox, *, approver: Approver | None = None,
                 policy: dict[Permission, Decision] | None = None,
                 code_search: Callable[[str, int], str] | None = None, research=None,
                 command_timeout_s: float = 120):
        self.db, self.registry, self.events, self.ws, self.sandbox = db, registry, events, workspace, sandbox
        self.approver, self.policy = approver, policy or dict(DEFAULT_POLICY)
        self.code_search, self.research, self.command_timeout_s = code_search, research, command_timeout_s
        self.handlers: dict[str, Handler] = {
            "read_file": self._read, "write_file": self._write, "delete_file": self._delete,
            "list_files": self._list, "search_code": self._search, "run_command": self._run,
            "http_get": self._http_get,
        }
        for s in BUILTIN_SPECS:
            self.registry.register_builtin(s)

    # -- approvals ------------------------------------------------------------
    def _approval_status(self, task_id: str, tool: str, args_hash: str) -> str | None:
        return self.db.scalar("SELECT status FROM approvals WHERE task_id=? AND tool=? AND args_hash=? "
                              "ORDER BY created_at DESC LIMIT 1", (task_id, tool, args_hash))

    def _request_approval(self, spec: ToolSpec, call: ToolCall, auth: AuthorizationResult,
                          perms: frozenset[Permission]) -> bool | None:
        ah = stable_hash(call.args)
        status = self._approval_status(call.task_id, spec.ref, ah)
        if status == "approved":
            return True
        if status == "denied":
            return False
        req = ApprovalRequest(new_id("APR"), call.run_id, call.task_id, spec.ref,
                              sorted(p.value for p in perms), call.args, auth.reasons)
        decision = self.approver(req) if self.approver else None
        st = {True: "approved", False: "denied", None: "pending"}[decision]
        if status != "pending":
            self.db.execute("INSERT INTO approvals(id, run_id, task_id, tool, permissions, args, args_hash, status, "
                            "created_at, decided_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (req.id, call.run_id, call.task_id, spec.ref, json.dumps(req.permissions),
                             redact(json.dumps(call.args)), ah, st, utcnow().isoformat(),
                             None if decision is None else utcnow().isoformat()))
        elif decision is not None:
            self.db.execute("UPDATE approvals SET status=?, decided_at=? WHERE task_id=? AND args_hash=? "
                            "AND status='pending'", (st, utcnow().isoformat(), call.task_id, ah))
        return decision

    def decide(self, approval_id: str, approve: bool) -> bool:
        cur = self.db.execute("UPDATE approvals SET status=?, decided_at=? WHERE id=? AND status='pending'",
                              ("approved" if approve else "denied", utcnow().isoformat(), approval_id))
        return cur.rowcount == 1

    # -- execution -------------------------------------------------------------
    async def execute(self, call: ToolCall) -> ToolResult:
        t0 = time.monotonic()
        spec = self.registry.get(call.tool)
        if spec is None:
            return self._log(call, None, ToolResult(call.call_id, False, error_type="unknown_tool",
                                                    error=f"no registered tool {call.tool!r}"), "deny", t0)
        call = dataclasses.replace(call, tool=spec.ref)
        errs = validate_schema(call.args, spec.input_schema)
        if errs:
            return self._log(call, spec, ToolResult(call.call_id, False, error_type="schema_violation",
                                                    error="; ".join(errs)), "deny", t0)
        perms = set(spec.permissions)
        if spec.name == "run_command":
            perms |= classify_command(call.args["command"])
        eff = dataclasses.replace(spec, permissions=frozenset(perms),
                                  limits=dataclasses.replace(spec.limits, network=P.NETWORK_PUBLIC in perms))
        key = call.idempotency_key or (call.default_idempotency_key() if spec.side_effect is SideEffect.EXTERNAL else None)
        if key:
            prev = self.db.one("SELECT output FROM tool_calls WHERE idempotency_key=? AND ok=1", (key,))
            if prev:  # replay instead of repeating an external side effect
                return ToolResult(call.call_id, True, json.loads(prev["output"]))
        auth = authorize(eff, call, self.policy)
        if auth.decision is Decision.REQUIRE_APPROVAL:
            ok = self._request_approval(spec, call, auth, frozenset(perms))
            if ok is None:
                return self._log(call, spec, ToolResult(call.call_id, False, error_type="approval_pending",
                                                        error="; ".join(auth.reasons)), "pending", t0)
            if not ok:
                return self._log(call, spec, ToolResult(call.call_id, False, error_type="permission_denied",
                                                        error="denied by user"), "deny", t0)
        elif auth.decision is Decision.DENY:
            return self._log(call, spec, ToolResult(call.call_id, False, error_type="permission_denied",
                                                    error="; ".join(auth.reasons)), "deny", t0)
        handler = self.handlers.get(spec.name) or self._external_handler(spec)
        self.events.emit("tool_started", run_id=call.run_id, task_id=call.task_id, agent=call.requested_by,
                         refs=[call.call_id], detail={"tool": call.tool})
        try:
            out = await asyncio.wait_for(handler(call.args, call), timeout=spec.limits.timeout_s + 30)
            res = ToolResult(call.call_id, True, out)
            if spec.name == "run_command" and isinstance(out, dict) and out.get("exit_code") != 0:
                res = ToolResult(call.call_id, False, out, "nonzero_exit",
                                 (out.get("stderr") or out.get("stdout") or "")[-2000:])
        except PathEscape as e:
            res = ToolResult(call.call_id, False, error_type="permission_denied", error=str(e))
        except asyncio.TimeoutError:
            res = ToolResult(call.call_id, False, error_type="timeout", error="tool timed out")
        except Exception as e:  # tool failure is a result, not a crash
            res = ToolResult(call.call_id, False, error_type=type(e).__name__, error=str(e)[:2000])
        out_s = json.dumps(res.output, default=str)
        if len(out_s) > spec.limits.max_output_bytes:
            res = dataclasses.replace(res, output=out_s[: spec.limits.max_output_bytes], output_truncated=True)
        return self._log(dataclasses.replace(call, idempotency_key=key), spec, res, "allow", t0)

    def _log(self, call: ToolCall, spec: ToolSpec | None, res: ToolResult, decision: str, t0: float) -> ToolResult:
        ms = int((time.monotonic() - t0) * 1000)
        self.db.execute("INSERT INTO tool_calls(id, run_id, task_id, tool, args, idempotency_key, requested_by, "
                        "decision, ok, error_type, output, duration_ms, at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (call.call_id, call.run_id, call.task_id, call.tool, redact(json.dumps(call.args)[:20000]),
                         call.idempotency_key, call.requested_by, decision, int(res.ok), res.error_type,
                         redact(json.dumps(res.output, default=str)[:20000]), ms, utcnow().isoformat()))
        self.events.emit("tool_call", run_id=call.run_id, task_id=call.task_id, agent=call.requested_by,
                         status="ok" if res.ok else (res.error_type or "error"), duration_ms=ms,
                         refs=[call.call_id], detail={"tool": call.tool, "decision": decision,
                                                      "error": (res.error or "")[:300]})
        return dataclasses.replace(res, usage=Usage(wall_ms=ms))

    # -- built-in handlers -----------------------------------------------------
    async def _read(self, a, c):
        return confine(self.ws, a["path"]).read_text(encoding="utf-8", errors="replace")

    async def _write(self, a, c):
        p = confine(self.ws, a["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(a["content"], encoding="utf-8", newline="\n")
        return f"wrote {len(a['content'])} chars to {a['path']}"

    async def _delete(self, a, c):
        p = confine(self.ws, a["path"])
        if p.is_dir():
            raise IsADirectoryError("delete_file only deletes files")
        p.unlink()
        return f"deleted {a['path']}"

    async def _list(self, a, c):
        pat = a.get("glob") or "*"
        out = []
        for p in sorted(self.ws.rglob("*")):
            rel = p.relative_to(self.ws).as_posix()
            if p.is_file() and not rel.startswith((".agentfw", ".git/")) and fnmatch.fnmatch(rel, pat):
                out.append(rel)
        return out[:2000]

    async def _search(self, a, c):
        return self.code_search(a["query"], 8000) if self.code_search else ""

    async def _run(self, a, c):
        t = min(float(a.get("timeout_s", self.command_timeout_s)), self.command_timeout_s)
        r = await asyncio.to_thread(self.sandbox.run, a["command"], t)
        return {"exit_code": r.exit_code, "stdout": r.stdout[-8000:], "stderr": r.stderr[-8000:],
                "timed_out": r.timed_out, "duration_ms": r.duration_ms}

    async def _http_get(self, a, c):
        if not self.research:
            raise RuntimeError("research engine not configured")
        res = await asyncio.to_thread(self.research.fetch, a["url"])
        return {"url": res["url"], "changed": res["changed"], "untrusted_text": res["text"][:6000]}

    def _external_handler(self, spec: ToolSpec) -> Handler:
        """Agent-created tools run as a subprocess: JSON args on stdin, JSON on stdout."""
        script = ToolFactory.script_path(self.ws, spec)

        async def run(args, call):
            r = await asyncio.to_thread(self.sandbox.run, [sys.executable, str(script)],
                                        spec.limits.timeout_s, json.dumps(args), spec.limits.network)
            if not r.ok:
                raise RuntimeError(r.stderr[-1000:] or f"exit {r.exit_code}")
            return json.loads(r.stdout or "null")
        return run


# ---------------------------------------------------------------- tool creation
class ToolFactory:
    """Tool Creation Engine: propose -> test in sandbox -> VALIDATED -> human approval -> REGISTERED.

    The proposing agent cannot grant itself permissions: registration checks
    the tool's permissions against the agent's own grants AND needs a human.
    """

    def __init__(self, registry: SQLiteToolRegistry, sandbox: LocalSandbox, workspace: Path, state_dir: Path):
        self.registry, self.sandbox, self.ws, self.state_dir = registry, sandbox, workspace, state_dir

    @staticmethod
    def script_path(workspace: Path, spec: ToolSpec) -> Path:
        return workspace / ".agentfw" / "tools" / f"{spec.name}_{spec.version.replace('.', '_')}.py"

    def propose(self, spec: ToolSpec, code: str, test_cases: list[dict], proposer: str) -> tuple[ToolSpec, list[str]]:
        """test_cases: [{"args": {...}, "expect_keys": [...]}]. Returns (spec, failures)."""
        spec = dataclasses.replace(spec, created_by=proposer, status=ToolStatus.DRAFT,
                                   tests=tuple(f"case{i}" for i in range(len(test_cases))))
        path = self.script_path(self.ws, spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
        failures = []
        for i, case in enumerate(test_cases):
            r = self.sandbox.run([sys.executable, str(path)], spec.limits.timeout_s, json.dumps(case["args"]))
            if not r.ok:
                failures.append(f"case{i}: exit {r.exit_code}: {r.stderr[-300:]}")
                continue
            try:
                out = json.loads(r.stdout)
            except json.JSONDecodeError:
                failures.append(f"case{i}: output is not JSON")
                continue
            errs = validate_schema(out, spec.output_schema)
            missing = [k for k in case.get("expect_keys", []) if not isinstance(out, dict) or k not in out]
            if errs or missing:
                failures.append(f"case{i}: {errs or ''} missing {missing}")
        if not failures and test_cases:
            spec = dataclasses.replace(spec, status=ToolStatus.VALIDATED)
        self.registry.save_draft(spec)
        return spec, failures
