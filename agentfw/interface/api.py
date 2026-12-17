"""Local web UI + JSON API (standard library only).

    python -m agentfw -w ./myproject serve [--port 8765]

Security model (the API can start runs that execute code, so it is locked down):
- binds to 127.0.0.1 only;
- every /api request needs the per-session token printed at startup (the UI
  reads it once from the URL, then keeps it in sessionStorage);
- the Host header must be 127.0.0.1/localhost (blocks DNS-rebinding attacks);
- POST bodies must be application/json (blocks cross-site form posts);
- file viewing is confined to the workspace and never shows .env or .agentfw.

Routes (all JSON, under /api): runs, runs/{id}, runs/{id}/events?after=N, POST runs,
POST runs/{id}/resume, approvals, POST approvals/{id}, ideas, POST ideas/{id},
files, file?path=, graph, impact?symbol=, learn, tools, env, models.
"""
from __future__ import annotations

import asyncio
import json
import re
import secrets
import sqlite3
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..infra.config import Config
from ..infra.events import redact
from ..contracts.common import utcnow
from ..models.catalog import CATALOG, NIM_PREFERRED, SHARED_MODELS, canonical_model
from ..models.providers import nim_configured, nim_key_env
from . import dashboard

UI_FILE = Path(__file__).with_name("ui") / "index.html"


def _project_name(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 80 or not value.isprintable():
        raise ValueError("Enter a project name using 1 to 80 printable characters.")
    return value.strip()


def _label(row, folder):
    if row:
        if "display_name" in row.keys() and row["display_name"]:
            return row["display_name"]
        if row["name"] and row["name"] != "default":
            return row["name"]
    return folder


def _stored_label(path):
    """List unopened workspaces without starting agents or migrating their databases."""
    uri = (path / ".agentfw" / "state.db").as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=0.2)) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM projects WHERE workspace=? COLLATE NOCASE", (str(path),)).fetchone()
            return _label(row, path.name)
    except sqlite3.Error:
        return path.name


class App:
    """Shared state for the server: one read-side orchestrator plus background run threads."""

    def __init__(self, workspace: str):
        from ..control.orchestrator import Orchestrator
        self.workspace = workspace
        self.reader = Orchestrator(Config.load(workspace), providers=[])
        self.active: dict[str, threading.Thread] = {}
        self.lock = threading.Lock()

    @property
    def project_name(self):
        row = self.reader.db.one("SELECT * FROM projects WHERE id=?", (self.reader.project_id,))
        return _label(row, self.reader.cfg.workspace.name)

    def rename(self, name):
        name = _project_name(name)
        self.reader.db.execute("UPDATE projects SET display_name=? WHERE id=?", (name, self.reader.project_id))
        return name

    def start_run(self, objective: str, provider: str | None, run_id: str | None = None,
                  workers: int | None = None, model: str | None = None) -> str:
        from ..control.orchestrator import Orchestrator

        def work():
            o = None
            try:
                o = Orchestrator(cfg)
                asyncio.run(o.resume(key) if run_id else o.start_run(objective, queued_id=key))
            except Exception as exc:
                self.reader.events.emit("run_error", run_id=key, status="error",
                                        detail={"reason": redact(str(exc))[:500]})
                self.reader.db.execute("UPDATE runs SET status='failed', finished_at=? WHERE id=?",
                                       (utcnow().isoformat(), key))
            finally:
                if o:
                    o.close()
                with self.lock:
                    self.active.pop(key, None)

        with self.lock:
            if self.active:
                raise RuntimeError("A run is already active in this workspace.")
            saved = {}
            if run_id:
                row = self.reader.db.one("SELECT status,config FROM runs WHERE id=?", (run_id,))
                if not row or row["status"] == "completed":
                    raise ValueError("This run cannot be resumed.")
                saved = json.loads(row["config"])
            cfg = Config.load(self.workspace, provider=provider or saved.get("provider"),
                              max_workers=workers or saved.get("max_workers"), model=saved.get("model", model))
            key = run_id or self.reader.queue_run(objective, cfg)
            thread = threading.Thread(target=work, daemon=True)
            self.active[key] = thread
            thread.start()
        return key

    def files(self) -> list[dict]:
        ws = self.reader.cfg.workspace
        out = []
        for p in sorted(ws.rglob("*")):
            rel = p.relative_to(ws).as_posix()
            if p.is_file() and not _hidden(rel):
                out.append({"path": rel, "size": p.stat().st_size})
        return out[:3000]

    def file(self, rel: str) -> dict:
        from ..execution.sandbox import confine
        if _hidden(rel):
            raise PermissionError("that file is not viewable")
        p = confine(self.reader.cfg.workspace, rel)
        if _hidden(p.relative_to(self.reader.cfg.workspace).as_posix()):
            raise PermissionError("that file is not viewable")
        if not p.is_file():
            raise FileNotFoundError("no such file")
        with p.open("rb") as f:
            data = f.read(400_000)
        return {"path": rel, "text": data.decode("utf-8", "replace"), "truncated": p.stat().st_size > 400_000}


def _hidden(rel: str) -> bool:
    parts = rel.replace(chr(92), "/").casefold().split("/")
    return any(x in (".agentfw", ".git", "__pycache__", "node_modules") for x in parts) or \
        parts[-1].startswith(".env")


class Projects:
    """Expose only immediate project folders with their own state database."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.lock = threading.Lock()
        self.apps = {}
        self.paths = {}
        for p in self.root.iterdir():
            db = p / ".agentfw" / "state.db"
            if (p.is_dir() and not p.name.startswith(".") and p.resolve() == p
                    and db.is_file() and db.resolve() == db):
                self.paths[p.name] = p

    def get(self, name):
        with self.lock:
            if name not in self.paths:
                raise KeyError(name)
            if name not in self.apps:
                self.apps[name] = App(str(self.paths[name]))
            return self.apps[name]

    def create(self, name, display_name=None):
        if display_name is not None:
            display_name = _project_name(display_name)
        if (not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 _-]{0,62}", name)
                or Path(name).is_reserved()):
            raise ValueError("Use up to 63 letters, digits, spaces, hyphens or underscores.")
        with self.lock:
            path = self.root / name
            path.mkdir()
            self.paths[name] = path
        app = self.get(name)
        if display_name:
            app.rename(display_name)
        return app

    def close(self):
        for app in self.apps.values():
            app.reader.close()


def make_handler(server: App | Projects, token: str, port: int):
    multiple = isinstance(server, Projects)
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, obj, ctype: str = "application/json") -> None:
            body = obj if isinstance(obj, bytes) else json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if ctype.startswith("text/html"):
                self.send_header("Content-Security-Policy",
                                 "default-src 'self'; script-src 'self'; "
                                 "style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _guard(self) -> bool:
            if self.headers.get("Host") not in allowed_hosts:
                self._send(403, {"error": "bad host"})
                return False
            if urlparse(self.path).path not in ("/", "/app.js", "/app.css") and not secrets.compare_digest(
                    self.headers.get("X-Agentfw-Token", ""), token):
                self._send(401, {"error": "missing or wrong token; open the URL printed by `serve`"})
                return False
            return True

        def do_GET(self):
            if not self._guard():
                return
            u = urlparse(self.path)
            parts, q = [p for p in u.path.split("/") if p], parse_qs(u.query)
            try:
                if not parts:
                    return self._send(200, UI_FILE.read_bytes(), "text/html; charset=utf-8")
                if u.path in ("/app.css", "/app.js"):
                    kind = "text/css" if u.path.endswith("css") else "text/javascript"
                    return self._send(200, UI_FILE.with_name(parts[0]).read_bytes(), kind + "; charset=utf-8")
                if parts[0] != "api":
                    return self._send(404, {"error": "not found"})
                r = parts[1:]
                if r == ["projects"]:
                    if multiple:
                        with server.lock:
                            names = list(server.paths)
                        names.sort(key=lambda name: (server.paths[name] / ".agentfw" / "state.db").stat().st_mtime,
                                   reverse=True)
                        labels = {name: _stored_label(server.paths[name]) for name in names}
                    else:
                        names = [server.reader.cfg.workspace.name]
                        labels = {names[0]: server.project_name}
                    return self._send(200, {"projects": names, "multiple": multiple, "labels": labels})
                app = server.get(self.project()) if multiple else server
                o = app.reader
                if r == ["dashboard"]:
                    models = dict.fromkeys((*SHARED_MODELS, *NIM_PREFERRED))
                    return self._send(200, {"runs": dashboard.run_list(app), "approvals": o.pending_approvals(),
                                            "project_name": app.project_name,
                                            "provider": o.cfg.provider, "workers": o.cfg.max_workers,
                                            "model": canonical_model(o.cfg.model or ""),
                                            "nim_models": [m for m in models if nim_configured(m)],
                                            "sandbox": o.cfg.sandbox, "rpm": o.cfg.nim_rpm})
                if r == ["usage"]:
                    return self._send(200, dashboard.usage(o.db))
                if r == ["runs"]:
                    return self._send(200, dashboard.run_list(app))
                if len(r) == 3 and r[0] == "runs" and r[2] == "dashboard":
                    return self._send(200, dashboard.snapshot(app, r[1]))
                if len(r) == 4 and r[0] == "runs" and r[2] == "tools":
                    return self._send(200, dashboard.tool_detail(o.db, r[1], r[3]))
                if len(r) == 2 and r[0] == "runs":
                    return self._send(200, o.status(r[1]))
                if len(r) == 3 and r[0] == "runs" and r[2] == "events":
                    after = int((q.get("after") or ["0"])[0])
                    rows = o.db.query("SELECT rowid AS n, * FROM events WHERE run_id=? AND rowid>? ORDER BY rowid "
                                      "LIMIT 500", (r[1], after))
                    return self._send(200, [dict(x) for x in rows])
                if r == ["approvals"]:
                    return self._send(200, o.pending_approvals())
                if r == ["ideas"]:
                    return self._send(200, o.innovation.list())
                if r == ["files"]:
                    return self._send(200, app.files())
                if r == ["file"]:
                    return self._send(200, app.file((q.get("path") or [""])[0]))
                if r == ["graph"]:
                    if o.code:
                        o.code.refresh()
                    return self._send(200, {**o.graph.stats(o.project_id),
                                            "unused": o.code.unused_functions() if o.code else []})
                if r == ["impact"]:
                    if not o.code:
                        return self._send(400, {"error": "code intelligence is off"})
                    o.code.refresh()
                    return self._send(200, o.code.impacted((q.get("symbol") or [""])[0]))
                if r == ["learn"]:
                    return self._send(200, {c: [s.__dict__ | {"score": round(s.score, 3)} for s in o.router.stats(c)]
                                            for c in ("worker", "evaluator", "planner")})
                if r == ["tools"]:
                    return self._send(200, [{"ref": t.ref, "status": t.status.value, "side_effect": t.side_effect.value,
                                             "permissions": sorted(p.value for p in t.permissions)}
                                            for t in o.registry.list()])
                if r == ["env"]:
                    row = o.db.scalar("SELECT snapshot FROM environment WHERE project_id=?", (o.project_id,))
                    env = json.loads(row) if row else o.scan_environment()
                    env.pop("python_packages", None)
                    return self._send(200, env)
                if r == ["models"]:
                    from ..models.providers import nim_catalogue
                    cat = nim_catalogue(5)
                    return self._send(200, {"preferred": [
                        {"id": m, "tier": CATALOG[m].tier, "available": m in cat if cat is not None else None,
                         "credential": nim_key_env(m) if nim_configured(m) else None}
                        for m in NIM_PREFERRED]})
                self._send(404, {"error": "not found"})
            except ValueError as e:
                self._send(400, {"error": str(e)})
            except KeyError as e:
                self._send(404, {"error": f"unknown id {e}"})
            except PermissionError as e:
                self._send(403, {"error": str(e)})
            except FileNotFoundError:
                self._send(404, {"error": "no such file"})

        def project(self):
            from urllib.parse import unquote
            return unquote(self.headers.get("X-Agentfw-Project", ""))

        def do_POST(self):
            if not self._guard():
                return
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._send(415, {"error": "send application/json"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 <= n <= 1_000_000:
                    return self._send(413, {"error": "Invalid request size"})
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad json"})
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            if not isinstance(body, dict) or parts[:1] != ["api"]:
                return self._send(400, {"error": "invalid request"})
            r = parts[1:]
            try:
                if multiple and r == ["projects"]:
                    name = body.get("name", "")
                    if isinstance(name, str):
                        name = name.strip()
                    app = server.create(name, body.get("display_name"))
                    return self._send(201, {"project": name, "display_name": app.project_name})
                app = server.get(self.project()) if multiple else server
                if r == ["projects", "rename"]:
                    return self._send(200, {"display_name": app.rename(body.get("name"))})
                o = app.reader
                resume = len(r) == 3 and r[0] == "runs" and r[2] == "resume"
                if r == ["runs"] or resume:
                    obj = str(body.get("objective", "")).strip()
                    if not resume and len(obj) < 5:
                        raise ValueError("Describe the objective in at least five characters.")
                    provider, workers = body.get("provider"), body.get("workers")
                    if provider not in (None, "auto", "nim", "ollama", "demo"):
                        raise ValueError("Unknown provider.")
                    if workers is not None and (type(workers) is not int or not 1 <= workers <= 16):
                        raise ValueError("Select 1 to 16 workers.")
                    model = body.get("model")
                    if model is not None:
                        if resume or provider != "nim" or not isinstance(model, str):
                            raise ValueError("Select a model when starting a new NVIDIA NIM run.")
                        model = canonical_model(model)
                        if model and (model not in NIM_PREFERRED or not nim_configured(model)):
                            raise ValueError("Select a supported NIM chat model with a configured key.")
                    rid = app.start_run(obj, provider, r[1] if resume else None, workers, model)
                    return self._send(202, {"run_id": rid, "resumed" if resume else "started": True})
            except KeyError:
                return self._send(404, {"error": "Unknown project."})
            except (RuntimeError, FileExistsError) as e:
                return self._send(409, {"error": str(e)})
            except (ValueError, OSError) as e:
                return self._send(400, {"error": str(e)})
            if len(r) == 2 and r[0] == "approvals":
                if type(body.get("approve")) is not bool:
                    return self._send(400, {"error": "Approval requires a boolean."})
                return self._send(200, {"recorded": o.executor.decide(r[1], body["approve"])})
            if len(r) == 2 and r[0] == "ideas":
                try:
                    o.innovation.set_status(r[1], str(body.get("status")))
                except ValueError:
                    return self._send(400, {"error": "status must be proposed|experimenting|accepted|rejected"})
                return self._send(200, {"ok": True})
            self._send(404, {"error": "not found"})

        def log_message(self, *a):
            pass

    return H


def serve(workspace: str, port: int = 8765, open_browser: bool = True, projects: bool = False) -> None:
    token = secrets.token_urlsafe(24)
    app = Projects(workspace) if projects else App(workspace)
    srv = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    port = srv.server_port
    srv.RequestHandlerClass = make_handler(app, token, port)
    url = f"http://127.0.0.1:{port}/?token={token}"
    print(f"agentfw UI: {url}\n(keep this URL private: it can start runs. Ctrl+C to stop)", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        if projects:
            app.close()
        else:
            app.reader.close()
