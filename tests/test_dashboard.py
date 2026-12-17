"""Authenticated dashboard API, multi-project isolation and run telemetry."""
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from agentfw.demo import OBJECTIVE
from agentfw.interface.api import Projects, make_handler


class DashboardTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.projects = Projects(self.root)
        self.addCleanup(self.projects.close)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        self.srv.RequestHandlerClass = make_handler(self.projects, "unit-test", self.srv.server_port)
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.app = self.projects.create("first")

    def request(self, path, body=None, project="first", expected=200):
        req = urllib.request.Request(f"http://127.0.0.1:{self.srv.server_port}/api/{path}",
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"X-Agentfw-Token": "unit-test", "Content-Type": "application/json",
                                              "X-Agentfw-Project": project})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as e:
            response = e
        with response:
            payload = json.loads(response.read())
            self.assertEqual(response.status, expected, payload)
            return payload

    def wait_for_worker(self):
        with self.app.lock:
            threads = list(self.app.active.values())
        for t in threads:
            t.join(timeout=30)
            self.assertFalse(t.is_alive())

    def test_project_labels_survive_restart_without_moving_files_or_history(self):
        folder = self.root / "first"
        (folder / "notes.txt").write_text("keep")
        rid = self.app.reader.queue_run(OBJECTIVE, self.app.reader.cfg)
        self.assertEqual(self.request("projects")["labels"], {"first": "first"})
        label = 'Build & Ship "v2" 🚀'
        created = self.request("projects", {"name": "second", "display_name": label}, expected=201)
        self.assertEqual(created, {"project": "second", "display_name": label})
        self.request("projects/rename", {"name": "  " + label + "  "})
        self.assertEqual(self.request("projects")["labels"], {"first": label, "second": label})
        self.request("projects/rename", {"name": "Personal"})
        self.assertEqual(self.request("dashboard", project="second")["project_name"], label)
        self.assertEqual(self.request("dashboard")["runs"][0]["id"], rid)
        self.assertEqual(self.request("file?path=notes.txt")["text"], "keep")
        reopened = Projects(self.root)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.get("first").project_name, "Personal")
        self.assertEqual(reopened.get("second").project_name, label)
        self.assertEqual(reopened.get("first").reader.project_id, self.app.reader.project_id)

    def test_project_name_validation(self):
        for bad in ["", "  ", "a\nb", "x" * 81, 42, []]:
            self.request("projects/rename", {"name": bad}, expected=400)
            self.request("projects", {"name": "unused", "display_name": bad}, expected=400)
        self.assertFalse((self.root / "unused").exists())
        self.request("projects/rename", {"name": "Other"}, project="unknown", expected=404)
        self.assertEqual(self.request("dashboard")["project_name"], "first")

    def test_projects_are_scoped(self):
        self.request("projects", {"name": "../escape"}, expected=400)
        self.request("projects", {"name": "second"}, expected=201)
        self.request("projects", {"name": "second"}, expected=409)
        self.assertEqual(set(self.request("projects")["projects"]), {"first", "second"})
        self.request("dashboard", project="../first", expected=404)
        (self.root / "first" / "inside.txt").write_text("workspace")
        self.request("file?path=inside.txt", project="second", expected=404)
        self.assertEqual(self.request("file?path=inside.txt")["text"], "workspace")
        self.request("file?path=.ENV", expected=403)
        self.request("runs", {"objective": OBJECTIVE, "workers": -1}, expected=400)
        self.request("approvals/test", {"approve": "false"}, expected=400)

    @patch.dict(os.environ, {"MINMAX_API_KEY": "private-test-value"}, clear=True)
    @patch("agentfw.models.providers.nim_catalogue", return_value=["moonshotai/kimi-k3.1-pro"])
    def test_nim_model_selection(self, _):
        models = self.request("dashboard")["nim_models"]
        self.assertEqual(len(models), 3)
        catalog = self.request("models")["preferred"]
        self.assertNotIn("private-test-value", json.dumps(catalog))
        self.assertEqual({m["id"] for m in catalog if m["credential"] == "MINMAX_API_KEY"}, set(models))
        payload = {"objective": OBJECTIVE, "provider": "nim"}
        for invalid in ["nvidia/nemotron-3-ultra-550b-a55b", "unknown", []]:
            self.request("runs", dict(payload, model=invalid), expected=400)
        with patch("agentfw.control.orchestrator.providers_from_config", side_effect=RuntimeError("offline")):
            rid = self.request("runs", dict(payload, model="kimi-k3.1-pro"), expected=202)["run_id"]
            self.wait_for_worker()
            self.assertEqual(self.request("dashboard")["runs"][0]["model"], "moonshotai/kimi-k3.1-pro")
            self.request(f"runs/{rid}/resume", {}, expected=202)
            self.wait_for_worker()
        self.assertEqual(self.request(f"runs/{rid}/dashboard")["settings"]["model"], "moonshotai/kimi-k3.1-pro")

    def test_dashboard_matches_execution(self):
        with patch("agentfw.control.orchestrator.Orchestrator.scan_environment", return_value={}):
            res = self.request("runs", {"objective": OBJECTIVE, "provider": "demo", "workers": 2}, expected=202)
            self.wait_for_worker()
        rid = res["run_id"]
        run = self.request("dashboard")["runs"][0]
        self.assertEqual((run["id"], run["status"], run["done"], run["total"]), (rid, "completed", 2, 2))
        snapshot = self.request(f"runs/{rid}/dashboard")
        self.assertEqual(len(snapshot["tools"]), snapshot["metrics"]["tool_calls"])
        self.assertEqual(len(snapshot["tasks"][0]["attempts"]), 2)
        self.assertEqual(snapshot["settings"]["max_workers"], 2)
        self.assertEqual(snapshot["pending"], [])
        self.assertTrue(snapshot["requirements"]["requirements"])
        self.assertEqual(sum(r["input"] for r in snapshot["usage"]), snapshot["metrics"]["tokens_in"])
        self.assertEqual(self.request("usage"), snapshot["usage"])
        self.assertTrue(any(c["action"] == "integration_check" for c in snapshot["checks"]))
        write = next(t for t in snapshot["tools"] if t["tool"].startswith("write_file"))
        self.assertNotIn("content", self.request(f"runs/{rid}/tools/{write['id']}")["args"])
        self.request(f"runs/other/tools/{write['id']}", expected=404)
        self.request(f"runs/{rid}/resume", {}, expected=400)

    def test_startup_errors_and_stale_history(self):
        with patch("agentfw.control.orchestrator.providers_from_config", side_effect=RuntimeError("offline")):
            rid = self.request("runs", {"objective": OBJECTIVE}, expected=202)["run_id"]
            self.wait_for_worker()
        snapshot = self.request(f"runs/{rid}/dashboard")
        self.assertEqual(snapshot["run"]["status"], "failed")
        self.assertIn("offline", snapshot["outcome"])
        key = self.app.reader.queue_run(OBJECTIVE, self.app.reader.cfg)
        self.app.reader.db.execute("UPDATE runs SET created_at='2020-01-01T00:00:00+00:00' WHERE id=?", (key,))
        self.assertTrue(next(r for r in self.request("runs") if r["id"] == key)["stale"])

    def test_parallel_operations_are_tracked_individually(self):
        o = self.app.reader
        rid = o.queue_run(OBJECTIVE, o.cfg)
        o.events.emit("model_requested", run_id=rid, task_id="a", agent="worker", model="small")
        o.events.emit("model_requested", run_id=rid, task_id="b", agent="worker", model="big")
        o.events.emit("model_call", run_id=rid, task_id="b", agent="worker")
        o.events.emit("tool_started", run_id=rid, task_id="b", agent="worker-2", detail={"tool": "run_command"})
        pending = self.request(f"runs/{rid}/dashboard")["pending"]
        self.assertEqual({(p["task_id"], p["action"]) for p in pending},
                         {("a", "model_requested"), ("b", "tool_started")})
        o.events.emit("transition", run_id=rid, task_id="a")
        o.events.emit("tool_call", run_id=rid, task_id="b", agent="worker-2")
        self.assertEqual(self.request(f"runs/{rid}/dashboard")["pending"], [])
