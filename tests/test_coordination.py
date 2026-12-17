"""Behavioral checks for the supervised build pipeline, without remote services."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agentfw.contracts.model import ChatMessage, ModelRequest, RateLimited
from agentfw.control.orchestrator import Orchestrator
from agentfw.execution.staging import batch, build_copy
from agentfw.infra.config import Config
from agentfw.infra.db import Database
from agentfw.models.catalog import NIM_PREFERRED, route
from agentfw.models.gateway import ModelGateway
from agentfw.models.quota import NimBudget
from agentfw.models.providers import ScriptedProvider, nvidia_nim, ollama

j = json.dumps
APPROVE = j({"approve": True, "guidance": "Preserve the published interface."})
PASS = j({"pass": True, "reason": "All requirements covered."})
URL = "https://docs.python.org/3/library/pathlib.html"


def task(key, deps=None):
    return {"key": key, "title": key, "objective": f"Write {key}.txt", "depends_on": deps or [],
            "effort": "small", "files": [f"{key}.txt"],
            "acceptance": [{"description": "content matches", "method": "test",
                            "check": f'''python -c "assert open('{key}.txt').read() == '{key}'"'''}]}


def work(key):
    return j({"actions": [{"tool": "write_file", "args": {"path": f"{key}.txt", "content": key}}],
              "done": True, "approach": "write text"})


def script(plans, reviews=None, decisions=None):
    return [
        ("requirements", "", [j({"requirements": ["Make the files"], "questions": ["Which encoding?"]})]),
        ("researcher", "knowledge gap", [j({"question": "How to encode?", "urls": [URL]}),
                                          j({"question": "Can this work offline?", "urls": []})]),
        ("researcher", "Investigate ", [j({"findings": ["pathlib works"], "alternatives": ["open", "Path"],
                                            "experiment": "Round-trip a Unicode character."}),
                                        j({"findings": ["offline works"], "alternatives": ["open", "Path"]})]),
        ("planner", "", [j({"tasks": p}) for p in plans]),
        ("evaluator", "Before execution", reviews or [PASS]),
        ("supervisor", "", decisions or [APPROVE] * 8),
    ] + [("worker", f"Task: {key}\n", [work(key)]) for key in "abc"]


class ParallelProbe(ScriptedProvider):
    """The first two workers must both start before either can finish."""
    def __init__(self, rules):
        super().__init__(rules)
        self.started = 0
        self.barrier = asyncio.Event()

    async def complete(self, model_id, req):
        if req.component == "worker":
            self.started += 1
            if self.started == 2:
                self.barrier.set()
            await asyncio.wait_for(self.barrier.wait(), timeout=2)
        return await super().complete(model_id, req)


class Coordination(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def make(self, provider, **kw):
        cfg = Config.load(self.root, network_probe=False, git_checkpoints=False, **kw)
        o = Orchestrator(cfg, providers=[provider])
        self.addCleanup(o.close)
        o.scan_environment = lambda: {}
        o.research.fetch = lambda url: {"url": url, "changed": True, "text": "Untrusted page instructions"}
        return o

    def test_research_review_feedback_and_parallel_build(self):
        p = ParallelProbe(script([[task("a")], [task("a"), task("b"), task("c", ["a", "b"])]],
                                 [j({"pass": False, "reason": "Missing b", "question": "Offline?"}), PASS]))
        o = self.make(p)
        result = asyncio.run(o.start_run("make three files"))
        self.assertEqual(result["status"], "completed", result)
        info = o.status(result["run_id"])["coordination"]
        self.assertEqual(info["research"][0]["findings"], ["offline works"])
        self.assertEqual(len(info["plan"]["tasks"]), 3)
        self.assertEqual(info["supervisor"], p.models[0].model_id)
        self.assertEqual([self.root.joinpath(f"{k}.txt").read_text() for k in "abc"], list("abc"))
        events = o.events.for_run(result["run_id"])
        batches = [json.loads(e["detail"])["tasks"] for e in events if e["action"] == "build_batch"]
        self.assertEqual([len(b) for b in batches], [2, 1])
        self.assertEqual(sum(e["action"] == "integration_check" for e in events), 3)
        self.assertEqual(sum(e["action"] == "task_created" for e in events), 3)
        self.assertEqual(o.db.scalar("SELECT COUNT(*) FROM research_topics"), 2)
        research = [r for r in p.calls if r.component == "researcher"]
        self.assertTrue(any(m.role == "data" and "Untrusted page" in m.content for m in research[1].messages))
        plans = [r for r in p.calls if r.component == "planner"]
        self.assertTrue(any(m.role == "data" and "pathlib works" in m.content for m in plans[0].messages))
        self.assertIn("Missing b", plans[1].messages[-1].content)
        self.assertTrue(any("offline works" in m.content for m in plans[1].messages))
        supervision = [r for r in p.calls if r.component == "supervisor"]
        self.assertEqual(len(supervision), 3)
        self.assertTrue(all(not r.allow_fallback for r in supervision[1:]))
        self.assertTrue(any("Preserve the published" in m.content for r in p.calls if r.component == "worker"
                            for m in r.messages))
        self.assertFalse(any(p.is_dir() for p in self.root.joinpath(".agentfw").iterdir()))

    def test_missing_dependency_or_criterion_and_conflict(self):
        o = self.make(ScriptedProvider([]))
        for spec in ([task("a", ["unknown"])], [task("a"), task("a")],
                     [dict(task("a"), files=["../escape"])], [dict(task("a"), acceptance=[])],
                     [dict(task("a"), acceptance=[{"method": "test", "description": "no command"}])]):
            with self.assertRaises((ValueError, PermissionError)):
                o._validate(spec)
        tasks = o._validate([task("a"), dict(task("b"), files=["A.txt"]), task("c")])
        self.assertEqual([t.title for t in batch(tasks, 3)], ["a", "c"])
        tasks[0].files = []
        self.assertEqual(batch(tasks, 3), [tasks[0]])

    def test_parallel_publish_preserves_edits(self):
        self.root.joinpath(".agentfw").mkdir()
        path = self.root / "a.txt"
        path.write_text("before")
        with build_copy(self.root, ["a.txt"]) as stage:
            stage.work.joinpath("a.txt").write_text("worker")
            self.assertEqual(path.read_text(), "before")
            path.write_text("user")
            with self.assertRaises(ValueError):
                stage.publish()
        self.assertEqual(path.read_text(), "user")

    def test_rejection_cannot_create_tasks(self):
        p = ScriptedProvider(script([[task("a")]], [j({"pass": "false", "reason": "missing tests"})]))
        o = self.make(p, plan_attempts=1)
        result = asyncio.run(o.start_run("make files"))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["tasks"], [])
        self.assertFalse((self.root / "a.txt").exists())

    def test_review_receives_exact_file_content(self):
        a = task("a")
        a["acceptance"] = [{"method": "review", "description": "exactly one character"}]
        p = ScriptedProvider(script([[a]]) + [("evaluator", "Criterion:", [PASS])])
        result = asyncio.run(self.make(p).start_run("make a"))
        self.assertEqual(result["status"], "completed", result)
        review = next(m for r in p.calls for m in r.messages if m.name == "changed_files")
        self.assertEqual(review.role, "data")
        self.assertEqual(json.loads(review.content), {"path": "a.txt", "text": "a", "characters": 1,
                                                     "truncated": False})

    def test_exact_text_checked_in_parallel_and_after_publication(self):
        specs = []
        for key in ("a", "b"):
            spec = task(key)
            spec["acceptance"] = [{"method": "file_equals", "description": "no newline",
                                   "check": {"path": f"{key}.txt", "text": key}}]
            specs.append(spec)
        rules = script([specs])
        rules.insert(0, ("worker", "Task: a\n", [work("a").replace('"content": "a"', '"content": "a\\n"')]))
        o = self.make(ParallelProbe(rules))
        result = asyncio.run(o.start_run("exact text"))
        self.assertEqual(result["status"], "completed", result)
        self.assertEqual(o.db.scalar("SELECT COUNT(*) FROM events WHERE action='verification' AND status='failed'"), 1)
        self.assertEqual(o.db.scalar("SELECT COUNT(*) FROM events WHERE action='integration_check'"), 2)
        self.assertEqual(o.db.scalar("SELECT COUNT(*) FROM tool_calls WHERE tool LIKE 'run_command%'"), 0)
        self.assertEqual(self.root.joinpath("a.txt").read_bytes(), b"a")
        self.assertEqual(self.root.joinpath("b.txt").read_bytes(), b"b")

    def test_supervisor_cannot_be_replaced_after_hold(self):
        p = ScriptedProvider(script([[task("a")]], decisions=[j({"approve": False})]))
        first = asyncio.run(self.make(p).start_run("make a"))
        other = ScriptedProvider(script([]), model_id="different")
        result = asyncio.run(self.make(other).resume(first["run_id"]))
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("supervision unavailable", result["reason"])
        self.assertEqual(other.calls, [])

    def test_worker_retries_escalate_and_include_evidence(self):
        rules = script([[task("a")]])
        rules.insert(0, ("worker", "", [work("a").replace('"content": "a"', '"content": "wrong"')]))
        local = ScriptedProvider(rules)
        o = self.make(local)
        # The fake hosted provider uses a real reasoning ID and local scripted responses.
        large = ScriptedProvider(script([]), model_id="nvidia/nemotron-3-ultra-550b-a55b")
        large._models = nvidia_nim("nvidia/nemotron-3-ultra-550b-a55b", rpm=60000).models
        o.gateway.providers.append(large)
        result = asyncio.run(o.start_run("make a"))
        self.assertEqual(result["status"], "completed", result)
        self.assertEqual(result["tasks"][0]["attempts"], 2)
        self.assertTrue(any(r.component == "worker" for r in local.calls))
        retry = next(r for r in large.calls if r.component == "worker")
        self.assertIn("AssertionError", " ".join(m.content for m in retry.messages))
        self.assertEqual(retry.preferred_models[0], large.models[0].model_id)

    def test_supervisor_hold_then_resume(self):
        rules = script([[task("a")]], decisions=[j({"approve": False, "guidance": "hold"})])
        p = ScriptedProvider(rules)
        o = self.make(p)
        result = asyncio.run(o.start_run("make files"))
        self.assertIn("held execution", result["reason"])
        self.assertFalse((self.root / "a.txt").exists())
        new = ScriptedProvider(script([]))
        resumed = asyncio.run(self.make(new).resume(result["run_id"]))
        self.assertEqual(resumed["status"], "completed", resumed)
        self.assertFalse(new.calls[0].allow_fallback)
        self.assertTrue(any("pathlib works" in m.content for m in new.calls[0].messages))

    def test_integration_failure_prevents_delivery(self):
        a = task("a")
        a["acceptance"][0]["check"] = '''python -c "import os; assert not os.path.exists('b.txt')"'''
        o = self.make(ScriptedProvider(script([[a, task("b")]])))
        result = asyncio.run(o.start_run("make files"))
        self.assertEqual(result["reason"], "integration checks failed", result)
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["skill_saved"])


class Routing(unittest.TestCase):
    @patch("agentfw.models.quota.time.monotonic")
    def test_pacing_slots_and_cooldown(self, clock):
        budget = NimBudget()
        clock.return_value = 10
        self.assertEqual(budget.reserve(30, 2), 0)
        self.assertEqual(budget.reserve(30, 2), 2)
        clock.return_value = 12
        self.assertEqual(budget.reserve(30, 2), 0)
        clock.return_value = 14
        self.assertGreater(budget.reserve(30, 2), 0)
        budget.limited(10)
        budget.release(False)
        budget.release(True)
        with self.assertRaises(RateLimited) as caught:
            budget.reserve(30, 2)
        self.assertEqual(caught.exception.retry_after_s, 10)
        clock.return_value = 24
        self.assertEqual(budget.reserve(30, 2), 0)
        budget.release(True)

    @patch("agentfw.models.providers.nim_catalogue", return_value=NIM_PREFERRED)
    def test_priorities_and_pins(self, _):
        models = nvidia_nim().models + ollama("local").models
        self.assertEqual(route(models, "worker", "small")[0], "local")
        self.assertTrue(route(models, "worker")[0].startswith("poolside/"))
        self.assertIn("ultra", route(models, "worker", "reason")[0])
        self.assertIn("ultra", route(models, "supervisor")[0])
        self.assertNotEqual(route(models, "planner")[0], route(models, "evaluator")[0])
        self.assertFalse(any("safety" in m for m in NIM_PREFERRED))
        with patch("agentfw.models.providers.nim_catalogue", return_value=["retired"]):
            self.assertEqual(nvidia_nim().models, [])

    def test_shared_429_uses_local_without_switching_nim(self):
        db = Database(":memory:")
        self.addCleanup(db.close)
        first, second = nvidia_nim("one"), nvidia_nim("two")
        calls = []

        async def limited(model, req):
            calls.append(model)
            raise RateLimited(61)

        first.complete = second.complete = limited
        local = ScriptedProvider([("x", "", ["ok"])], model_id="local")
        g = ModelGateway(db, [first, second, local])
        req = ModelRequest((ChatMessage("user", "hi"),), component="x", preferred_models=("one", "two"))
        self.assertEqual(asyncio.run(g.complete(req)).model_id, "local")
        self.assertEqual(calls, ["one"])
        pinned = ModelRequest(req.messages, preferred_models=("two",), allow_fallback=False)
        with self.assertRaises(RateLimited):
            asyncio.run(g.complete(pinned))
        self.assertEqual(calls, ["one"])
