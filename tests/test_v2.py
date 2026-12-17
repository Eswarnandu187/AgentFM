"""Tests for the V0.2 additions: vectors, JS/TS code graph, router + dataset, MCP, web API, Docker."""
import asyncio
import json
import shutil
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from agentfw.capabilities.codeintel import CodeIndexer
from agentfw.capabilities.jsparse import mask, parse
from agentfw.contracts.common import Provenance, TrustLevel
from agentfw.contracts.memory import MemoryKind, MemoryQuery, MemoryRecord
from agentfw.control.orchestrator import Orchestrator
from agentfw.demo import OBJECTIVE, demo_provider
from agentfw.execution.sandbox import DockerSandbox, docker_status
from agentfw.improvement.router import ModelRouter, ModelStats, export_dataset
from agentfw.infra.config import Config
from agentfw.infra.db import Database
from agentfw.interface.mcp_server import MCPServer
from agentfw.knowledge.graph_store import GraphStore
from agentfw.knowledge.memory_store import SQLiteMemoryStore
from agentfw.knowledge.vectors import HashingEmbedder, VectorIndex


class Tmp(unittest.TestCase):
    def setUp(self):
        self.ws = Path(tempfile.mkdtemp(prefix="agentfw-v2-"))
        self.orchs = []

    def tearDown(self):
        for o in self.orchs:
            o.close()
        shutil.rmtree(self.ws, ignore_errors=True)

    def orch(self, providers=None, **cfg):
        o = Orchestrator(Config.load(self.ws, network_probe=False, embedder="hash", **cfg),
                         providers=providers if providers is not None else [])
        self.orchs.append(o)
        return o


class Vectors(Tmp):
    def test_vector_hits_are_fused_into_memory_search(self):
        db = Database(":memory:")
        store = SQLiteMemoryStore(db, VectorIndex(db, HashingEmbedder()), min_similarity=0.2)
        r = MemoryRecord("P", MemoryKind.FACT, "ZeroDivisionError when dividing; guard the divisor",
                         Provenance(TrustLevel.VERIFIED, "test"))
        store.put(r)
        hits = store.query(MemoryQuery("P", text="ZeroDivisionErrors while dividing numbers"))
        self.assertTrue(hits and hits[0].record.id == r.id)
        self.assertIn("vector", hits[0].matched_by)
        store.forget(r.id, "test")
        self.assertEqual(db.scalar("SELECT COUNT(*) FROM memory_vectors"), 0)


class JavaScript(Tmp):
    def test_mask_hides_strings_and_comments(self):
        m = mask('a("x(y)") // b(c)\n/* d() */ e()')
        self.assertNotIn("y", m)
        self.assertNotIn("b(c)", m)
        self.assertIn("e()", m)

    def test_ts_graph_impact(self):
        (self.ws / "src").mkdir()
        (self.ws / "test").mkdir()
        (self.ws / "src/money.ts").write_text("export function round(n: number) { return Math.round(n); }\n")
        (self.ws / "src/cart.ts").write_text(
            'import { round } from "./money";\nexport class Cart extends Base {\n  total(): number { '
            'return round(1.5); }\n}\nexport const make = () => new Cart();\n')
        (self.ws / "test/cart.test.ts").write_text(
            'import { Cart } from "../src/cart";\ntest("total rounds", () => { new Cart().total(); });\n')
        db = Database(":memory:")
        ci = CodeIndexer(db, GraphStore(db), "P", self.ws)
        self.assertEqual(len(ci.refresh()), 3)
        imp = ci.impacted("round")
        self.assertEqual(imp["functions"], ["src/cart.ts::Cart.total"])
        self.assertEqual(imp["tests"], ["test/cart.test.ts::total rounds"])
        self.assertIn("make", [f["name"] for f in parse("export const make = () => 1;")["functions"]])


class Learning(Tmp):
    def test_router_orders_by_verified_record(self):
        r = ModelRouter(Database(":memory:"))
        r.stats = lambda comp="worker": [ModelStats("good", 8, 1), ModelStats("bad", 1, 6), ModelStats("new", 1, 0)]
        self.assertEqual(r.choose(["bad", "new", "good"]), ("good", "new", "bad"))

    def test_traces_recorded_and_dataset_exported(self):
        o = self.orch([demo_provider()], max_workers=2)
        res = asyncio.run(o.start_run(OBJECTIVE))
        self.assertEqual(res["status"], "completed")
        out = export_dataset(o.db, self.ws / "data.jsonl")
        self.assertEqual(out["worker_examples"], 2)  # only the verified attempts, not the rejected one
        self.assertEqual(out["planner_examples"], 1)
        rows = [json.loads(l) for l in (self.ws / "data.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0]["messages"][-1]["role"], "assistant")
        self.assertNotIn("CALC_BUGGY", json.dumps(rows))
        self.assertTrue(all("ValueError" in r["messages"][-1]["content"] or r["metadata"]["kind"] == "planner"
                            or "README" in r["metadata"]["task"] for r in rows))


class MCP(Tmp):
    def test_session(self):
        srv = MCPServer(self.orch())
        self.addCleanup(srv.close)
        init = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                           "params": {"protocolVersion": "2025-06-18"}})
        self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
        self.assertIsNone(srv.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        names = [t["name"] for t in srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]]
        self.assertIn("write_file", names)
        ok = srv.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                         "params": {"name": "write_file", "arguments": {"path": "a.txt", "content": "hi"}}})
        self.assertFalse(ok["result"]["isError"])
        bad = srv.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                          "params": {"name": "run_command", "arguments": {"command": "git push"}}})
        self.assertTrue(bad["result"]["isError"])
        self.assertIn("approve", bad["result"]["content"][0]["text"])
        self.assertEqual(srv.handle({"jsonrpc": "2.0", "id": 5, "method": "nope"})["error"]["code"], -32601)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class WebAPI(Tmp):
    def setUp(self):
        super().setUp()
        from http.server import ThreadingHTTPServer
        from agentfw.interface.api import App, make_handler
        self.port, self.token = _free_port(), "test-token"
        self.app = App(str(self.ws))
        self.srv = ThreadingHTTPServer(("127.0.0.1", self.port), make_handler(self.app, self.token, self.port))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        for t in list(self.app.active.values()):
            t.join(60)
        self.app.reader.close()
        super().tearDown()

    def req(self, path, body=None, token=True, host=None):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method="POST" if body is not None else "GET",
                                   data=json.dumps(body).encode() if body is not None else None)
        if token:
            r.add_header("X-Agentfw-Token", self.token)
        if body is not None:
            r.add_header("Content-Type", "application/json")
        if host:
            r.add_header("Host", host)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_guards(self):
        self.assertEqual(self.req("/api/runs", token=False)[0], 401)
        self.assertEqual(self.req("/", host="evil.example:80")[0], 403)
        code, body = self.req("/")
        self.assertEqual(code, 200)
        self.assertIn(b"agentfw", body)
        (self.ws / ".env").write_text("NVIDIA_API_KEY=secret")
        self.assertEqual(self.req("/api/file?path=.env")[0], 403)
        self.assertEqual(self.req("/api/file?path=../x")[0], 403)
        self.assertNotIn(".env", self.req("/api/files")[1].decode())

    def test_start_demo_run_from_ui(self):
        self.assertEqual(self.req("/api/runs", {"objective": OBJECTIVE, "provider": "demo"})[0], 202)
        deadline = time.time() + 90
        runs = []
        while time.time() < deadline:
            runs = json.loads(self.req("/api/runs")[1])
            if runs and runs[0]["status"] in ("completed", "failed", "incomplete"):
                break
            time.sleep(0.5)
        self.assertEqual(runs[0]["status"], "completed")
        files = [f["path"] for f in json.loads(self.req("/api/files")[1])]
        self.assertIn("calc.py", files)
        self.assertIn("ValueError", json.loads(self.req("/api/file?path=calc.py")[1])["text"])
        evs = json.loads(self.req(f"/api/runs/{runs[0]['id']}/events?after=0")[1])
        self.assertTrue(any(e["action"] == "verification" for e in evs))


DOCKER_OK, DOCKER_WHY = docker_status()


@unittest.skipUnless(DOCKER_OK, f"Docker not usable: {DOCKER_WHY}")
class Docker(Tmp):
    def test_isolation(self):
        sb = DockerSandbox(self.ws)
        sb.ensure_image()
        r = sb.run("python -c \"open('out.txt','w').write('hi')\"", timeout=120)
        self.assertTrue(r.ok, r.stderr)
        self.assertEqual((self.ws / "out.txt").read_text(), "hi")
        net = sb.run("python -c \"import urllib.request; urllib.request.urlopen('https://pypi.org', timeout=5)\"",
                     timeout=120)
        self.assertFalse(net.ok)  # no network without permission
        ro = sb.run("python -c \"open('/etc/x','w')\"", timeout=120)
        self.assertFalse(ro.ok)  # read-only root filesystem


if __name__ == "__main__":
    unittest.main()
