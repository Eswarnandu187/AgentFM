"""MCP server: exposes the framework's registered tools to any MCP client.

Transport: JSON-RPC 2.0 over stdio, one message per line (the MCP stdio transport).
Every call goes through the same ToolExecutor as the framework's own agents, so
schema validation, permission checks, approvals, sandboxing, idempotency and
logging all apply. A call that needs approval returns an error naming the approval
id; approve it with `python -m agentfw -w <ws> approve <id>` and call again.

    python -m agentfw -w ./myproject mcp
"""
from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, TextIO

from ..contracts.tool import ToolCall, ToolStatus

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")


class MCPServer:
    def __init__(self, orch, version: str = "0.1.0"):
        self.orch, self.version = orch, version
        self.loop = asyncio.new_event_loop()

    def tools(self) -> list[dict]:
        return [{"name": s.name, "description": s.description, "inputSchema": s.input_schema}
                for s in self.orch.registry.list() if s.status is ToolStatus.REGISTERED]

    def handle(self, msg: dict) -> dict | None:
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if mid is None:  # notification (e.g. notifications/initialized): no reply
            return None
        try:
            if method == "initialize":
                asked = params.get("protocolVersion")
                result = {"protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                          "capabilities": {"tools": {"listChanged": False}},
                          "serverInfo": {"name": "agentfw", "version": self.version},
                          "instructions": "Tools run inside the agentfw workspace under its permission policy."}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.tools()}
            elif method == "tools/call":
                result = self._call(params.get("name", ""), params.get("arguments") or {})
            else:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
            return {"jsonrpc": "2.0", "id": mid, "result": result}
        except Exception as e:  # never kill the server on one bad request
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": str(e)[:500]}}

    def _call(self, name: str, args: dict) -> dict:
        res = self.loop.run_until_complete(self.orch.executor.execute(
            ToolCall(name, args, "mcp-client", "MCP", "MCP")))
        if res.ok:
            text = res.output if isinstance(res.output, str) else json.dumps(res.output, default=str)
            return {"content": [{"type": "text", "text": text}], "isError": False}
        msg = f"{res.error_type}: {res.error}"
        if res.error_type == "approval_pending":
            pend = [a for a in self.orch.pending_approvals() if a["task_id"] == "MCP"]
            if pend:
                msg += (f"\nApproval needed. Run: python -m agentfw -w {self.orch.cfg.workspace} approve "
                        f"{pend[-1]['id']}  then call the tool again.")
        return {"content": [{"type": "text", "text": msg}], "isError": True}

    def close(self) -> None:
        self.loop.close()

    def serve(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        try:
            self._serve(stdin, stdout)
        finally:
            self.close()

    def _serve(self, stdin: TextIO, stdout: TextIO) -> None:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
            else:
                reply = self.handle(msg) if isinstance(msg, dict) else {
                    "jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "batches not supported"}}
            if reply is not None:
                stdout.write(json.dumps(reply) + "\n")
                stdout.flush()
