"""NIM credential selection, streaming and multimodal routing, without network access."""
import asyncio
import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from agentfw.contracts.model import ChatMessage, InvalidResponse, ModelRequest, ModelUnavailable, RateLimited, eligible
from agentfw.control.orchestrator import providers_from_config
from agentfw.infra.config import Config
from agentfw.infra.db import Database
from agentfw.models.catalog import KIMI, MINIMAX, LAGUNA, SHARED_MODELS, NIM_PREFERRED, route
from agentfw.models.gateway import ModelGateway
from agentfw.models.providers import nvidia_nim, to_openai_messages
from agentfw.models.streaming import read_completion


def stream(*events):
    data = b": keepalive\n\n" + b"".join(b"data: " + json.dumps(evt).encode() + b"\n\n" for evt in events)
    result = io.BytesIO(data + b"data: [DONE]\n\n")
    result.headers = {"Content-Type": "text/event-stream; charset=utf-8"}
    return result


def chunk(finish=None, **delta):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


@patch.dict(os.environ, {"MINMAX_API_KEY": "shared"}, clear=True)
class SharedNimTests(unittest.TestCase):
    @patch("agentfw.models.providers.nim_catalogue", return_value=NIM_PREFERRED)
    @patch("agentfw.capabilities.environment.ollama_models", return_value=[])
    def test_only_shared_key(self, *_):
        for provider in ("nim", "auto"):
            models = providers_from_config(Config(Path.cwd(), provider=provider))[0].models
            self.assertEqual({s.model_id for s in models}, set(SHARED_MODELS))
            self.assertEqual(route(models, "planner")[0], KIMI)
            self.assertEqual(route(models, "worker")[0], LAGUNA)
            self.assertEqual(route(models, "requirements")[0], MINIMAX)
        with self.assertRaisesRegex(RuntimeError, "NVIDIA_API_KEY"):
            providers_from_config(Config(Path.cwd(), provider="nim", model=NIM_PREFERRED[0]))

    @patch("urllib.request.urlopen")
    def test_shared_auth_stream_and_usage(self, send):
        os.environ["NVIDIA_API_KEY"] = "general"
        for model in SHARED_MODELS:
            provider = nvidia_nim(model.split("/")[1])
            self.assertEqual(provider.models[0].model_id, model)
            send.return_value = stream(chunk(reasoning_content="ignored"), chunk(content="he"),
                                       chunk("stop", content="llo"), {"choices": [], "usage": {
                                           "prompt_tokens": 11, "completion_tokens": 4}})
            req = ModelRequest((ChatMessage("user", "hi"),), temperature=None, max_output_tokens=32000)
            reply = asyncio.run(provider.complete(model, req))
            self.assertEqual((reply.content, reply.usage.input_tokens, reply.usage.output_tokens), ("hello", 11, 4))
            http = send.call_args.args[0]
            self.assertEqual(http.get_header("Authorization"), "Bearer shared")
            self.assertEqual(http.get_header("Accept"), "text/event-stream")
            body = json.loads(http.data)
            self.assertTrue(body["stream"])
            self.assertEqual(body["max_tokens"], 8192 if model == LAGUNA else 16384)
            if model == KIMI:
                self.assertEqual(body["reasoning_effort"], "low")
            else:
                self.assertEqual((body["temperature"], body["top_p"]), (1, 0.95))
        del os.environ["MINMAX_API_KEY"]
        self.assertEqual(provider._headers(KIMI)["Authorization"], "Bearer general")

    @patch("urllib.request.urlopen")
    def test_partial_stream_falls_back_with_correct_key(self, send):
        os.environ["NVIDIA_API_KEY"] = "general"
        send.side_effect = [stream(chunk(content="partial")), io.BytesIO(
            b'{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}')]
        db = Database(":memory:")
        self.addCleanup(db.close)
        models = (KIMI, NIM_PREFERRED[0])
        gateway = ModelGateway(db, [nvidia_nim(m, rpm=60000) for m in models])
        req = ModelRequest((ChatMessage("user", "hi"),), preferred_models=models)
        self.assertEqual(asyncio.run(gateway.complete(req)).content, "ok")
        self.assertEqual([c.args[0].get_header("Authorization") for c in send.call_args_list],
                         ["Bearer shared", "Bearer general"])
        self.assertEqual(db.scalar("SELECT count(*) FROM api_usage WHERE ok=0"), 1)
        self.assertEqual(db.scalar("SELECT model_id FROM model_cache"), models[1])

    @patch("urllib.request.urlopen")
    def test_truncation_respects_selected_model_cap(self, send):
        send.side_effect = [stream(chunk("length")), stream(chunk("length"))]
        db = Database(":memory:")
        self.addCleanup(db.close)
        gateway = ModelGateway(db, [nvidia_nim(m, rpm=60000) for m in (LAGUNA, KIMI)])
        req = ModelRequest((ChatMessage("user", "hi"),), max_output_tokens=4096, preferred_models=(LAGUNA,))
        with self.assertRaisesRegex(InvalidResponse, "8192"):
            asyncio.run(gateway.complete_json(req))
        self.assertEqual([json.loads(c.args[0].data)["max_tokens"] for c in send.call_args_list], [4096, 8192])
        self.assertEqual(db.scalar("SELECT count(*) FROM model_cache"), 0)

    def test_stream_tools_and_errors(self):
        result = read_completion(stream(chunk(tool_calls=[{"index": 0, "id": "a", "type": "function",
            "function": {"name": "search", "arguments": '{"q":'}}]), chunk("tool_calls",
            tool_calls=[{"index": 0, "function": {"arguments": '3}'}}])))
        call = result["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(call["function"], {"name": "search", "arguments": '{"q":3}'})
        self.assertEqual(read_completion(stream(chunk("length")))["choices"][0]["finish_reason"], "length")
        with self.assertRaises(RateLimited):
            read_completion(stream({"error": {"code": 429}}))
        with self.assertRaises(ModelUnavailable):
            read_completion(stream(chunk(content="cut off")))
        with self.assertRaisesRegex(ModelUnavailable, "timed out"):
            read_completion(stream(chunk("stop", content="late")), deadline=0)

    def test_image_routing(self):
        url = "https://example.org/test.jpg"
        req = ModelRequest((ChatMessage("user", "Describe", image_urls=(url,)),))
        self.assertNotEqual(req.cache_key, ModelRequest((ChatMessage("user", "Describe"),)).cache_key)
        parts = to_openai_messages(req.messages)[0]["content"]
        self.assertEqual(parts[1], {"type": "image_url", "image_url": {"url": url}})
        for model in SHARED_MODELS:
            self.assertEqual(eligible(nvidia_nim(model).models[0], req, 10), model != LAGUNA)
        with self.assertRaises(ValueError):
            ChatMessage("user", "Describe", image_urls=("file:///private",))
