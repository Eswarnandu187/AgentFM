"""Model Gateway: the only path from agents to LLMs.

Before any external call it checks: (1) the persistent response cache,
(2) identical in-flight requests (coalesced into one call), (3) which
eligible model has capacity (rate window, circuit breaker). It then falls
back along the approved chain and records every attempt in api_usage.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections import deque
from dataclasses import replace
from typing import Any

from ..contracts.common import Usage, stable_hash, utcnow
from ..contracts.model import (ChatMessage, ContextOverflow, InvalidResponse, ModelError, ModelRequest,
                               ModelResponse, ModelSpec, ModelUnavailable, RateLimited, eligible)
from ..infra.db import Database
from ..infra.events import EventLog
from .quota import NimBudget


def extract_json(text: str) -> Any:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # reasoning models
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise InvalidResponse("no JSON found")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError as e:
                    raise InvalidResponse(str(e)) from None
    raise InvalidResponse("unterminated JSON")


class ModelGateway:
    def __init__(self, db: Database, providers: list, events: EventLog | None = None,
                 breaker_threshold: int = 3, breaker_cooldown_s: float = 60, record_traces: bool = True,
                 nim_concurrency: int = 2, nim_budget: NimBudget | None = None):
        self.db, self.providers, self.events = db, providers, events
        self.record_traces = record_traces
        self._inflight: dict[str, asyncio.Future] = {}
        self._window: dict[str, deque] = {}
        self._fails: dict[str, int] = {}
        self._open_until: dict[str, float] = {}
        self._nim_budget = nim_budget or NimBudget()
        self._nim_concurrency = nim_concurrency
        self.breaker_threshold, self.breaker_cooldown_s = breaker_threshold, breaker_cooldown_s

    def models(self) -> list[tuple[Any, ModelSpec]]:
        return [(p, s) for p in self.providers for s in p.models]

    # -- routing ----------------------------------------------------------------
    def _candidates(self, req: ModelRequest) -> list[tuple[Any, ModelSpec]]:
        prompt_tokens = sum(len(m.content) for m in req.messages) // 4
        allm = [(p, s) for p, s in self.models() if eligible(s, self._fit(req, s), prompt_tokens)]
        pref = {m: i for i, m in enumerate(req.preferred_models)}
        allm.sort(key=lambda ps: (pref.get(ps[1].model_id, len(pref)), not ps[1].local,
                                  ps[1].cost_per_1k_input + ps[1].cost_per_1k_output))
        if not req.allow_fallback:
            if req.preferred_models:
                allm = [(p, s) for p, s in allm if s.model_id == req.preferred_models[0]]
            allm = allm[:1]
        if not allm:
            raise ContextOverflow("no eligible model for this request (capabilities or context window)")
        return allm

    @staticmethod
    def _fit(req: ModelRequest, spec: ModelSpec) -> ModelRequest:
        """Cap the requested output at what this model allows instead of excluding the model."""
        if req.max_output_tokens <= spec.max_output_tokens:
            return req
        return replace(req, max_output_tokens=spec.max_output_tokens)

    def _has_capacity(self, spec: ModelSpec) -> bool:
        if self._open_until.get(spec.model_id, 0) > time.monotonic():
            return False
        rpm = spec.rate_limits.requests_per_min
        if not rpm or spec.provider == "nim":
            return True
        w = self._window.setdefault(spec.model_id, deque())
        now = time.monotonic()
        while w and now - w[0] > 60:
            w.popleft()
        return len(w) < rpm

    # -- public -------------------------------------------------------------------
    async def complete(self, req: ModelRequest, *, run_id: str | None = None) -> ModelResponse:
        key = stable_hash([req.cache_key, req.preferred_models, req.allow_fallback,
                           [(s.provider, s.model_id) for _, s in self.models()]])
        use_cache = req.cacheable and req.deterministic
        if use_cache:
            row = self.db.one("SELECT response FROM model_cache WHERE key=?", (key,))
            if row:
                self.db.execute("UPDATE model_cache SET hits=hits+1 WHERE key=?", (key,))
                d = json.loads(row["response"])
                resp = ModelResponse(d["model_id"], d["content"], tuple(d.get("tool_calls", ())),
                                     finish_reason=d.get("finish_reason", "stop"), usage=Usage(cached_calls=1),
                                     cached=True)
                self._record("cache", resp.model_id, req, run_id, key, True, resp.usage, True, None)
                return resp
            if key in self._inflight:  # coalesce identical concurrent requests
                resp = await asyncio.shield(self._inflight[key])
                self._record("coalesced", resp.model_id, req, run_id, key, True, Usage(cached_calls=1), True, None)
                return replace(resp, cached=True, usage=Usage(cached_calls=1))
            fut = asyncio.get_running_loop().create_future()
            self._inflight[key] = fut
        try:
            for attempt in range(3):
                try:
                    resp = await self._call(req, run_id, key)
                    break
                except RateLimited as exc:
                    if attempt == 2 or not exc.retry_after_s or exc.retry_after_s > 60:
                        raise
                    await asyncio.sleep(exc.retry_after_s)
            if use_cache and resp.finish_reason != "length":  # never cache a truncated reply
                self.db.execute("INSERT OR REPLACE INTO model_cache(key, model_id, response, created_at) VALUES (?,?,?,?)",
                                (key, resp.model_id, json.dumps({"model_id": resp.model_id, "content": resp.content,
                                                                 "tool_calls": list(resp.tool_calls),
                                                                 "finish_reason": resp.finish_reason}),
                                 utcnow().isoformat()))
            if use_cache:
                fut.set_result(resp)
            return resp
        except BaseException as e:
            if use_cache and not fut.done():
                fut.set_exception(e)
                fut.exception()  # mark retrieved
            raise
        finally:
            if use_cache:
                self._inflight.pop(key, None)

    async def _nim_call(self, provider, spec: ModelSpec, req: ModelRequest) -> ModelResponse:
        budget = self._nim_budget
        while delay := budget.reserve(spec.rate_limits.requests_per_min or 30, self._nim_concurrency):
            await asyncio.sleep(delay)
        success = False
        try:
            response = await provider.complete(spec.model_id, req)
            success = True
            return response
        except RateLimited as exc:
            raise RateLimited(budget.limited(exc.retry_after_s)) from None
        finally:
            budget.release(success)

    async def _call(self, req: ModelRequest, run_id: str | None, key: str) -> ModelResponse:
        last: ModelError | None = None
        retry_after: list[float] = []
        nim_limited = False
        for provider, spec in self._candidates(req):
            if nim_limited and spec.provider == "nim":
                continue
            if self._open_until.get(spec.model_id) == float("inf"):
                last = last or ModelUnavailable(f"{spec.model_id} is unavailable")
                continue
            if not self._has_capacity(spec):
                last = RateLimited(None)
                continue
            if spec.provider != "nim" and spec.rate_limits.requests_per_min:
                self._window.setdefault(spec.model_id, deque()).append(time.monotonic())
            t0 = time.monotonic()
            try:
                fitted = self._fit(req, spec)
                if self.events:
                    self.events.emit("model_requested", run_id=run_id, task_id=req.task_id,
                                     agent=req.component, model=spec.model_id,
                                     detail={"provider": spec.provider})
                if spec.provider == "nim":
                    resp = await self._nim_call(provider, spec, fitted)
                else:
                    resp = await provider.complete(spec.model_id, fitted)
                self._fails[spec.model_id] = 0
                ms = int((time.monotonic() - t0) * 1000)
                resp = replace(resp, usage=replace(resp.usage, wall_ms=ms,
                                                   cost_usd=resp.usage.input_tokens / 1000 * spec.cost_per_1k_input
                                                   + resp.usage.output_tokens / 1000 * spec.cost_per_1k_output))
                self._record(provider.name, spec.model_id, req, run_id, key, False, resp.usage, True, None)
                if self.record_traces:  # raw material for learning level 3 (router, fine-tuning data)
                    from ..infra.events import redact
                    self.db.execute(
                        "INSERT INTO model_traces(run_id, task_id, component, model_id, request, response, "
                        "finish_reason, at) VALUES (?,?,?,?,?,?,?,?)",
                        (run_id, req.task_id, req.component, spec.model_id,
                         redact(json.dumps([{"role": m.role, "content": m.content, "name": m.name}
                                            for m in req.messages])),
                         redact(resp.content), resp.finish_reason, utcnow().isoformat()))
                return resp
            except RateLimited as e:
                nim_limited |= spec.provider == "nim"
                last = e
                if e.retry_after_s:
                    retry_after.append(e.retry_after_s)
                self._record(provider.name, spec.model_id, req, run_id, key, False, Usage(), False, "rate_limited")
            except ModelUnavailable as e:
                last = e
                self._fails[spec.model_id] = self._fails.get(spec.model_id, 0) + 1
                if getattr(e, "permanent", False):
                    self._open_until[spec.model_id] = float("inf")  # retired/unauthorised: stop trying it
                elif self._fails[spec.model_id] >= self.breaker_threshold:
                    self._open_until[spec.model_id] = time.monotonic() + self.breaker_cooldown_s
                self._record(provider.name, spec.model_id, req, run_id, key, False, Usage(), False, str(e)[:200])
            if not req.allow_fallback:
                break
        if retry_after or isinstance(last, RateLimited):
            raise RateLimited(min(retry_after) if retry_after else None)
        raise last or ModelUnavailable("no providers configured")

    async def complete_json(self, req: ModelRequest, *, run_id: str | None = None) -> tuple[Any, ModelResponse]:
        resp = await self.complete(req, run_id=run_id)
        limits = {s.model_id: s.max_output_tokens for _, s in self.models()}
        while resp.finish_reason == "length":
            # A different model's larger budget cannot expand this model's output.
            cap = limits.get(resp.model_id, req.max_output_tokens)
            if req.max_output_tokens >= cap:
                raise InvalidResponse(f"{resp.model_id} reply truncated at {cap} tokens. "
                                      "Shrink the request or select a model with a larger output limit.")
            # Cut off by the token limit (reasoning models spend much of it thinking): retry with
            # more room. Asking a truncated reply to "repair" itself only truncates again.
            req = replace(req, max_output_tokens=min(cap, req.max_output_tokens * 2), cacheable=False)
            if self.events:
                self.events.emit("model_truncated", run_id=run_id, task_id=req.task_id, agent=req.component,
                                 status="retry", detail={"new_max_tokens": req.max_output_tokens})
            prev = resp
            resp = await self.complete(req, run_id=run_id)
            resp = replace(resp, usage=prev.usage + resp.usage)
        try:
            return extract_json(resp.content), resp
        except InvalidResponse:
            repair = replace(req, cacheable=False, messages=req.messages + (
                ChatMessage("assistant", resp.content),
                ChatMessage("user", "Your previous reply was not valid JSON. Reply with exactly one JSON object "
                                    "and nothing else.")))
            resp2 = await self.complete(repair, run_id=run_id)
            return extract_json(resp2.content), replace(resp2, usage=resp.usage + resp2.usage)

    def _record(self, provider: str, model_id: str, req: ModelRequest, run_id: str | None, key: str,
                cached: bool, u: Usage, ok: bool, error: str | None) -> None:
        self.db.execute("INSERT INTO api_usage(provider, model_id, component, task_id, run_id, cache_key, cached, "
                        "input_tokens, output_tokens, latency_ms, ok, error, at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (provider, model_id, req.component, req.task_id, run_id, key, int(cached), u.input_tokens,
                         u.output_tokens, u.wall_ms, int(ok), error, utcnow().isoformat()))
        if self.events:
            self.events.emit("model_call", run_id=run_id, task_id=req.task_id, agent=req.component,
                             model=model_id, status="ok" if ok else "failed",
                             detail={"provider": provider, "cached": cached, "error": error})
