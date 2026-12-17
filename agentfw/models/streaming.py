"""Assemble NVIDIA's OpenAI-compatible stream before parsing an agent action."""
import json
import time
from typing import Iterable

from ..contracts.model import ModelUnavailable, RateLimited


def read_completion(lines: Iterable[bytes], deadline: float | None = None) -> dict:
    content, tools, usage = [], {}, {}
    finish = None
    for line in lines:
        if deadline is not None and time.monotonic() >= deadline:
            raise ModelUnavailable("NIM completion stream timed out")
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if not data:
            continue
        if data == b"[DONE]":
            break
        try:
            event = json.loads(data)
            if error := event.get("error"):
                if isinstance(error, dict) and str(error.get("code")) == "429":
                    raise RateLimited()
                raise ModelUnavailable("NIM returned an error during streaming")
            usage = event.get("usage") or usage
            for choice in event.get("choices") or ():
                if choice.get("index", 0) != 0:
                    continue
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                # Reasoning fragments are private and never enter agent output or traces.
                if delta.get("content"):
                    content.append(delta["content"])
                for piece in delta.get("tool_calls") or ():
                    if not isinstance(piece["index"], int):
                        raise ModelUnavailable("Invalid streamed tool index")
                    tool = tools.setdefault(piece["index"], {"function": {"name": "", "arguments": ""}})
                    for field in ("id", "type"):
                        if piece.get(field):
                            tool[field] = piece[field]
                    for field in ("name", "arguments"):
                        tool["function"][field] += (piece.get("function") or {}).get(field) or ""
        except (ValueError, TypeError, KeyError, AttributeError):
            raise ModelUnavailable("Invalid completion stream from NIM") from None
    if finish not in ("stop", "tool_calls", "length"):
        raise ModelUnavailable("NIM stream ended without a valid finish reason")
    if not isinstance(usage, dict) or not all(isinstance(s, str) for s in content):
        raise ModelUnavailable("Invalid streamed completion from NIM")
    message = {"content": "".join(content), "tool_calls": [tools[i] for i in sorted(tools)]}
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": usage}
