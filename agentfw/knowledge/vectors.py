"""Vector search for memory (the semantic half of hybrid retrieval).

Two embedders behind one interface:
- HashingEmbedder: local, deterministic, no model. Hashes words, word pairs and
  character trigrams into a fixed-size vector. It matches similar wording and
  typos ("ZeroDivision" ~ "division by zero"), not meaning.
- NimEmbedder: a hosted NVIDIA embedding model (real semantic similarity). Falls
  back to hashing if the call fails, so retrieval never breaks.

Vectors live in SQLite (memory_vectors) and are searched by brute-force cosine,
which is fine up to roughly 100k memories. FAISS can replace `search()` later
without changing callers.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request
from array import array

from ..infra.db import Database
from ..models.quota import SHARED_NIM

try:  # optional speed-up; everything works without it
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class HashingEmbedder:
    name = "hash-512"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = re.findall(r"[a-z0-9_]+", text.lower())
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        for w in words:
            padded = f"#{w}#"
            feats += [padded[i:i + 3] for i in range(len(padded) - 2)]
        return feats

    def embed(self, texts: list[str], kind: str = "passage") -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            counts: dict[str, int] = {}
            for f in self._features(t):
                counts[f] = counts.get(f, 0) + 1
            for f, c in counts.items():
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
                v[h % self.dim] += (1.0 + math.log(c)) * (1 if (h >> 63) & 1 else -1)
            out.append(_normalize(v))
        return out


class NimEmbedder:
    """NVIDIA hosted embeddings (OpenAI-compatible /embeddings with input_type)."""

    def __init__(self, model: str = "nvidia/nemotron-3.5-embed-1b", timeout: float = 30,
                 rpm: int = 30, concurrency: int = 2):
        self.rpm, self.concurrency = rpm, concurrency
        self.model, self.timeout = model, timeout
        self.name = f"nim:{model}"
        self.fallback = HashingEmbedder()

    def embed(self, texts: list[str], kind: str = "passage") -> list[list[float]]:
        key = os.environ.get("NVIDIA_API_KEY")
        if not key:
            raise RuntimeError("NVIDIA_API_KEY is not set")
        body = {"model": self.model, "input": [t[:8000] for t in texts], "input_type": kind,
                "encoding_format": "float", "truncate": "END"}
        req = urllib.request.Request("https://integrate.api.nvidia.com/v1/embeddings",
                                     data=json.dumps(body).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        # Do not stall a worker's event loop waiting for low-priority embedding capacity.
        if SHARED_NIM.reserve(self.rpm, self.concurrency):
            raise RuntimeError("NIM busy, using local embeddings")
        success = False
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read())["data"]
            success = True
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                header = exc.headers.get("Retry-After", "")
                SHARED_NIM.limited(float(header) if header.isdigit() else None)
            raise
        finally:
            SHARED_NIM.release(success)
        return [_normalize(d["embedding"]) for d in sorted(data, key=lambda d: d["index"])]


def make_embedder(kind: str, rpm: int = 30, concurrency: int = 2):
    return NimEmbedder(rpm=rpm, concurrency=concurrency) if kind == "nim" else HashingEmbedder()


class VectorIndex:
    def __init__(self, db: Database, embedder):
        self.db, self.embedder = db, embedder

    def _embed(self, texts: list[str], kind: str) -> tuple[str, list[list[float]]]:
        try:
            return self.embedder.name, self.embedder.embed(texts, kind)
        except Exception:
            fb = getattr(self.embedder, "fallback", None)
            if fb is None:
                raise
            return fb.name, fb.embed(texts, kind)

    def add(self, memory_id: str, project_id: str | None, text: str) -> None:
        model, (vec,) = self._embed([text], "passage")
        self.db.execute("INSERT OR REPLACE INTO memory_vectors(memory_id, project_id, model, dim, vec) "
                        "VALUES (?,?,?,?,?)", (memory_id, project_id, model, len(vec), array("f", vec).tobytes()))

    def remove(self, memory_id: str) -> None:
        self.db.execute("DELETE FROM memory_vectors WHERE memory_id=?", (memory_id,))

    def search(self, text: str, project_id: str | None, limit: int = 50) -> list[tuple[str, float]]:
        """[(memory_id, cosine)] best first, over this project's and global memories."""
        model, (q,) = self._embed([text], "query")
        rows = self.db.query("SELECT memory_id, vec FROM memory_vectors WHERE model=? AND "
                             "(project_id IS ? OR project_id IS NULL)", (model, project_id))
        if not rows:
            return []
        if _np is not None:
            m = _np.frombuffer(b"".join(r["vec"] for r in rows), dtype=_np.float32).reshape(len(rows), -1)
            sims = m @ _np.asarray(q, dtype=_np.float32)
            order = sims.argsort()[::-1][:limit]
            return [(rows[i]["memory_id"], float(sims[i])) for i in order]
        scored = []
        for r in rows:
            v = array("f"); v.frombytes(r["vec"])
            scored.append((r["memory_id"], sum(a * b for a, b in zip(q, v))))
        scored.sort(key=lambda x: -x[1])
        return scored[:limit]
