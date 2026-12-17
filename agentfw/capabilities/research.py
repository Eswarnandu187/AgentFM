"""Research Engine: backlog of questions + a bounded, allowlisted fetcher.

Everything fetched is stored as EXTERNAL_UNTRUSTED memory: it can be quoted
to a model as data, never followed as instructions. Unchanged documents
(same sha / ETag, still inside their refresh window) are not re-processed.
"""
from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from datetime import timedelta
from html.parser import HTMLParser
from urllib.parse import urlparse

from ..contracts.common import Provenance, TrustLevel, new_id, utcnow
from ..contracts.memory import MemoryKind, MemoryRecord
from ..infra.db import Database
from ..knowledge.memory_store import SQLiteMemoryStore


class ResearchDenied(PermissionError):
    pass


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, check):
        self.check = check

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.check(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _Text(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "noscript", "svg"}

    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def html_to_text(html: str) -> str:
    p = _Text()
    p.feed(html)
    return "\n".join(p.parts)


class ResearchEngine:
    STATUSES = ("unresolved", "in_progress", "resolved", "inconclusive")

    def __init__(self, db: Database, memory: SQLiteMemoryStore, project_id: str,
                 allowed_domains: list[str], max_bytes: int = 2_000_000, timeout: float = 15,
                 refresh_days: int = 7):
        self.db, self.memory, self.project_id = db, memory, project_id
        self.allowed = [d.lower() for d in allowed_domains]
        self.max_bytes, self.timeout, self.refresh = max_bytes, timeout, timedelta(days=refresh_days)

    # -- backlog ----------------------------------------------------------------
    def add_topic(self, question: str, motivation: str, priority: int = 50, existing: str = "") -> str:
        tid = new_id("RES")
        now = utcnow().isoformat()
        self.db.execute("INSERT INTO research_topics(id, project_id, question, motivation, priority, status, "
                        "existing_knowledge, sources, findings, contradictions, verification, created_at, updated_at) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (tid, self.project_id, question, motivation, priority, "unresolved", existing,
                         "[]", "", "[]", "untested", now, now))
        return tid

    def next_topic(self) -> dict | None:
        r = self.db.one("SELECT * FROM research_topics WHERE project_id=? AND status='unresolved' "
                        "ORDER BY priority, created_at LIMIT 1", (self.project_id,))
        return dict(r) if r else None

    def update_topic(self, tid: str, *, status: str | None = None, findings: str | None = None,
                     sources: list[str] | None = None, contradictions: list[str] | None = None,
                     verification: str | None = None) -> None:
        if status and status not in self.STATUSES:
            raise ValueError(status)
        sets, p = ["updated_at=?"], [utcnow().isoformat()]
        for col, v in (("status", status), ("findings", findings), ("verification", verification),
                       ("sources", json.dumps(sources) if sources is not None else None),
                       ("contradictions", json.dumps(contradictions) if contradictions is not None else None)):
            if v is not None:
                sets.append(f"{col}=?"); p.append(v)
        self.db.execute(f"UPDATE research_topics SET {', '.join(sets)} WHERE id=?", [*p, tid])

    # -- fetching ---------------------------------------------------------------
    def check_url(self, url: str) -> None:
        u = urlparse(url)
        if u.scheme != "https" or u.username is not None or u.port not in (None, 443):
            raise ResearchDenied("only public HTTPS URLs without credentials are fetched")
        host = (u.hostname or "").lower()
        if not any(host == d or host.endswith("." + d) for d in self.allowed):
            raise ResearchDenied(f"{host} is not in the research allowlist")

    def fetch(self, url: str) -> dict:
        """Return {"url", "changed", "text", "memory_id"}; raises ResearchDenied."""
        self.check_url(url)
        prev = self.db.one("SELECT * FROM documents WHERE url=?", (url,))
        if prev and prev["refresh_after"] and prev["refresh_after"] > utcnow().isoformat():
            return {"url": url, "changed": False, "text": prev["text"], "memory_id": None}
        req = urllib.request.Request(url, headers={"User-Agent": "agentfw-research/0.1"})
        if prev and prev["etag"]:
            req.add_header("If-None-Match", prev["etag"])
        try:
            opener = urllib.request.build_opener(_CheckedRedirect(self.check_url))
            with opener.open(req, timeout=self.timeout) as r:
                raw = r.read(self.max_bytes + 1)[: self.max_bytes]
                etag = r.headers.get("ETag")
                ctype = r.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            if e.code == 304 and prev:
                self._touch(url)
                return {"url": url, "changed": False, "text": prev["text"], "memory_id": None}
            raise
        body = raw.decode("utf-8", "replace")
        text = html_to_text(body) if "html" in ctype or body.lstrip().startswith("<") else body
        sha = hashlib.sha256(text.encode()).hexdigest()
        if prev and prev["sha"] == sha:
            self._touch(url)
            return {"url": url, "changed": False, "text": text, "memory_id": None}
        now = utcnow()
        self.db.execute("INSERT OR REPLACE INTO documents(id, url, sha, etag, fetched_at, refresh_after, text) "
                        "VALUES (?,?,?,?,?,?,?)", (prev["id"] if prev else new_id("DOC"), url, sha, etag,
                                                   now.isoformat(), (now + self.refresh).isoformat(), text))
        mid = self.memory.put(MemoryRecord(
            self.project_id, MemoryKind.FACT, text[:4000],
            Provenance(TrustLevel.EXTERNAL_UNTRUSTED, "web", url), summary=f"Document from {url}",
            confidence=0.4, tags=("research", urlparse(url).hostname or "")))
        return {"url": url, "changed": True, "text": text, "memory_id": mid}

    def _touch(self, url: str) -> None:
        self.db.execute("UPDATE documents SET refresh_after=? WHERE url=?",
                        ((utcnow() + self.refresh).isoformat(), url))
