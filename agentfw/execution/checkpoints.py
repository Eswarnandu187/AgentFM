"""Checkpoints: git commit per completed task (manifest fallback without git).

Recovery restores from (DB state + this checkpoint), never by asking an LLM
to reconstruct what happened from conversation history.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from ..contracts.common import new_id, utcnow
from ..infra.db import Database

GIT_ID = ["-c", "user.name=agentfw", "-c", "user.email=agentfw@localhost", "-c", "commit.gpgsign=false"]


class CheckpointManager:
    def __init__(self, db: Database, workspace: Path, use_git: bool = True):
        self.db, self.ws = db, workspace
        self.use_git = use_git and shutil.which("git") is not None

    def _git(self, *args: str, check: bool = True) -> str:
        p = subprocess.run(["git", *GIT_ID, *args], cwd=self.ws, capture_output=True, text=True,
                           stdin=subprocess.DEVNULL)
        if check and p.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)}: {p.stderr.strip()}")
        return p.stdout.strip()

    def ensure_repo(self) -> None:
        if not self.use_git:
            return
        if not (self.ws / ".git").exists():
            self._git("init", "-q")
        excl = self.ws / ".git" / "info" / "exclude"
        excl.parent.mkdir(parents=True, exist_ok=True)
        cur = excl.read_text() if excl.exists() else ""
        if ".agentfw/" not in cur:
            excl.write_text(cur + "\n.agentfw/\n__pycache__/\n")

    def create(self, run_id: str, task_id: str | None, message: str) -> str:
        if self.use_git:
            self.ensure_repo()
            self._git("add", "-A")
            self._git("commit", "-q", "--allow-empty", "-m", message)
            ref, kind = self._git("rev-parse", "HEAD"), "git"
        else:
            ref, kind = self._manifest(), "manifest"
        cid = new_id("CKPT")
        self.db.execute("INSERT INTO checkpoints(id, run_id, task_id, kind, ref, at) VALUES (?,?,?,?,?,?)",
                        (cid, run_id, task_id, kind, ref, utcnow().isoformat()))
        return ref

    def _manifest(self) -> str:
        files = {}
        for p in sorted(self.ws.rglob("*")):
            rel = p.relative_to(self.ws).as_posix()
            if p.is_file() and not rel.startswith(".agentfw"):
                files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
        return json.dumps(files)

    def latest(self, run_id: str) -> dict | None:
        r = self.db.one("SELECT * FROM checkpoints WHERE run_id=? ORDER BY at DESC LIMIT 1", (run_id,))
        return dict(r) if r else None

    def rollback(self, ref: str) -> None:
        """Restore tracked workspace files to `ref` (git only). Untracked new files are kept."""
        if not self.use_git:
            raise RuntimeError("rollback needs git checkpoints")
        self._git("checkout", ref, "--", ".")
