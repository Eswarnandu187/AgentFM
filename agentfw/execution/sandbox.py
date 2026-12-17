"""Command execution.

LocalSandbox confines the working directory, scrubs the environment
(no API keys leak into child processes), enforces a timeout and caps
output. It is NOT a security boundary: a malicious command can still read
the rest of the disk. Use DockerSandbox (no network by default, memory and
CPU limits, only the workspace mounted) for untrusted code.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


class PathEscape(PermissionError):
    pass


def confine(workspace: Path, rel: str) -> Path:
    """Resolve `rel` inside the workspace or raise PathEscape."""
    p = (workspace / rel).resolve()
    ws = workspace.resolve()
    if p != ws and ws not in p.parents:
        raise PathEscape(f"{rel!r} is outside the workspace")
    if ".agentfw" in p.relative_to(ws).parts:
        raise PathEscape("the framework state directory is not accessible to tools")
    return p


@dataclass
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: int
    truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


_SAFE_ENV = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE", "LANG", "PATHEXT",
             "COMSPEC", "LOCALAPPDATA", "APPDATA")


def split_command(command: str | list[str]) -> list[str]:
    argv = shlex.split(command, posix=True) if isinstance(command, str) else list(command)
    if argv and argv[0] in ("python", "python3", "py"):
        argv[0] = sys.executable
    return argv


class LocalSandbox:
    kind = "local"

    def __init__(self, workspace: Path, max_output: int = 200_000):
        self.ws, self.max_output = workspace, max_output

    def env(self) -> dict[str, str]:
        e = {k: v for k, v in os.environ.items() if k.upper() in _SAFE_ENV}
        e.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        return e

    def run(self, command: str | list[str], timeout: float = 120, stdin: str | None = None,
            network: bool = False) -> SandboxResult:
        argv = split_command(command)
        t0 = time.monotonic()
        try:
            p = subprocess.run(argv, cwd=self.ws, env=self.env(), capture_output=True, text=True,
                               timeout=timeout, input=stdin, encoding="utf-8", errors="replace",
                               stdin=None if stdin is not None else subprocess.DEVNULL)
            out, err, code, to = p.stdout, p.stderr, p.returncode, False
        except subprocess.TimeoutExpired as e:
            out, err, code, to = _s(e.stdout), _s(e.stderr) + f"\nTIMEOUT after {timeout}s", 124, True
        except FileNotFoundError as e:
            out, err, code, to = "", f"command not found: {e}", 127, False
        ms = int((time.monotonic() - t0) * 1000)
        trunc = len(out) + len(err) > self.max_output
        return SandboxResult(code, out[-self.max_output // 2:], err[-self.max_output // 2:], to, ms, trunc)


def docker_status(timeout: float = 15) -> tuple[bool, str]:
    """(usable, detail). Usable means the docker CLI exists and the engine answers."""
    import shutil
    if not shutil.which("docker"):
        return False, "docker is not installed"
    try:
        p = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True, text=True,
                           timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return False, "docker engine did not answer"
    if p.returncode != 0 or not p.stdout.strip():
        return False, "the Docker engine is not running (start Docker Desktop)"
    return True, f"engine {p.stdout.strip()}"


class DockerSandbox(LocalSandbox):
    """Each command runs in a fresh, throwaway container.

    Isolation: only the workspace is mounted (at /workspace); no network unless the
    tool was authorised for it; read-only root filesystem with a private /tmp; all
    Linux capabilities dropped; no privilege escalation; memory, CPU and process
    limits. The container is killed on timeout.
    """
    kind = "docker"

    def __init__(self, workspace: Path, image: str = "python:3.12-slim", memory: str = "1g",
                 cpus: str = "1", max_output: int = 200_000):
        super().__init__(workspace, max_output)
        self.image, self.memory, self.cpus = image, memory, cpus

    def ensure_image(self, timeout: float = 900) -> None:
        if subprocess.run(["docker", "image", "inspect", self.image], capture_output=True,
                          stdin=subprocess.DEVNULL).returncode != 0:
            p = subprocess.run(["docker", "pull", self.image], capture_output=True, text=True, timeout=timeout,
                               stdin=subprocess.DEVNULL)
            if p.returncode != 0:
                raise RuntimeError(f"docker pull {self.image} failed: {p.stderr.strip()[-300:]}")

    def _translate(self, argv: list[str]) -> list[str]:
        ws = str(self.ws.resolve())
        out = []
        for i, a in enumerate(argv):
            if i == 0 and (a == sys.executable or Path(a).name.lower().startswith(("python", "py.exe"))
                           or a in ("py", "python3")):
                out.append("python")
                continue
            try:
                p = Path(a)
                if p.is_absolute() and str(p.resolve()).lower().startswith(ws.lower()):
                    out.append("/workspace/" + p.resolve().relative_to(self.ws.resolve()).as_posix())
                    continue
            except (OSError, ValueError):
                pass
            out.append(a)
        return out

    def run(self, command, timeout=120, stdin=None, network=False) -> SandboxResult:
        argv = shlex.split(command, posix=True) if isinstance(command, str) else list(command)
        name = f"agentfw-{os.getpid()}-{int(time.time() * 1000)}"
        docker = ["docker", "run", "--rm", "--name", name, "--network", "bridge" if network else "none",
                  "-m", self.memory, "--cpus", self.cpus, "--pids-limit", "256",
                  "--security-opt", "no-new-privileges", "--cap-drop", "ALL", "--read-only",
                  "--tmpfs", "/tmp:rw,size=256m", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HOME=/tmp",
                  "-v", f"{self.ws.resolve()}:/workspace", "-w", "/workspace"]
        if stdin is not None:
            docker.append("-i")
        docker += [self.image, *self._translate(argv)]
        t0 = time.monotonic()
        try:
            p = subprocess.run(docker, capture_output=True, text=True, timeout=timeout, input=stdin,
                               encoding="utf-8", errors="replace",
                               stdin=None if stdin is not None else subprocess.DEVNULL)
            out, err = p.stdout, p.stderr
            trunc = len(out) + len(err) > self.max_output
            return SandboxResult(p.returncode, out[-self.max_output // 2:], err[-self.max_output // 2:], False,
                                 int((time.monotonic() - t0) * 1000), trunc)
        except subprocess.TimeoutExpired as e:
            subprocess.run(["docker", "kill", name], capture_output=True, stdin=subprocess.DEVNULL)
            return SandboxResult(124, _s(e.stdout), _s(e.stderr) + f"\nTIMEOUT after {timeout}s (container killed)",
                                 True, int((time.monotonic() - t0) * 1000))


def _s(b) -> str:
    if b is None:
        return ""
    return b.decode("utf-8", "replace") if isinstance(b, bytes) else b
