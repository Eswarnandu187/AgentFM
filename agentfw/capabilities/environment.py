"""Environment Awareness Engine: deterministic discovery, zero LLM calls."""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

TOOLCHAINS = {
    "python": ["python", "--version"], "node": ["node", "--version"], "npm": ["npm", "--version"],
    "java": ["java", "-version"], "gcc": ["gcc", "--version"], "g++": ["g++", "--version"],
    "clang": ["clang", "--version"], "go": ["go", "version"], "rustc": ["rustc", "--version"],
    "dotnet": ["dotnet", "--version"], "docker": ["docker", "--version"], "git": ["git", "--version"],
    "nvcc": ["nvcc", "--version"], "pytest": ["pytest", "--version"],
}


def _run(argv: list[str], cwd: str | None = None, timeout: float = 5) -> str | None:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=cwd,
                           stdin=subprocess.DEVNULL)
        out = (p.stdout or p.stderr).strip()
        return out if p.returncode == 0 or out else None
    except (OSError, subprocess.SubprocessError):
        return None


def ram_bytes() -> tuple[int | None, int | None]:
    """(total, available)."""
    try:
        if sys.platform == "win32":
            class MS(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
            m = MS(); m.len = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.total, m.avail
        if Path("/proc/meminfo").exists():
            info = dict(l.split(":", 1) for l in Path("/proc/meminfo").read_text().splitlines() if ":" in l)
            kb = lambda k: int(info[k].strip().split()[0]) * 1024
            return kb("MemTotal"), kb("MemAvailable")
        if sys.platform == "darwin":
            out = _run(["sysctl", "-n", "hw.memsize"])
            return (int(out), None) if out else (None, None)
    except Exception:
        pass
    return None, None


def gpus() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                "--format=csv,noheader,nounits"])
    res = []
    for line in (out or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            res.append({"name": parts[0], "memory_total_mb": int(parts[1]), "memory_used_mb": int(parts[2]),
                        "driver": parts[3]})
    return res


def network_ok(host: str = "1.1.1.1", port: int = 443, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ollama_models(base: str = "http://localhost:11434") -> list[str] | None:
    try:
        import json
        with urllib.request.urlopen(f"{base}/api/tags", timeout=1.0) as r:
            return [m["name"] for m in json.loads(r.read())["models"]]
    except Exception:
        return None


def git_state(workspace: Path) -> dict | None:
    if not shutil.which("git") or not (workspace / ".git").exists():
        return None
    return {"branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], str(workspace)),
            "modified": (_run(["git", "status", "--porcelain"], str(workspace)) or "").splitlines()[:50],
            "head": _run(["git", "rev-parse", "--short", "HEAD"], str(workspace))}


def installed_packages(limit: int = 200) -> dict[str, str]:
    try:
        from importlib.metadata import distributions
        return dict(sorted({d.metadata["Name"]: d.version for d in distributions() if d.metadata["Name"]}.items())[:limit])
    except Exception:
        return {}


def scan(workspace: Path, probe_network: bool = True) -> dict:
    total, avail = ram_bytes()
    disk = shutil.disk_usage(workspace)
    tools = {}
    for name, argv in TOOLCHAINS.items():
        if shutil.which(argv[0]):
            out = _run(argv)
            tools[name] = (out or "present").splitlines()[0][:80]
    return {
        "os": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "cpu": {"cores_logical": os.cpu_count(), "processor": platform.processor()},
        "ram_gb": {"total": round(total / 2**30, 1) if total else None,
                   "available": round(avail / 2**30, 1) if avail else None},
        "disk_gb": {"total": round(disk.total / 2**30, 1), "free": round(disk.free / 2**30, 1)},
        "gpus": gpus(),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "toolchains": tools,
        "python_packages": installed_packages(),
        "network": {"internet": network_ok() if probe_network else None},
        "models": {"ollama_local": ollama_models() if probe_network else None,
                   "nvidia_nim_key_present": bool(os.environ.get("NVIDIA_API_KEY") or os.environ.get("MINMAX_API_KEY")),
                   "minmax_key_present": bool(os.environ.get("MINMAX_API_KEY"))},
        "repository": git_state(workspace),
    }


def summarize(env: dict) -> str:
    g = env["gpus"]
    lines = [
        f"OS: {env['os']['system']} {env['os']['release']} ({env['os']['machine']})",
        f"CPU cores: {env['cpu']['cores_logical']}; RAM: {env['ram_gb']['total']} GB total, "
        f"{env['ram_gb']['available']} GB free; disk free: {env['disk_gb']['free']} GB",
        f"GPU: {', '.join(x['name'] + ' ' + str(x['memory_total_mb']) + 'MB' for x in g) if g else 'none detected (no CUDA)'}",
        f"Python {env['python']['version']}; toolchains: {', '.join(env['toolchains']) or 'none'}",
        f"Internet: {env['network']['internet']}; local Ollama models: {env['models']['ollama_local']}",
    ]
    if env["repository"]:
        lines.append(f"Git branch {env['repository']['branch']}, {len(env['repository']['modified'])} modified files")
    return "\n".join(lines)
