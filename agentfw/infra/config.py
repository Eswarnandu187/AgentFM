"""Configuration. Defaults here; overrides from <workspace>/.agentfw/config.json."""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    workspace: Path
    project_name: str = "default"
    # control
    max_workers: int = 3
    worker_max_rounds: int = 8
    capacity_wait_s: float = 5.0          # how long AWAITING_CAPACITY waits before retry
    # knowledge (ablation flags)
    use_memory: bool = True
    embedder: str = "auto"               # "auto" (local hash) | "nim" | "hash" | "off"
    use_skills: bool = True
    use_codeintel: bool = True
    use_router: bool = True               # learned model routing (learning level 3)
    record_traces: bool = True            # keep prompts/replies for routing and fine-tuning data
    token_budget: int = 6000              # per context packet
    # execution
    sandbox: str = "local"                # "local" | "docker"
    docker_image: str = "python:3.12-slim"
    command_timeout_s: float = 120
    git_checkpoints: bool = True
    # capabilities
    research_allowed_domains: list[str] = field(default_factory=lambda: [
        "docs.python.org", "pypi.org", "developer.mozilla.org", "docs.nvidia.com",
        "fastapi.tiangolo.com", "github.com", "raw.githubusercontent.com"])
    research_max_bytes: int = 2_000_000
    network_probe: bool = True
    # models
    provider: str = "auto"                # "auto" | "nim" | "ollama" | "demo"
    model: str | None = None
    nim_rpm: int = 30
    nim_concurrency: int = 2
    plan_attempts: int = 3
    research_sources: int = 2

    def __post_init__(self):
        if min(self.nim_rpm, self.nim_concurrency, self.max_workers, self.plan_attempts) < 1:
            raise ValueError("Rate, concurrency, workers and plan attempts must be positive")
        if self.research_sources < 0:
            raise ValueError("research_sources cannot be negative")

    @property
    def state_dir(self) -> Path:
        return self.workspace / ".agentfw"

    @property
    def db_path(self) -> Path:
        return self.state_dir / "state.db"

    @classmethod
    def load(cls, workspace: str | Path, **overrides) -> "Config":
        ws = Path(workspace).resolve()
        ws.mkdir(parents=True, exist_ok=True)
        data: dict = {}
        f = ws / ".agentfw" / "config.json"
        if f.exists():
            data = json.loads(f.read_text(encoding="utf-8"))
        known = {fl.name for fl in dataclasses.fields(cls)} - {"workspace"}
        data = {k: v for k, v in data.items() if k in known}
        data.update({k: v for k, v in overrides.items() if v is not None and k in known})
        return cls(workspace=ws, **data)

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["workspace"] = str(self.workspace)
        return d


PLACEHOLDER_PREFIX = "paste-"


def load_dotenv(*paths: Path) -> list[str]:
    """Load KEY=VALUE lines from .env files into os.environ.

    Variables already set in the shell win. Values are never printed or logged;
    the names loaded are returned. Child processes the agent runs get a scrubbed
    environment (execution/sandbox.py), so keys never reach generated code.
    """
    loaded = []
    for p in paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.removeprefix("export ").strip()
            val = val.strip().strip('"').strip("'")
            if not val or val.startswith(PLACEHOLDER_PREFIX) or key in os.environ:
                continue
            os.environ[key] = val
            loaded.append(key)
    return loaded
