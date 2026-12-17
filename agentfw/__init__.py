"""agentfw: a layered, autonomous coding-agent framework.

Layers (see README.md):
 1 interface      CLI, HTTP API
 2 intelligence   requirements, planner, worker, evaluator agents
 3 control        orchestrator, scheduler, state machine, budgets
 4 knowledge      memory, graph, context engine, skills, learning
 5 capabilities   environment awareness, code intelligence, research
 6 execution      sandbox, tools, permissions, recovery, checkpoints
 7 infra          SQLite, events, config, model gateway (models/)
"""
from .contracts.common import CONTRACT_VERSION

__version__ = "0.1.0"
__all__ = ["CONTRACT_VERSION", "__version__"]
