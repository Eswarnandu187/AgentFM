# agentfw: an autonomous coding agent framework

A working implementation of the seven-layer architecture. It uses only the Python
standard library (3.10+): SQLite with FTS5, `ast`, `asyncio`, `urllib`, `http.server`
and `subprocess`. Every layer sits behind a contract in `agentfw/contracts/`, so any
component can be replaced without rebuilding the rest.

## Quick start

### Dashboard

On Windows, double-click **Start Dashboard.cmd**. It opens the local dashboard in your browser on an available port. Keep the launcher window open while you work. Press Ctrl+C there to stop that session. The URL in the launcher grants access to run code, so keep it private.

You can also start it from the repository folder.

```powershell
python -m agentfw serve --projects
python -m agentfw -w ./myproject serve
```

The first command lists immediate child folders with an AgentFW database and lets you create new workspaces. The second limits the dashboard to one folder. To try the offline calculator demo without overwriting existing files, create an empty workspace and select **New run → Offline calculator demo**.

- **Project names** appear in the sidebar and browser tab. Choose **+ New project** in the project selector, enter a name and optionally edit the suggested folder. Click the pencil beside the selector to rename a project. The name is saved locally, and the folder, files and run history stay in place. Projects with matching names show their folders in the selector.
- **Dashboard** tracks the selected run. Each sparkline shows counts in twelve equal intervals. The stage times reflect the latest recorded events. Older runs may have fewer stages.
- **Runs** lists history. A stale label means an unfinished run has had no events for ten minutes and this server has no active worker for it. Check other sessions before resuming.
- **Tasks** opens attempt history, dependencies, evidence and tool calls. **Activity** supports search, issue filters and pausing the feed. Pausing the feed leaves execution running.
- **Approvals** lets you inspect pending actions and approve or deny them. After the last decision, the server attempts to resume the run when the workspace is idle.
- **Research & plan** shows findings and decisions. **Model usage** groups recorded chat requests and tokens by model and role for the selected run or all runs in the workspace.
- **Knowledge**, **Files**, **Code graph** and **System** expose learned scores, ideas, project files, impact analysis, registered tools and model availability.

### Offline example and tests

```powershell
python examples/demo.py                     # offline: a scripted model drives the real framework
python -m unittest discover -v              # Docker tests skip if the engine is stopped
```

The demo shows the whole loop. A worker writes a buggy `divide()`, the evaluator
runs the tests and rejects it, and the error goes into the next attempt. The worker
fixes it, the evaluator verifies the fix, and the framework makes a git checkpoint.
The dependent README task then runs, the lesson is stored, the plan becomes a
skill and improvement ideas are proposed.

### With a real model

Set either or both NVIDIA credentials in the ignored `.env` beside the `agentfw` folder. Restart the dashboard after saving changes.

```
MINMAX_API_KEY=paste-your-shared-key-here
NVIDIA_API_KEY=paste-your-general-key-here
```

```powershell
python -m agentfw models                                     # which NIM models are live now
python -m agentfw -w ./myproject run "Write slugify.py with a slugify(text) function and unittest tests" --provider nim
python -m agentfw -w ./myproject serve                       # web UI in your browser
```

`MINMAX_API_KEY` applies to `moonshotai/kimi-k3.1-pro`, `minimaxai/minimax-m3.1-flash` and `poolside/laguna-xs-2.1`. With only that key configured, the hosted chat pool contains just these models. `NVIDIA_API_KEY` covers the remaining catalog and optional NIM embeddings. It also covers the three models when `MINMAX_API_KEY` is absent. The framework checks the key for each selected model and keeps a shared request budget.

In **New run → NVIDIA NIM**, keep **Automatic routing by task** for fallback or select one model for all roles. **System → Check NIM models** shows the associated environment variable and catalog status. Catalog presence does not guarantee capacity. CLI pins also accept `--model kimi-k3.1-pro`, `--model minimax-m3.1-flash`, or `--model laguna-xs-2.1`.

These three profiles request streamed completions with usage. The gateway assembles the response before agents parse actions. Kimi uses low reasoning effort. Worker requests use the model sampling defaults, including temperature 1 and top-p 0.95 for MiniMax and Laguna. Programmatic callers can supply HTTPS images with `ChatMessage("user", "Describe this", image_urls=(url,))`. The gateway filters out text-only providers.

### Supervised builds

```powershell
python -m agentfw -w ./myproject run "Build a CSV parser and a JSON exporter with independent tests, then verify a round trip" --provider auto --workers 3
python -m agentfw -w ./myproject status
```

1. The requirements agent extracts goals and open questions. The researcher inspects the code index and project memory, identifies gaps, and can request public HTTPS documentation from allowed domains. Its report records alternatives, an experiment, contradictions and unknowns. The framework records fetched URLs separately. Research is unverified input.
2. The planner receives the report and repository context and proposes interfaces, tradeoffs, dependencies, exact output files, effort and checks. The scheduler validates the graph and the evaluator independently reviews it. Rejection sends the previous proposal and feedback back to planning. A new question triggers more research.
3. One supervisor model reviews each ready batch and the final results. Its first successful model ID is pinned in SQLite across retries and resume. A hold or unavailable pinned model stops progress with an incomplete status. Use `resume RUN_ID` to retry.
4. Ready tasks with disjoint file lists build concurrently in temporary copies under `.agentfw`. Each copy excludes Git metadata, framework state, virtual environments, node_modules, dotenv files and links. Only verified, declared files are published after a baseline check. Tasks without file lists and overlapping writes run serially. Single-task batches operate directly in the workspace. Use Docker for untrusted commands. Local copies isolate ordinary file changes but cannot confine a hostile process.
5. Worker retries use the reasoning tier. The evaluator runs declared checks, and the framework re-runs distinct command checks on the integrated project. Failed checks or final supervisor rejection prevent completion and skill creation. Use repeatable checks without external side effects.

For literal text requirements the planner can use `file_equals`. The evaluator compares text through the read tool, including a trailing newline, without invoking a shell or a model. For example, `{"description":"Exact label","method":"file_equals","check":{"path":"red.txt","text":"RED"}}`.

The CLI and event log show each selected model. `status` includes the research, plan, supervisor, guidance and task file lists. The web overview shows the current supervisor and effort. Open the Plan tab to inspect findings, proposed experiments, sources, dependencies and checks.

### Model selection

| Work | Preferred route when available |
|---|---|
| Requirements, gap identification, small edits | Local Ollama, then MiniMax Flash or Nemotron Bolt |
| Research synthesis | Nemotron Lightning, GLM Flash, Nano Omni |
| Architecture and task planning | Nemotron Ultra, Kimi K3.1 Pro, then other reasoning models |
| Plan and code review | Nemotron Super VL, then other reasoning models |
| Implementation | Poolside Laguna XS, Qwen4 |
| Supervision, high-effort tasks and retries | Nemotron Ultra, then other reasoning models |

These are configurable workload preferences in `agentfw/models/catalog.py`. The learned router ranks candidates within a tier. `--provider auto` discovers local Ollama models and uses NIM when a key is present. With only NIM available even small requests consume hosted quota. Use `--provider ollama --model qwen2.5-coder:7b` for local-only inference with an installed model. Use `--provider nim --model ID` to force a specific hosted model for all roles.

The [FreeLLMAPI table](https://freellmapi.co/free-nvidia-api) lists 18 concrete IDs under its 20-model heading. The registry includes those IDs and existing live presets. Startup checks the [public NVIDIA catalog](https://integrate.api.nvidia.com/v1/models). If unreachable, the bundled list is used. Specialist endpoints such as translation, safety and calibration are excluded from agent chat. Models issue tool actions via JSON. Native tool support is optional.

[NVIDIA's FAQ](https://forums.developer.nvidia.com/t/nvidia-nim-faq/300317) describes free prototyping access with variable limits. Check your account before adjusting the shared NIM rate. Runs in one process share pacing, concurrency and 429 cooldowns across models. Separate processes have independent budgets. Automatic embeddings use local hashing to conserve quota. To use existing NIM vectors set `"embedder": "nim"`. These optional requests use the same budget and fall back to hashing when busy. Hosted inference sends selected project content to NVIDIA. Keep private data out of hosted runs.

Example `<workspace>/.agentfw/config.json` with the defaults for supervised runs

```json
{
  "provider": "auto",
  "max_workers": 3,
  "nim_rpm": 30,
  "nim_concurrency": 2,
  "plan_attempts": 3,
  "research_sources": 2,
  "embedder": "auto"
}
```

Set `research_sources` to zero to disable autonomous documentation fetching by the researcher. Configure `research_allowed_domains` to restrict public documentation hosts for all HTTP tools. The researcher uses model-proposed URLs and stored documents without a general web search API.

### All commands (each with `-w <workspace>`)

| Command | What it does |
|---|---|
| `run "goal"` / `resume RUN` | Start a run / continue a stopped or parked one |
| `serve [--port 8765]` | Web UI: start runs, watch tasks and events, approve actions, browse files, impact analysis, ideas, learning |
| `runs`, `status [RUN]`, `events RUN`, `stats RUN` | History, task states, step-by-step log, metrics |
| `approvals`, `approve ID`, `deny ID` | Actions waiting for your decision |
| `index`, `impact SYMBOL` | Code graph; what may break if a function changes |
| `learn [--export FILE.jsonl]` | Which model gets work verified; export verified fine-tuning data |
| `mcp` | Serve the tools to any MCP client over stdio |
| `models`, `env`, `tools`, `ideas [add TEXT]` | NIM catalogue, environment scan, tool registry, Idea Palette |

## Layer map

| Layer | Module | What it does |
|---|---|---|
| **Contracts** | `contracts/{memory,ontology,agent,tool,model,task}.py` | The six protocols, with their rules enforced in code |
| 1 Interaction | `interface/cli.py`, `interface/api.py`, `interface/ui/index.html` | CLI; local web UI + JSON API (token, host check, JSON-only POST) |
| | `interface/mcp_server.py` | MCP server: tools usable from Claude Code, IDEs and other MCP clients, with the same permission checks |
| 2 Intelligence | `intelligence/agents.py` | Requirements, Researcher, Planner, Evaluator, Supervisor and Worker (up to 8 tool rounds) |
| 3 Control | `control/orchestrator.py` | Composition root, DAG scheduler, parallel workers, persisted state machine, budgets, approvals, capacity waits, crash `resume`, learned model routing |
| 4 Knowledge | `knowledge/memory_store.py`, `knowledge/vectors.py` | Versioned memory; hybrid retrieval (keyword bm25 + vector similarity + graph); project isolation; untrusted content filtered |
| | `knowledge/graph_store.py`, `knowledge/context.py` | Typed graph checked against the ontology; Context Engine with per-role token budgets |
| | `knowledge/skills.py`, `knowledge/learning.py` | Skill Library; Knowledge Gainer (error→fix lessons, failed approaches, skills) |
| 5 Capabilities | `capabilities/environment.py` | Hardware, OS, toolchains, GPU, network, git, Ollama: no LLM calls |
| | `capabilities/codeintel.py`, `capabilities/jsparse.py` | Code graph for Python (`ast`) and JavaScript/TypeScript (pattern-based): impact analysis, test selection, unused code, retrieval |
| | `capabilities/research.py` | Research backlog, allowlisted fetcher, dedupe, refresh windows; output stored as untrusted |
| 6 Execution & safety | `execution/tools.py` | Tool registry, permission checks at execution time, approvals, idempotent replay, Tool Creation Engine (tested, human-approved, no self-granted permissions) |
| | `execution/sandbox.py` | `LocalSandbox` (confined, scrubbed env, timeouts); `DockerSandbox` (fresh container per command, no network, read-only root, capabilities dropped, limits, killed on timeout) |
| | `execution/recovery.py`, `execution/checkpoints.py` | Failure → recovery table; a git commit per verified task |
| 7 Infrastructure | `infra/db.py`, `infra/events.py`, `infra/config.py` | One SQLite database with versioned migrations, redacted events; config + `.env` |
| | `models/gateway.py`, `models/providers.py` | Cache, merging of identical requests, rate windows, circuit breaker, fallback down a list of live NIM models, retry of cut-off replies, prompt/reply traces |
| Improvement | `improvement/innovation.py`, `improvement/evaluation.py` | Idea Palette (never applied automatically); run metrics; ablation runner |
| | `improvement/router.py` | Learning level 3: per-role model router learned from verified outcomes; JSONL export of verified trajectories for fine-tuning |

## Safety properties (each covered by a test)

- A task reaches `done` only with passing evidence for every acceptance criterion,
  checked by an agent other than the one that did the work.
- Repeating the same approach with the same error blocks the task instead of looping.
- Installs, `git push`, network commands, system changes, recursive deletes and paths
  outside the workspace need approval or are denied, whatever the model says. This
  also applies to calls arriving over MCP and the web UI.
- Agent-created tools need passing tests and human approval, and can't hold
  permissions their creator lacks.
- Web content is stored as untrusted, left out of retrieval by default, and never
  placed in an instruction message.
- API keys live in `.env` or the shell, and are redacted from events, tool logs and
  exported data. Child processes get a scrubbed environment. The web UI never serves
  `.env` or the state folder.

## How complete is it? (honest status)

| Built and tested | Built, weaker than the original spec | Not built |
|---|---|---|
| All seven layers, the six contracts, persistence, recovery, approvals | **Web UI** is plain HTML/JS with a read-only file viewer, not React + Monaco editor + xterm terminal | **Fine-tuning a model** (the data export is ready; training happens elsewhere) |
| Learning levels 1–3 (memory, skills, learned model router) | **Vector search** is brute-force in SQLite, fine to ~100k memories; FAISS would scale further. The offline hashing embedder only catches similar wording; real semantic search needs NIM embeddings (opt in with the embedder setting) | OpenTelemetry export (events are in SQLite) |
| MCP server, live NIM runs (verified against real APIs) | **JavaScript/TypeScript** parsing is pattern-based, not Tree-sitter; unusual syntax can be missed. No other languages | A benchmark suite of 20–30 tasks for the ablation runner |
| | **Docker sandbox** is built but untested here (the engine wasn't running). `LocalSandbox` is **not** a security boundary | |

Even when every part works, the agent can still produce wrong results that pass its
own checks, because the model writes the checks. Give it small goals with exact
inputs, outputs and data formats, and check the result yourself.
