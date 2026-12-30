# Agent Quota Relay

A lightweight, pure-Python **quota-aware coding task queue and auto-resume orchestrator** for AI coding agents.

When your active model hits a daily limit or `429` rate limit, Agent Quota Relay automatically **fails over to the next configured model** (A → B → C). If every eligible model is cooling down, it **parks the task in `WAITING_QUOTA`** inside SQLite and **auto-resumes it as soon as a cooldown expires** — with zero lost work.

Each task runs inside an isolated `mesh/<task_id>` git worktree, passes an optional test gate, and streams live progress, cooldown countdowns, and colored git diffs to a single-file FastAPI + SSE dashboard at `http://127.0.0.1:8765`.

> **Workers:** Supports OpenCode v2, Antigravity, GitHub Copilot CLI, and OpenAI Codex CLI. Each installed, enabled CLI can participate in model failover.
>
> **Package / CLI name note:** The Python package, CLI command, and environment variables use `slim_mesh` / `slim-mesh` / `SLIM_MESH_*`.

---

## How It Works

```text
Add Task (Web UI or CLI)
   │
   ▼
SQLite WAL queue (slim_mesh.db) ──► Scheduler Loop (slim_mesh/scheduler.py)
                                          │
                  ┌───────────────────────┴───────────────────────┐
                  ▼                                               ▼
   Create isolated git worktree                   All eligible models cooling down?
   branch mesh/<task_id>                            ──► Park in WAITING_QUOTA
                  │                                     (auto-resume at cooldown_until)
                  ▼
   OpenCode / Copilot / Codex / Antigravity (model failover on quota)
                  │
                  ▼
   Optional test_cmd  ──►  Commit on mesh/<task_id>
                  │
                  ▼
   REVIEW (inspect diff → Merge / Discard) — or auto-merge if enabled
```

### Pipeline Stages
| Stage | Meaning |
|---|---|
| `QUEUED` | Waiting to be picked up by the scheduler (ordered by priority: `high` → `normal` → `low`). |
| `RUNNING` | Executing inside an isolated git worktree on branch `mesh/<task_id>`. |
| `WAITING_QUOTA` | All eligible models hit quota limits; parked with a `next_retry_at` timestamp and auto-resumed automatically. |
| `REVIEW` | Changes committed on `mesh/<task_id>` (and optional test command finished). Ready for diff inspection and Merge/Discard. |
| `MERGED` | Branch merged into your target repository's base branch and worktree cleaned up. |
| `FAILED` | Exhausted non-quota retries or misconfiguration (inspect the task event log and click **Retry** after fixing). |

---

## Quick Start

### 1. Prerequisites
- **Python 3.12+**
- **Git** (available on `PATH`)
- At least one worker CLI:
  - **[OpenCode v2](https://opencode.ai):** `npm install -g @opencode/cli` (requires Node.js & npm), then run `opencode --version` and `opencode models`.
  - **GitHub Copilot CLI:** Install with `npm install -g @github/copilot` and authenticate.
  - **Codex CLI:** Install with `npm install -g @openai/codex` and authenticate.
  - **Antigravity CLI:** Supported when installed and authenticated.
  > If npm warns that OpenCode install scripts are not covered by `allowScripts`, verify with `opencode --version` and `opencode models`, or allow it once with `npm install -g --allow-scripts=@opencode/cli`.

### 2. Clone & Install

**Windows (PowerShell):**
```powershell
git clone https://github.com/vignesh2396/Agent-Quota-Relay.git
cd Agent-Quota-Relay
python -m pip install -e ".[dev]"
Copy-Item slim_mesh.yaml.example slim_mesh.yaml
```

**macOS / Linux:**
```bash
git clone https://github.com/vignesh2396/Agent-Quota-Relay.git
cd Agent-Quota-Relay
python3 -m pip install -e ".[dev]"
cp slim_mesh.yaml.example slim_mesh.yaml
```

*(Runtime-only install without pytest/ruff: `python -m pip install -e .`)*

### 3. Pick Your Models
Run `opencode models` to see the exact model IDs currently available on your system, then edit `slim_mesh.yaml` so your preferred order is listed under `opencode.models`:

```yaml
opencode:
  binary: opencode
  models:
    - id: "opencode/deepseek-v4.1-flash-free"
      free: true
    - id: "opencode/big-pickle"
      free: true
    - id: "opencode/flint-v1.1-free"
      free: true
    # Add paid models with `free: false` to restrict sensitive tasks to paid tiers.
```

Models are tried **top to bottom**. Set `free: false` on paid models so you can uncheck **Allow free models** (or pass `--no-free`) for private tasks.
GitHub Copilot and Codex models are listed under `github_copilot.models` and `codex.models`; the defaults are Copilot Fusion (`fusion`) and Codex `gpt-6.2-sol`. Both are marked paid. Each provider runs only when its CLI is installed and enabled.

### 4. Verify Your Setup
```bash
slim-mesh doctor
```
*(Or `python -m slim_mesh doctor`.)*

Expected output shows `"ok": true` for `git` and each installed worker CLI, your resolved `config` path, `"db_ok": true`, and your configured `models` list.

### 5. Start the Dashboard & Auto-Resume Scheduler
```bash
slim-mesh serve
```
Open **`http://127.0.0.1:8765`** in your browser.

---

## Windows Standalone Executable (`slim-mesh.exe`)

`slim-mesh.exe` packages Agent Quota Relay as a portable Windows `--onefile` console executable with the dashboard UI and default template bundled inside.

- **Double-click (no arguments):** Starts the server and opens the dashboard once `/api/health` is ready (or opens the existing dashboard and exits if already running on the configured port). Press `Ctrl+C` or close the console window to stop. Pass `--no-browser` to skip launching a browser.
- **Terminal / CLI mode:** Supports all subcommands (`slim-mesh.exe doctor`, `slim-mesh.exe serve`, `slim-mesh.exe add ...`, `slim-mesh.exe list`, etc.).
- **`PATH` prerequisites:** Python is not required to run `slim-mesh.exe`, but **`git`** and at least one enabled worker CLI (`opencode`, `agy`, `copilot`, or `codex`) must be available on `PATH`. Run `slim-mesh.exe doctor` to verify.
- **Config & data location:** When running as `slim-mesh.exe`, configuration is resolved in order:
  1. `--config <path>`
  2. `SLIM_MESH_CONFIG` environment variable
  3. `slim_mesh.yaml` placed next to `slim-mesh.exe` (portable mode)
  4. `%LOCALAPPDATA%\AgentQuotaRelay\slim_mesh.yaml` (auto-seeded on first run if no config exists, with `slim_mesh.db` and `logs\slim_mesh.log` stored alongside it)

### Building `slim-mesh.exe` From Source
Requires **Python 3.12** on Windows:
```powershell
pwsh -File scripts/build_exe.ps1
```
This creates an isolated `.venv-build` (`requirements.txt`, `pyinstaller==6.22.3`, `pillow`), generates `assets/slim_mesh.ico`, and writes `dist\slim-mesh.exe` and `dist\slim-mesh.exe.sha256` (unsigned by default; optionally set `SLIM_MESH_SIGN_CERT_PATH` or `SLIM_MESH_SIGN_CERT_THUMBPRINT` to sign with `signtool.exe`).

---

## Use `slim-mesh` Globally From Any Project

After `pip install -e .`, the `slim-mesh` command is available everywhere — just point `SLIM_MESH_CONFIG` at your central `slim_mesh.yaml` so every terminal shares the same queue, cooldown database, and model list.

**Windows (PowerShell — persists for your user):**
```powershell
[Environment]::SetEnvironmentVariable("SLIM_MESH_CONFIG", "C:\Dev\Agent-Quota-Relay\slim_mesh.yaml", "User")
```
Open a **new** terminal and confirm from any other folder:
```powershell
cd $env:TEMP
slim-mesh doctor
```

**macOS / Linux (`~/.bashrc` or `~/.zshrc`):**
```bash
export SLIM_MESH_CONFIG="$HOME/Dev/Agent-Quota-Relay/slim_mesh.yaml"
```

---

## Walkthrough: Your First Task

1. Start the server with `slim-mesh serve` and open `http://127.0.0.1:8765`.
2. In **Add Task (Direct to QUEUED)**:
   - **Title:** short label (e.g., `Add retry helper`)
   - **Target Git Repo Path:** absolute path to any local git repository with at least one commit
   - **Prompt for OpenCode:** exact change to implement
   - **Optional Test Command:** e.g., `pytest -q` or `npm test` (runs after OpenCode finishes)
   - **Priority:** `high`, `normal`, or `low`
   - **Run After:** optional ISO-8601 UTC timestamp to defer execution
   - **Allow free models:** leave checked to allow `free: true` models
   - **Auto-merge if tests pass:** leave unchecked to review the diff first
3. Click **Queue Task**.
4. Watch the task appear in **Task Queue** and click it to open **Execution Inspector**:
   - Live SSE events show worktree creation, active model dispatch, failover events, OpenCode JSONL progress, test gate results, and commit SHA.
   - Header pills show ticking cooldown timers for any rate-limited model.
   - Use **Wake Scheduler** to run a dispatch cycle immediately or **Clear Cooldowns** to retry cooled-down models early.
5. Once the task reaches **`REVIEW`**, inspect the colored diff and choose **Merge** or **Discard** (or **Retry** / **Cancel** on applicable states).

You can also do the exact same flow from the terminal:
```bash
slim-mesh add --title "Add retry helper" --prompt "Add exponential backoff to client.py" --repo /path/to/repo --test-cmd "pytest -q"
slim-mesh list
slim-mesh diff <task_id>
slim-mesh merge <task_id>
```

---

## How Failover & Auto-Resume Work

1. **Same-cycle model failover:** If Model A returns a quota error (`429`, `Free usage limit reached`, `rate limit`, `quota exceeded`, `too many requests`, `at capacity`, `overloaded`), Agent Quota Relay immediately records a cooldown for Model A and tries Model B (then C, etc.) inside the same worktree during the same cycle.
2. **Exponential backoff (honors `Retry-After`):**
   - Repeated quota hits step up: **`5m → 15m → 45m → ...` capped at `6h`** (configurable via `cooldown_base_seconds` and `cooldown_max_seconds`).
   - If the provider reports a `Retry-After` duration in seconds, that value is used (clamped to the configured max).
   - A successful run clears that model's cooldown immediately.
3. **`WAITING_QUOTA` parking:** When every eligible model is cooling down, the task moves to `WAITING_QUOTA` with `next_retry_at` set to the earliest cooldown expiry.
4. **Crash & restart safety:** State lives in SQLite WAL (`slim_mesh.db`). On restart, orphaned `RUNNING` tasks are recovered safely and `WAITING_QUOTA` tasks resume automatically when their timer expires.

---

## CLI Reference

Pass `--config /path/to/slim_mesh.yaml` before any subcommand to override `SLIM_MESH_CONFIG`.

| Command | Description |
|---|---|
| `slim-mesh serve [--host HOST] [--port PORT] [--no-scheduler]` | Start the FastAPI dashboard and background scheduler loop. |
| `slim-mesh add --title "..." --prompt "..." --repo PATH [opts]` | Queue a task. Optional flags: `--base-branch`, `--test-cmd`, `--priority {high,normal,low}`, `--run-after ISO`, `--no-free`, `--auto-merge`. |
| `slim-mesh list [--status STATUS] [--json]` | List queued/active/completed tasks. |
| `slim-mesh status` | Print pipeline counts, DB path, cooldowns, and configured models as JSON. |
| `slim-mesh run-once` | Execute a single deterministic scheduler cycle (useful for cron or debugging). |
| `slim-mesh watch [--interval SEC]` | Stream live status counts in the terminal until `Ctrl+C`. |
| `slim-mesh diff <task_id>` | Print the git diff between the task branch and base branch. |
| `slim-mesh merge <task_id>` | Merge a `REVIEW` task branch back into the target repo. |
| `slim-mesh discard <task_id>` | Remove the task worktree and branch and mark it cancelled. |
| `slim-mesh retry <task_id>` | Re-queue a failed/cancelled/review task (resets retry count). |
| `slim-mesh cancel <task_id>` | Cancel a queued or waiting task. |
| `slim-mesh cooldowns [--clear]` | List model cooldowns or clear all active cooldowns. |
| `slim-mesh doctor` | Check Python, Git, OpenCode CLI, config resolution, DB integrity, and models. |

---

## Configuration & Environment Variables

### `slim_mesh.yaml`
Copy [slim_mesh.yaml.example](slim_mesh.yaml.example) to `slim_mesh.yaml` (gitignored). **Never put API keys or secrets in `slim_mesh.yaml`.**

| Key | Default | Notes |
|---|---|---|
| `db_path` | `./slim_mesh.db` | Relative paths resolve next to `slim_mesh.yaml`. |
| `server.host` | `127.0.0.1` | Loopback only by default. |
| `server.port` | `8765` | Change if another local service uses `8765`. |
| `scheduler.poll_seconds` | `10` | Seconds between scheduler polls when idle. |
| `scheduler.max_retries` | `2` | Retries for **non-quota** errors (`429` cooldowns do not burn retries). |
| `scheduler.max_concurrency` | `3` | Maximum parallel tasks/subtasks running simultaneously across distinct models. |
| `scheduler.task_timeout_seconds` | `600` | Max runtime per model attempt before process-tree termination. |
| `scheduler.idle_timeout_seconds` | `120` | Max silence (no stdout/stderr output) before treating a run as stalled and rotating to the next model (`0` disables). |
| `scheduler.timeout_cooldown_seconds` | `120` | Short cooldown applied after a timeout/stall before retrying that model. |
| `scheduler.test_timeout_seconds` | `120` | Max runtime for `test_cmd`. |
| `scheduler.cooldown_base_seconds` | `300` | Initial cooldown duration (`5m`). |
| `scheduler.cooldown_max_seconds` | `21600` | Maximum exponential backoff cap (`6h`). |
| `opencode.binary` | `opencode` | Executable name or path resolved via `PATH`. |
| `opencode.models` | 8 free v2 models | Ordered list of `{id: "...", free: true\|false}` entries. |
| `antigravity.enabled` | `true` | Enables `AntigravityAdapter` when `agy` binary is found. |
| `antigravity.binary` | `agy` | Executable name/path; auto-checks `~/.gemini/bin/agy.exe` on Windows. |
| `antigravity.models` | 4 free models | Subset of `agy models` (`gemini-helium-{high,medium}`, `gemini-4-hydrogen-{high,medium}`). |
| `github_copilot.enabled` | `true` | Enables GitHub Copilot CLI when its binary is found. |
| `github_copilot.binary` | `copilot` | Executable name/path resolved via `PATH`. |
| `github_copilot.models` | Copilot Fusion | Ordered list of `{id: "...", free: true\|false}` entries. |
| `codex.enabled` | `true` | Enables Codex CLI when its binary is found. |
| `codex.binary` | `codex` | Executable name/path resolved via `PATH`. |
| `codex.models` | `gpt-6.2-sol` | Ordered list of `{id: "...", free: true\|false}` entries. |
| `rotation` | interleaved | Optional explicit list of `"worker/model"` keys overriding the default interleaved order. |

### Environment Variables
| Variable | Purpose |
|---|---|
| `SLIM_MESH_CONFIG` | Path to a default `slim_mesh.yaml` so `slim-mesh` works from any directory. |
| `SLIM_MESH_DB` | Override `db_path` without editing `slim_mesh.yaml`. |
| `SLIM_MESH_TOKEN` | Optional bearer token guarding `/api/*` endpoints (except `/` and `/api/health`). Set this if you ever bind beyond `127.0.0.1`. |

### HTTP & SSE API
| Endpoint | Purpose |
|---|---|
| `GET /` | Single-file live dashboard UI |
| `GET /api/health` | Health check for DB and worker adapters |
| `GET /api/stream` | Server-Sent Events (`snapshot` frames on state changes; `?once=true` for one-shot) |
| `GET /api/tasks`, `POST /api/tasks` | List or create tasks |
| `GET /api/tasks/{id}`, `GET /api/tasks/{id}/diff` | Task details, event timeline, and git diff |
| `POST /api/tasks/{id}/{merge,discard,retry,cancel}` | Task lifecycle actions |
| `POST /api/tasks/split`, `POST /api/tasks/plan` | Queue parallel subtasks + auto-combine task, or generate an AI split preview |
| `GET /api/models`, `POST /api/models/{toggle,demote,rotation/reset}` | Model rotation order, telemetry counts, disable/enable toggle, and reset |
| `GET /api/cooldowns`, `POST /api/cooldowns/clear` | Inspect or clear cooldowns |
| `POST /api/runner/trigger` | Immediately wake and run one scheduler cycle |
| `GET /api/lessons?q=...` | Full-text search (SQLite FTS5) over past task summaries |

---

## Privacy & Safety

- **Free model retention:** Free OpenCode tiers impose unpublished daily limits and may log or retain prompts upstream. Uncheck **Allow free models** (or pass `--no-free`) for sensitive tasks once you add a paid model with `free: false`.
- **Secret redaction:** Common API keys and tokens are redacted from stored event logs and error messages before hitting SQLite.
- **Worker permissions:** Copilot runs with `--allow-all-tools`, so it can use its tools without per-action approval; run it only against trusted repositories. Codex runs with the `workspace-write` sandbox and approvals disabled. Both are launched from the per-task worktree.
- **Isolated git worktrees:** Tasks run inside `<target-repo>/.mesh_worktrees/<task_id>` on branch `mesh/<task_id>`, leaving your checked-out working tree untouched until you merge. Creating a task worktree idempotently adds `.mesh_worktrees/` to the target repo's `.git/info/exclude` (via `git rev-parse --git-path info/exclude`, including linked worktrees), and the `.mesh_worktrees/` parent directory is removed once its last task worktree is removed or creation fails. A post-run containment check flags `CONTAINMENT_VIOLATION` (`FAILED`) if a worker modifies or commits to the main repo directly.
- **Mid-run failover & handoff:** Structured quota error events and stderr 429s abort immediately instead of waiting for timeout, stalled/timed-out models rotate to the next eligible model with a short cooldown, and partial worktree progress + recent logs are persisted in SQLite (`handoff_context`) for the next model or `WAITING_QUOTA` auto-resume.
- **Safe test gate:** `test_cmd` executes with `shell=False` via `shlex.split` and is checked against a dangerous-command blocklist before running.
- **Dirty repo protection:** Merging is blocked cleanly (`409`) if your target repository has uncommitted conflicting state; work stays safe on `mesh/<task_id>`.
- **Loopback by default:** The dashboard binds to `127.0.0.1:8765`. Set `SLIM_MESH_TOKEN` before exposing it over a LAN or reverse proxy.

---

## Troubleshooting

- **Worker CLI not found in `slim-mesh doctor`:** Install the provider CLI, open a new terminal so `PATH` refreshes, and confirm its version command works. You can set its `binary` field in `slim_mesh.yaml` to a full path.
- **Port `8765` already in use:** Start on another port with `slim-mesh serve --port 8766` (or update `server.port` in `slim_mesh.yaml`).
- **Every task jumps straight to `WAITING_QUOTA`:** All configured models are in cooldown. Check the header countdown pills or run `slim-mesh cooldowns`. Free-tier quotas rotate; run `opencode models` to update your list or run `slim-mesh cooldowns --clear` to test early.
- **Merge blocked / conflict:** Inspect `slim-mesh diff <task_id>`, commit or stash changes in your target repo, and retry **Merge** (or merge `mesh/<task_id>` manually with git).
- **Task fails with `allow_free_models=False` error:** Add at least one model with `free: false` under an enabled provider's `models` list before unchecking **Allow free models**.
- **Target repo error:** The target directory must already be a valid git repository with at least one commit on its base branch.

---

## Extending With More Coding Agents

To add another worker (e.g., Cline CLI or a custom agent), subclass `WorkerAdapter` in `slim_mesh/workers.py` and pass it in `adapters=[...]` to `MeshScheduler`:

```python
from collections.abc import Callable
from pathlib import Path
from slim_mesh.workers import RunResult, WorkerAdapter


class MyAgentAdapter(WorkerAdapter):
    name = "my-agent"

    def is_available(self) -> tuple[bool, str]:
        return True, "ready"

    def run_task(
        self,
        prompt: str,
        model: str,
        worktree_path: Path,
        timeout_seconds: int,
        on_log: Callable[[str], None] | None = None,
    ) -> RunResult:
        # Execute your CLI inside worktree_path and return:
        # status="ok" | "quota_exceeded" | "error"
        return RunResult(status="ok", output="done", model=model, worker=self.name)
```

---

## Development & Tests

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest tests -q
```

### Repository Layout
```text
slim_mesh/
  config.py          Typed YAML configuration loader
  safety.py          Secret redaction & dangerous-command blocklist
  db.py              SQLite WAL store (tasks, model_cooldowns, task_events, lessons_fts)
  worktree.py        Isolated mesh/<task_id> git worktrees, test gate, diff, merge/discard
  workers.py         Pluggable WorkerAdapter and CLI worker adapters
  scheduler.py       Quota-aware failover & WAITING_QUOTA auto-resume loop
  server.py          FastAPI REST + SSE server
  static/index.html  Single-file dark-mode dashboard (no npm build step)
  cli.py             CLI commands (serve, add, list, diff, merge, doctor, ...)
tests/               Isolated pytest suite (fake worker + temp git repos)
_pytest_isolation.py Network, subprocess, and repository-write isolation guards
slim_mesh.yaml.example
```
