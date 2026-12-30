"""Command-line interface for Slim Mesh (`slim-mesh` or `python -m slim_mesh`)."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from datetime import UTC, datetime
from pathlib import Path

import uvicorn

from slim_mesh.awake import keep_awake
from slim_mesh.config import MeshConfig, is_frozen, load_config, worker_model_specs
from slim_mesh.db import IdempotencyConflictError, MeshDB
from slim_mesh.scheduler import MeshScheduler
from slim_mesh.server import create_app
from slim_mesh.usage import probe_agy_usage
from slim_mesh.workers import (
    AntigravityAdapter,
    CodexAdapter,
    GitHubCopilotAdapter,
    OpenCodeAdapter,
)
from slim_mesh.worktree import discard_task_worktree, get_task_diff, merge_task_branch


def _fmt_ts(ts: float | None) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2))


def _connect_host(host: str) -> str:
    h = (host or "").strip()
    if h in ("", "0.0.0.0", "::"):
        return "127.0.0.1"
    return h


def _dashboard_url(host: str, port: int) -> str:
    h = _connect_host(host)
    if ":" in h and not h.startswith("["):
        h = f"[{h}]"
    return f"http://{h}:{port}"


def _is_server_healthy(url: str, timeout: float = 10.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{url}/api/health", timeout=timeout) as resp:
            if getattr(resp, "status", None) != 200:
                return False
            payload = json.loads(resp.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, TimeoutError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("status") == "ok"


def _open_browser(url: str) -> bool:
    return bool(webbrowser.open(url))


def _wait_and_open_browser(
    url: str, stop_event: threading.Event, timeout: float = 30.0
) -> bool:
    deadline = time.monotonic() + timeout
    while not stop_event.is_set():
        if _is_server_healthy(url, timeout=10.0):
            _open_browser(url)
            return True
        if time.monotonic() >= deadline:
            return False
        if stop_event.wait(0.15):
            return False
    return False


def _find_missing_prerequisites(config: MeshConfig) -> list[str]:
    warnings: list[str] = []
    if not shutil.which("git"):
        warnings.append("git not found on PATH; isolated task worktrees require Git.")
    oc_exe = OpenCodeAdapter(binary=config.opencode.binary).resolve_binary()
    ag_exe = (
        AntigravityAdapter(binary=config.antigravity.binary).resolve_binary()
        if config.antigravity.enabled
        else None
    )
    copilot_exe = (
        GitHubCopilotAdapter(binary=config.github_copilot.binary).resolve_binary()
        if config.github_copilot.enabled
        else None
    )
    codex_exe = (
        CodexAdapter(binary=config.codex.binary).resolve_binary()
        if config.codex.enabled
        else None
    )
    if not any((oc_exe, ag_exe, copilot_exe, codex_exe)):
        warnings.append(
            "No coding worker CLI (opencode / agy / copilot / codex) found on PATH; "
            "tasks will fail until a worker CLI is installed."
        )
    return warnings


def _warn_missing_prerequisites(config: MeshConfig) -> list[str]:
    warnings = _find_missing_prerequisites(config)
    for msg in warnings:
        print(f"[slim-mesh] WARNING: {msg}", file=sys.stderr)
    return warnings


def _check_db_readonly(db_path: Path) -> tuple[bool, bool, str]:
    if not db_path.exists():
        return (
            False,
            False,
            "database not yet created (initialized on first task or serve)",
        )
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(
            f"{db_path.resolve().as_uri()}?mode=ro",
            uri=True,
            timeout=5.0,
        )
        row = conn.execute("PRAGMA quick_check;").fetchone()
        ok = bool(row and row[0] == "ok")
        detail = "ok" if ok else str(row[0] if row else "check failed")
        return True, ok, detail
    except sqlite3.Error as exc:
        return True, False, str(exc)
    finally:
        if conn is not None:
            conn.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slim-mesh",
        description="Quota-aware coding task queue and multi-worker orchestrator.",
    )
    parser.add_argument("--config", default=None, help="Path to slim_mesh.yaml")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the dashboard in a browser on default launch",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    p_serve = sub.add_parser("serve", help="Start FastAPI dashboard + scheduler loop")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--no-scheduler", action="store_true")
    p_serve.add_argument(
        "--no-browser",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Do not open browser automatically",
    )
    p_serve.add_argument(
        "--keep-awake",
        action="store_true",
        help="Prevent Windows idle sleep while serving overnight queues",
    )

    p_add = sub.add_parser("add", help="Queue a new coding task")
    p_add.add_argument("--title", required=True)
    p_add.add_argument("--prompt", required=True)
    p_add.add_argument("--repo", required=True, help="Target git repo path")
    p_add.add_argument("--base-branch", default="")
    p_add.add_argument("--test-cmd", default="")
    p_add.add_argument(
        "--priority", choices=["high", "normal", "low"], default="normal"
    )
    p_add.add_argument("--run-after", default=None)
    p_add.add_argument("--no-free", action="store_true")
    p_add.add_argument("--auto-merge", action="store_true")
    p_add.add_argument(
        "--idempotency-key",
        default="",
        help="Optional idempotency key to prevent duplicate task creation",
    )

    p_get = sub.add_parser("get", help="Fetch a single task as JSON")
    p_get.add_argument("task_id")

    p_list = sub.add_parser("list", help="List tasks")
    p_list.add_argument("--status", default=None)
    p_list.add_argument("--json", action="store_true")

    sub.add_parser("status", help="Show pipeline counts and active cooldowns")
    sub.add_parser("run-once", help="Run one scheduler dispatch cycle")

    p_watch = sub.add_parser("watch", help="Print live task counts until Ctrl+C")
    p_watch.add_argument("--interval", type=float, default=2.0)

    p_diff = sub.add_parser("diff", help="Show git diff for a task")
    p_diff.add_argument("task_id")

    p_merge = sub.add_parser("merge", help="Merge a REVIEW task branch")
    p_merge.add_argument("task_id")

    p_discard = sub.add_parser("discard", help="Discard a task worktree & branch")
    p_discard.add_argument("task_id")

    p_retry = sub.add_parser("retry", help="Re-queue a task")
    p_retry.add_argument("task_id")

    p_cancel = sub.add_parser("cancel", help="Cancel or fence a task")
    p_cancel.add_argument("task_id")
    p_cancel.add_argument("--instance-id", default="")
    p_cancel.add_argument("--turn-token", default="")

    p_cd = sub.add_parser("cooldowns", help="Show or clear model cooldowns")
    p_cd.add_argument("--clear", action="store_true")

    p_doc = sub.add_parser(
        "doctor", help="Check Python, git, OpenCode, config, and DB health"
    )
    p_doc.add_argument(
        "--check-usage",
        action="store_true",
        help="Also run live `agy usage --json` probe (~15-20s)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)

    if args.command is None:
        host = config.server.host
        port = config.server.port
        url = _dashboard_url(host, port)
        if _is_server_healthy(url):
            print(f"Agent Quota Relay is already running at {url}")
            if not args.no_browser:
                _open_browser(url)
            return 0

        _warn_missing_prerequisites(config)
        db = MeshDB(config.db_path)
        app = create_app(config=config, db=db, start_scheduler=True)
        print(
            f"Starting Agent Quota Relay at {url} "
            "(press Ctrl+C or close window to stop)"
        )
        stop_wait = threading.Event()
        browser_thread: threading.Thread | None = None
        if not args.no_browser:
            browser_thread = threading.Thread(
                target=_wait_and_open_browser,
                args=(url, stop_wait),
                name="slim-mesh-browser-wait",
                daemon=True,
            )
            browser_thread.start()
        try:
            try:
                with keep_awake(bool(config.scheduler.keep_awake)):
                    uvicorn.run(app, host=host, port=port)
            except KeyboardInterrupt:
                pass
        finally:
            stop_wait.set()
            if browser_thread is not None:
                browser_thread.join(timeout=1.0)
        return 0

    if args.command == "doctor":
        checks: dict[str, object] = {}
        checks["python"] = sys.version.split()[0]
        git_exe = shutil.which("git")
        if git_exe:
            gp = subprocess.run(
                [git_exe, "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            checks["git"] = {"ok": gp.returncode == 0, "detail": gp.stdout.strip()}
        else:
            checks["git"] = {"ok": False, "detail": "git not found in PATH"}
        adapter = OpenCodeAdapter(binary=config.opencode.binary)
        oc_ok, oc_detail = adapter.is_available()
        checks["opencode"] = {"ok": oc_ok, "detail": oc_detail}
        ag_adapter = AntigravityAdapter(
            binary=config.antigravity.binary,
            sandbox=config.antigravity.sandbox,
        )
        ag_ok, ag_detail = ag_adapter.is_available()
        ag_report: dict[str, object] = {
            "ok": ag_ok,
            "enabled": config.antigravity.enabled,
            "sandbox": config.antigravity.sandbox,
            "reserve_percent": config.antigravity.reserve_percent,
            "weekly_reserve_percent": config.antigravity.weekly_reserve_percent,
            "detail": ag_detail,
        }
        if args.check_usage and ag_ok and config.antigravity.enabled:
            exe = ag_adapter.resolve_binary()
            if exe:
                ag_report["usage"] = probe_agy_usage(exe).to_dict()
        checks["antigravity"] = ag_report
        copilot_ok, copilot_detail = GitHubCopilotAdapter(
            binary=config.github_copilot.binary
        ).is_available()
        checks["github_copilot"] = {
            "ok": copilot_ok,
            "enabled": config.github_copilot.enabled,
            "detail": copilot_detail,
        }
        codex_ok, codex_detail = CodexAdapter(binary=config.codex.binary).is_available()
        checks["codex"] = {
            "ok": codex_ok,
            "enabled": config.codex.enabled,
            "detail": codex_detail,
        }
        checks["config"] = str(config.source_path or "built-in defaults")
        db_exists, db_ok, db_detail = _check_db_readonly(config.db_path)
        checks["db_ok"] = db_ok
        checks["db_exists"] = db_exists
        checks["db_detail"] = db_detail
        checks["db_path"] = str(config.db_path)
        checks["frozen"] = is_frozen()
        checks["warnings"] = _warn_missing_prerequisites(config)
        checks["models"] = [
            {"worker": w, "id": m_id, "free": is_free}
            for w, m_id, is_free in worker_model_specs(config)
        ]
        _print_json(checks)
        return 0

    if args.command == "serve":
        _warn_missing_prerequisites(config)
        db = MeshDB(config.db_path)
        host = args.host or config.server.host
        port = args.port or config.server.port
        app = create_app(
            config=config,
            db=db,
            start_scheduler=not args.no_scheduler,
        )
        try:
            with keep_awake(bool(args.keep_awake or config.scheduler.keep_awake)):
                uvicorn.run(app, host=host, port=port)
        except KeyboardInterrupt:
            pass
        return 0

    db = MeshDB(config.db_path)

    if args.command == "add":
        try:
            task, reused = db.add_task_with_status(
                title=args.title,
                prompt=args.prompt,
                repo_path=args.repo,
                base_branch=args.base_branch,
                test_cmd=args.test_cmd,
                priority=args.priority,
                allow_free_models=not args.no_free,
                auto_merge=args.auto_merge,
                run_after=args.run_after,
                max_retries=config.scheduler.max_retries,
                idempotency_key=args.idempotency_key,
            )
        except IdempotencyConflictError as exc:
            print(f"Conflict: {exc}", file=sys.stderr)
            return 1
        _print_json({**task, "reused": reused})
        return 0

    if args.command == "get":
        task = db.get_task(args.task_id)
        if task is None:
            print(f"Task not found: {args.task_id}", file=sys.stderr)
            return 1
        _print_json(task)
        return 0

    if args.command == "list":
        tasks = db.list_tasks(status=args.status)
        if args.json:
            _print_json(tasks)
        elif not tasks:
            print("No tasks found.")
        else:
            for t in tasks:
                model = t["assigned_model"] or "-"
                print(
                    f"{t['task_id']}  {t['status']:13s}  {t['priority']:6s}  "
                    f"{model:28s}  {t['title']}"
                )
        return 0

    if args.command == "status":
        _print_json(
            {
                "db_path": str(db.db_path),
                "counts": db.task_counts(),
                "cooldowns": db.list_cooldowns(),
                "models": [
                    {"worker": w, "id": m_id, "free": is_free}
                    for w, m_id, is_free in worker_model_specs(config)
                ],
            }
        )
        return 0

    if args.command == "run-once":
        scheduler = MeshScheduler(db=db, config=config)
        scheduler.start_recovery()
        _print_json(scheduler.run_once())
        return 0

    if args.command == "watch":
        try:
            while True:
                counts = db.task_counts()
                summary = " | ".join(f"{k}={v}" for k, v in counts.items())
                print(f"[{_fmt_ts(time.time())}] {summary}", flush=True)
                time.sleep(max(0.5, args.interval))
        except KeyboardInterrupt:
            return 0

    if args.command == "diff":
        task = db.get_task(args.task_id)
        if task is None:
            print(f"Task not found: {args.task_id}", file=sys.stderr)
            return 1
        print(
            get_task_diff(
                repo_path=task["repo_path"],
                branch_name=str(task.get("branch_name") or ""),
                base_branch=str(task.get("base_branch") or ""),
                worktree_path=task.get("worktree_path") or None,
            )
        )
        return 0

    if args.command == "merge":
        task = db.get_task(args.task_id)
        if task is None:
            print(f"Task not found: {args.task_id}", file=sys.stderr)
            return 1
        result = merge_task_branch(
            repo_path=task["repo_path"],
            branch_name=str(task.get("branch_name") or ""),
            worktree_path=task.get("worktree_path") or None,
            base_branch=str(task.get("base_branch") or ""),
        )
        print(result.message)
        if not result.merged:
            return 1
        db.add_event(args.task_id, "MERGED", result.message)
        db.update_task(args.task_id, status="MERGED", worktree_path="", last_error="")
        return 0

    if args.command == "discard":
        task = db.get_task(args.task_id)
        if task is None:
            print(f"Task not found: {args.task_id}", file=sys.stderr)
            return 1
        discard_task_worktree(
            repo_path=task["repo_path"],
            branch_name=str(task.get("branch_name") or ""),
            worktree_path=task.get("worktree_path") or None,
        )
        db.add_event(args.task_id, "CANCELLED", "Discarded via CLI.", level="warn")
        db.update_task(
            args.task_id,
            status="CANCELLED",
            worktree_path="",
            branch_name="",
            has_changes=False,
        )
        print(f"Discarded {args.task_id}")
        return 0

    if args.command == "retry":
        task = db.get_task(args.task_id)
        if task is None:
            print(f"Task not found: {args.task_id}", file=sys.stderr)
            return 1
        db.add_event(args.task_id, "QUEUED", "Re-queued via CLI.")
        db.update_task(
            args.task_id,
            status="QUEUED",
            retry_count=0,
            next_retry_at=None,
            last_error="",
            finished_at=None,
        )
        print(f"Re-queued {args.task_id}")
        return 0

    if args.command == "cancel":
        res = db.request_cancel(
            args.task_id,
            instance_id=args.instance_id,
            turn_token=args.turn_token,
        )
        if res.get("outcome") == "not_found":
            _print_json({"outcome": "not_found", "task": None})
            return 1
        _print_json(res)
        return 0

    if args.command == "cooldowns":
        if args.clear:
            cleared = db.clear_model_cooldown()
            print(f"Cleared {cleared} cooldown(s).")
            return 0
        _print_json(db.list_cooldowns())
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
