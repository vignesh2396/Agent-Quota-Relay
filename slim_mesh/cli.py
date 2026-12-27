"""Command-line interface for Slim Mesh (`slim-mesh` or `python -m slim_mesh`)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime

import uvicorn

from slim_mesh.awake import keep_awake
from slim_mesh.config import load_config, worker_model_specs
from slim_mesh.db import IdempotencyConflictError, MeshDB
from slim_mesh.scheduler import MeshScheduler
from slim_mesh.server import create_app
from slim_mesh.usage import probe_agy_usage
from slim_mesh.workers import AntigravityAdapter, OpenCodeAdapter
from slim_mesh.worktree import discard_task_worktree, get_task_diff, merge_task_branch


def _fmt_ts(ts: float | None) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slim-mesh",
        description="Quota-aware task queue & OpenCode auto-resume orchestrator.",
    )
    parser.add_argument("--config", default=None, help="Path to slim_mesh.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start FastAPI dashboard + scheduler loop")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--no-scheduler", action="store_true")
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
    db = MeshDB(config.db_path)

    if args.command == "serve":
        host = args.host or config.server.host
        port = args.port or config.server.port
        app = create_app(
            config=config,
            db=db,
            start_scheduler=not args.no_scheduler,
        )
        with keep_awake(bool(args.keep_awake or config.scheduler.keep_awake)):
            uvicorn.run(app, host=host, port=port)
        return 0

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

    if args.command == "doctor":
        checks: dict[str, object] = {}
        checks["python"] = sys.version.split()[0]
        git_exe = shutil.which("git")
        if git_exe:
            gp = subprocess.run(
                [git_exe, "--version"], capture_output=True, text=True, timeout=5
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
        checks["config"] = str(config.source_path or "built-in defaults")
        checks["db_ok"] = db.integrity_check()
        checks["db_path"] = str(db.db_path)
        checks["models"] = [
            {"worker": w, "id": m_id, "free": is_free}
            for w, m_id, is_free in worker_model_specs(config)
        ]
        _print_json(checks)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
