"""Quota-aware scheduler loop with multi-model failover and WAITING_QUOTA auto-resume."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from slim_mesh.config import MeshConfig, ModelSpec
from slim_mesh.db import MeshDB
from slim_mesh.workers import OpenCodeAdapter, WorkerAdapter
from slim_mesh.worktree import (
    commit_worktree_changes,
    create_task_worktree,
    merge_task_branch,
    run_test_gate,
)


def _fmt_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _worker_model_label(worker: str, model_id: str) -> str:
    prefix = f"{worker}/"
    return model_id if model_id.startswith(prefix) else f"{prefix}{model_id}"


class MeshScheduler:
    """Claims queued tasks, runs OpenCode in isolated worktrees, handles cooldowns."""

    def __init__(
        self,
        db: MeshDB,
        config: MeshConfig,
        adapters: list[WorkerAdapter] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.db = db
        self.config = config
        self.adapters: list[WorkerAdapter] = (
            list(adapters)
            if adapters is not None
            else [OpenCodeAdapter(binary=config.opencode.binary)]
        )
        self._clock = clock
        self._wake_event = threading.Event()
        self._cycle_lock = threading.Lock()
        self.active_task_id: str | None = None
        self.last_cycle_at: float | None = None

    def wake(self) -> None:
        """Interrupt scheduler sleep so newly queued tasks or cleared cooldowns run."""
        self._wake_event.set()

    def start_recovery(self) -> list[str]:
        return self.db.recover_orphaned_running_tasks()

    def _candidate_pairs(
        self, allow_free_models: bool
    ) -> list[tuple[WorkerAdapter, ModelSpec]]:
        models = [
            m for m in self.config.opencode.models if allow_free_models or not m.free
        ]
        pairs: list[tuple[WorkerAdapter, ModelSpec]] = []
        for adapter in self.adapters:
            for model in models:
                pairs.append((adapter, model))
        return pairs

    def _park_waiting_quota(
        self,
        task_id: str,
        earliest_until: float,
        reason: str,
    ) -> dict[str, Any]:
        self.db.update_task(
            task_id,
            status="WAITING_QUOTA",
            next_retry_at=earliest_until,
            last_error=reason,
        )
        self.db.add_event(
            task_id,
            "WAITING_QUOTA",
            f"{reason} — auto-resume scheduled at {_fmt_utc(earliest_until)}",
            level="warn",
        )
        return {
            "task_id": task_id,
            "status": "WAITING_QUOTA",
            "next_retry_at": earliest_until,
        }

    def run_once(self) -> dict[str, Any]:
        """Run one deterministic claim -> failover -> test -> commit cycle."""
        if not self._cycle_lock.acquire(blocking=False):
            return {"status": "busy", "active_task_id": self.active_task_id}
        try:
            now = self._clock()
            self.last_cycle_at = now
            task = self.db.claim_next_task(now=now)
            if task is None:
                return {"status": "idle"}

            task_id = str(task["task_id"])
            self.active_task_id = task_id
            try:
                return self._execute_task(task, now)
            finally:
                self.active_task_id = None
        finally:
            self._cycle_lock.release()

    def _execute_task(self, task: dict[str, Any], now: float) -> dict[str, Any]:
        task_id = str(task["task_id"])
        allow_free = bool(task["allow_free_models"])
        all_pairs = self._candidate_pairs(allow_free_models=allow_free)
        if not all_pairs:
            msg = (
                "allow_free_models=False but no paid models are configured "
                "under opencode.models."
            )
            self.db.update_task(
                task_id,
                status="FAILED",
                last_error=msg,
                finished_at=self._clock(),
            )
            self.db.add_event(task_id, "FAILED", msg, level="error")
            return {"task_id": task_id, "status": "FAILED", "error": msg}

        cooldowns = self.db.get_cooldown_map(now=now)
        eligible = [
            (adapter, model)
            for adapter, model in all_pairs
            if (adapter.name, model.id) not in cooldowns
        ]
        if not eligible:
            earliest = min(
                cooldowns[(adapter.name, model.id)] for adapter, model in all_pairs
            )
            return self._park_waiting_quota(
                task_id,
                earliest,
                "All eligible models are currently in quota cooldown",
            )

        try:
            wt_info = create_task_worktree(
                repo_path=task["repo_path"],
                task_id=task_id,
                base_branch=str(task.get("base_branch") or ""),
            )
        except Exception as exc:
            return self._handle_non_quota_error(task, f"Worktree error: {exc}")

        self.db.update_task(
            task_id,
            base_branch=wt_info.base_branch,
            branch_name=wt_info.branch_name,
            worktree_path=str(wt_info.worktree_path),
        )
        self.db.add_event(
            task_id,
            "WORKTREE",
            f"Prepared isolated branch {wt_info.branch_name} at {wt_info.worktree_path}",
        )

        last_quota_err = ""
        for adapter, model in eligible:
            self.db.update_task(
                task_id,
                assigned_worker=adapter.name,
                assigned_model=model.id,
            )
            self.db.add_event(
                task_id,
                "RUNNING",
                f"Dispatching to {_worker_model_label(adapter.name, model.id)}",
            )
            result = adapter.run_task(
                prompt=str(task["prompt"]),
                model=model.id,
                worktree_path=wt_info.worktree_path,
                timeout_seconds=self.config.scheduler.task_timeout_seconds,
                on_log=lambda line: self.db.add_event(task_id, "LOG", line),
            )

            if result.status == "ok":
                self.db.clear_model_cooldown(worker=adapter.name, model=model.id)
                return self._finalize_success(
                    task=task,
                    worker=adapter.name,
                    model_id=model.id,
                    repo_root=wt_info.repo_root,
                    base_branch=wt_info.base_branch,
                    branch_name=wt_info.branch_name,
                    worktree_path=wt_info.worktree_path,
                )

            if result.status == "quota_exceeded":
                last_quota_err = result.error or "Quota exceeded"
                until = self.db.record_model_cooldown(
                    worker=adapter.name,
                    model=model.id,
                    base_seconds=self.config.scheduler.cooldown_base_seconds,
                    max_seconds=self.config.scheduler.cooldown_max_seconds,
                    error=last_quota_err,
                    retry_after_seconds=result.retry_after_seconds,
                )
                self.db.add_event(
                    task_id,
                    "FAILOVER",
                    f"{_worker_model_label(adapter.name, model.id)} hit quota limit; cooling down until "
                    f"{_fmt_utc(until)}. ({last_quota_err})",
                    level="warn",
                )
                continue

            return self._handle_non_quota_error(
                task,
                f"{_worker_model_label(adapter.name, model.id)} failed: {result.error}",
            )

        # Every eligible model in this cycle hit quota_exceeded.
        refreshed = self.db.get_cooldown_map(now=self._clock())
        active_untils = [
            refreshed[(adapter.name, model.id)]
            for adapter, model in all_pairs
            if (adapter.name, model.id) in refreshed
        ]
        earliest = (
            min(active_untils)
            if active_untils
            else self._clock() + self.config.scheduler.cooldown_base_seconds
        )
        return self._park_waiting_quota(
            task_id,
            earliest,
            f"All eligible models hit quota limits ({last_quota_err or '429'})",
        )

    def _finalize_success(
        self,
        *,
        task: dict[str, Any],
        worker: str,
        model_id: str,
        repo_root: Path,
        base_branch: str,
        branch_name: str,
        worktree_path: Path,
    ) -> dict[str, Any]:
        task_id = str(task["task_id"])
        test_cmd = str(task.get("test_cmd") or "").strip()
        test_passed: bool | None = None
        test_output = ""
        if test_cmd:
            self.db.add_event(task_id, "TEST", f"Running test gate: {test_cmd}")
            gate = run_test_gate(
                worktree_path,
                test_cmd,
                timeout_seconds=self.config.scheduler.test_timeout_seconds,
            )
            test_passed = gate.passed
            test_output = gate.output
            self.db.add_event(
                task_id,
                "TEST",
                "Test gate passed"
                if gate.passed
                else f"Test gate failed (rc={gate.returncode})",
                level="info" if gate.passed else "warn",
            )

        try:
            commit_res = commit_worktree_changes(
                worktree_path,
                task_id=task_id,
                title=str(task["title"]),
                base_branch=base_branch,
            )
        except Exception as exc:
            return self._handle_non_quota_error(task, f"Commit error: {exc}")

        if not commit_res.has_changes:
            self.db.add_event(
                task_id,
                "REVIEW",
                "Worker succeeded but produced no file changes.",
                level="warn",
            )
        else:
            self.db.add_event(
                task_id,
                "COMMIT",
                f"Committed changes on {branch_name} ({commit_res.commit_sha})",
            )

        final_status = "REVIEW"
        last_error = ""
        if (
            bool(task.get("auto_merge"))
            and commit_res.has_changes
            and (test_passed is not False)
        ):
            merge_res = merge_task_branch(
                repo_path=repo_root,
                branch_name=branch_name,
                worktree_path=worktree_path,
                base_branch=base_branch,
            )
            if merge_res.merged:
                final_status = "MERGED"
                self.db.add_event(task_id, "MERGED", merge_res.message)
            else:
                last_error = merge_res.message
                self.db.add_event(
                    task_id,
                    "REVIEW",
                    f"Auto-merge held for manual review: {merge_res.message}",
                    level="warn",
                )
        else:
            self.db.add_event(
                task_id,
                "REVIEW",
                f"Ready for diff review & merge on branch {branch_name}.",
            )

        self.db.update_task(
            task_id,
            status=final_status,
            diff_stat=commit_res.diff_stat,
            has_changes=commit_res.has_changes,
            test_passed=test_passed,
            test_output=test_output,
            last_error=last_error,
            finished_at=self._clock(),
            worktree_path="" if final_status == "MERGED" else str(worktree_path),
        )
        summary = (
            f"Completed via {_worker_model_label(worker, model_id)}. "
            f"changes={commit_res.has_changes} test_passed={test_passed}. "
            f"{commit_res.diff_stat}"
        ).strip()
        self.db.save_lesson(
            task_id=task_id,
            title=str(task["title"]),
            summary=summary,
            tags=f"{worker} {model_id} {final_status}",
        )
        return {
            "task_id": task_id,
            "status": final_status,
            "worker": worker,
            "model": model_id,
            "has_changes": commit_res.has_changes,
            "test_passed": test_passed,
        }

    def _handle_non_quota_error(
        self, task: dict[str, Any], error_message: str
    ) -> dict[str, Any]:
        task_id = str(task["task_id"])
        retries = int(task["retry_count"]) + 1
        max_retries = int(task["max_retries"])
        if retries <= max_retries:
            self.db.update_task(
                task_id,
                status="QUEUED",
                retry_count=retries,
                last_error=error_message,
            )
            self.db.add_event(
                task_id,
                "RETRY",
                f"Attempt {retries}/{max_retries + 1} failed; re-queued. {error_message}",
                level="warn",
            )
            return {"task_id": task_id, "status": "QUEUED", "retry_count": retries}

        self.db.update_task(
            task_id,
            status="FAILED",
            retry_count=retries,
            last_error=error_message,
            finished_at=self._clock(),
        )
        self.db.add_event(task_id, "FAILED", error_message, level="error")
        return {"task_id": task_id, "status": "FAILED", "error": error_message}

    def run_forever(self, stop_event: threading.Event) -> None:
        """Continuously drain eligible tasks and sleep until woken or poll interval."""
        self.start_recovery()
        while not stop_event.is_set():
            self._wake_event.clear()
            result = self.run_once()
            if result.get("status") not in ("idle", "busy"):
                # Immediately check for another eligible task when work succeeded/parked.
                continue
            self._wake_event.wait(timeout=self.config.scheduler.poll_seconds)
