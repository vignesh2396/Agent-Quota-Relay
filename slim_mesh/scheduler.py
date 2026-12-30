"""Quota-aware parallel scheduler with persistent rotation, failover, and DAG combine."""

from __future__ import annotations

import inspect
import json
import re
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from slim_mesh.config import MeshConfig, ModelSpec, worker_model_specs
from slim_mesh.db import MeshDB
from slim_mesh.safety import RotatingRedactedLogger
from slim_mesh.usage import QuotaCache, probe_agy_usage, run_stop_hook
from slim_mesh.workers import (
    AntigravityAdapter,
    CodexAdapter,
    GitHubCopilotAdapter,
    OpenCodeAdapter,
    WorkerAdapter,
    discover_antigravity_binary,
    summarize_opencode_line,
)
from slim_mesh.worktree import (
    WorktreeInfo,
    checkpoint_worktree_changes,
    commit_worktree_changes,
    create_task_worktree,
    get_repo_snapshot,
    get_worktree_progress,
    merge_branches_into_worktree,
    merge_task_branch,
    read_worktree_notes,
    resolve_repo_root,
    run_test_gate,
    write_worktree_notes,
)


def _fmt_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _worker_model_label(worker: str, model_id: str) -> str:
    prefix = f"{worker}/"
    return model_id if model_id.startswith(prefix) else f"{prefix}{model_id}"


def _adapter_accepts_cancel_event(adapter: WorkerAdapter) -> bool:
    try:
        sig = inspect.signature(adapter.run_task)
    except (TypeError, ValueError):
        return False
    if "cancel_event" in sig.parameters:
        return True
    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def _build_worker_prompt(
    task: dict[str, Any],
    wt_info: WorktreeInfo,
    handoff_context: str = "",
    prompt_override: str | None = None,
) -> str:
    isolation = (
        "[Workspace Isolation - Strict]\n"
        f"Work, edit files, and run tests ONLY inside: {wt_info.worktree_path}\n"
        f"Branch: {wt_info.branch_name}\n"
        f"Do NOT edit, run tests in, or commit to the parent repo ({wt_info.repo_root}).\n"
        "Do NOT run `git commit` yourself - Agent Quota Relay commits your edits automatically.\n"
        "Keep execution direct and concise; skip unnecessary multi-agent review workflows.\n"
    )
    body = (
        prompt_override.strip()
        if prompt_override is not None
        else str(task["prompt"]).strip()
    )
    parts = [isolation, "[Task]\n" + body]
    if handoff_context.strip():
        parts.append(
            "[Continuation Handoff - Resume From Partial Work]\n"
            "A previous model stopped mid-task inside this same worktree. "
            "Inspect `git status` and `git diff` first, keep valid partial edits, "
            "finish only the remaining work, and do NOT repeat completed steps.\n"
            f"{handoff_context.strip()}"
        )
    return "\n\n".join(parts)


def _extract_assistant_text(raw_output: str) -> str:
    """Extract concatenated text blocks from OpenCode JSONL, or return raw text."""
    chunks: list[str] = []
    saw_event = False
    for line in (raw_output or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "type" in payload:
            saw_event = True
            if str(payload.get("type") or "").lower() == "text":
                txt, _is_err = summarize_opencode_line(stripped)
                if txt:
                    chunks.append(txt)
    if saw_event and chunks:
        return "\n".join(chunks)
    return raw_output or ""


def _parse_subtask_plan(raw_output: str) -> list[dict[str, str]]:
    """Parse 2-8 `{title, prompt}` subtask objects from model output."""
    text = _extract_assistant_text(raw_output).strip()
    if not text:
        raise ValueError("Planner returned empty output.")

    candidates: list[str] = [text]
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL):
        candidates.append(match.group(1).strip())
    arr_start = text.find("[")
    arr_end = text.rfind("]")
    if arr_start != -1 and arr_end > arr_start:
        candidates.append(text[arr_start : arr_end + 1])

    parsed: Any = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("subtasks"), list):
            parsed = obj["subtasks"]
            break
        if isinstance(obj, list):
            parsed = obj
            break

    if parsed is None:
        raise ValueError("Planner output did not contain a valid JSON subtask array.")

    subtasks: list[dict[str, str]] = []
    for item in parsed[:8]:
        if not isinstance(item, dict):
            continue
        st_title = str(item.get("title") or "").strip()
        st_prompt = str(item.get("prompt") or "").strip()
        if st_title and st_prompt:
            subtasks.append({"title": st_title[:200], "prompt": st_prompt[:10000]})
    if len(subtasks) < 2:
        raise ValueError("Planner must propose at least 2 valid subtasks.")
    return subtasks


class MeshScheduler:
    """Claims ready tasks, rotates models, runs parallel DAGs, and handles cooldowns."""

    def __init__(
        self,
        db: MeshDB,
        config: MeshConfig,
        adapters: list[WorkerAdapter] | None = None,
        clock: Callable[[], float] = time.time,
        logger: RotatingRedactedLogger | None = None,
        quota_cache: QuotaCache | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self._clock = clock
        self._quota_cache = (
            quota_cache if quota_cache is not None else QuotaCache(clock=clock)
        )
        if adapters is not None:
            self.adapters: list[WorkerAdapter] = list(adapters)
        else:
            default_adapters: list[WorkerAdapter] = [
                OpenCodeAdapter(
                    binary=config.opencode.binary,
                    idle_timeout_seconds=config.scheduler.idle_timeout_seconds,
                )
            ]
            ag_exe = (
                discover_antigravity_binary(config.antigravity.binary)
                if config.antigravity.enabled
                else None
            )
            if ag_exe:
                default_adapters.append(
                    AntigravityAdapter(
                        binary=config.antigravity.binary,
                        idle_timeout_seconds=config.scheduler.idle_timeout_seconds,
                        sandbox=config.antigravity.sandbox,
                    )
                )
                if quota_cache is None and not config.antigravity.stop_command:
                    self._quota_cache.register(
                        "antigravity",
                        lambda exe=ag_exe: probe_agy_usage(exe, now=self._clock()),
                        ttl_seconds=float(config.antigravity.usage_poll_seconds),
                    )
            if (
                config.github_copilot.enabled
                and GitHubCopilotAdapter(
                    binary=config.github_copilot.binary
                ).resolve_binary()
            ):
                default_adapters.append(
                    GitHubCopilotAdapter(
                        binary=config.github_copilot.binary,
                        idle_timeout_seconds=config.scheduler.idle_timeout_seconds,
                    )
                )
            if (
                config.codex.enabled
                and CodexAdapter(binary=config.codex.binary).resolve_binary()
            ):
                default_adapters.append(
                    CodexAdapter(
                        binary=config.codex.binary,
                        idle_timeout_seconds=config.scheduler.idle_timeout_seconds,
                    )
                )
            if quota_cache is None:
                if config.antigravity.stop_command and config.antigravity.enabled:
                    cmd = config.antigravity.stop_command
                    self._quota_cache.register(
                        "antigravity",
                        lambda c=cmd: run_stop_hook(
                            "antigravity", c, now=self._clock()
                        ),
                        ttl_seconds=60.0,
                    )
                if config.opencode.stop_command:
                    cmd = config.opencode.stop_command
                    self._quota_cache.register(
                        "opencode",
                        lambda c=cmd: run_stop_hook("opencode", c, now=self._clock()),
                        ttl_seconds=60.0,
                    )
            self.adapters = default_adapters
        self._wake_event = threading.Event()
        self._state_lock = threading.Lock()
        self._active_tasks: dict[str, str] = {}
        self._reserved_models: dict[str, tuple[str, str]] = {}
        self._active_cancels: dict[str, threading.Event] = {}
        self._active_identities: dict[str, tuple[str, str]] = {}
        self._logger: RotatingRedactedLogger | None = logger
        if self._logger is None and str(db.db_path) != ":memory:":
            self._logger = RotatingRedactedLogger(
                Path(db.db_path).resolve().parent / "logs" / "slim_mesh.log",
                clock=clock,
            )
        self.last_cycle_at: float | None = None

    def _log_diag(
        self, event: str, message: str = "", *, level: str = "info", **fields: Any
    ) -> None:
        if self._logger is not None:
            self._logger.log(event, message, level=level, **fields)

    def _is_cancel_fenced(self, task_id: str) -> bool:
        row = self.db.get_task(task_id)
        return bool(row and str(row.get("cancel_fence_state") or "") == "fenced")

    def _finalize_cancelled(
        self, task_id: str, reason: str = "Cancelled by request."
    ) -> dict[str, Any]:
        self.db.resolve_cancel_fence(task_id, "confirmed")
        self.db.update_task(
            task_id,
            status="CANCELLED",
            next_retry_at=None,
            finished_at=self._clock(),
        )
        self.db.add_event(task_id, "CANCELLED", reason, level="warn")
        self._log_diag("task.cancelled", reason, level="warn", task_id=task_id)
        return {"task_id": task_id, "status": "CANCELLED"}

    def cancel_active_task(
        self,
        task_id: str,
        instance_id: str = "",
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Cancel a queued/waiting/review task or fence and signal a live worker."""
        want_inst = (instance_id or "").strip()
        want_turn = (turn_token or "").strip()
        if want_inst or want_turn:
            with self._state_lock:
                live = self._active_identities.get(task_id)
            if live is not None:
                live_inst, live_turn = live
                if (want_inst and want_inst != live_inst) or (
                    want_turn and want_turn != live_turn
                ):
                    self._log_diag(
                        "task.cancel_skipped",
                        "stale_target",
                        level="warn",
                        task_id=task_id,
                    )
                    return {
                        "outcome": "skipped",
                        "reason": "stale_target",
                        "task": self.db.get_task(task_id),
                    }
        res = self.db.request_cancel(
            task_id, instance_id=want_inst, turn_token=want_turn
        )
        outcome = str(res.get("outcome") or "")
        if outcome == "fenced":
            with self._state_lock:
                cancel_event = self._active_cancels.get(task_id)
            if cancel_event is not None:
                cancel_event.set()
        if outcome != "not_found":
            self._log_diag(
                "task.cancel_requested",
                "",
                level="warn" if outcome in ("cancelled", "fenced") else "info",
                task_id=task_id,
                outcome=outcome,
                reason=str(res.get("reason") or ""),
            )
        return res

    @property
    def active_task_id(self) -> str | None:
        with self._state_lock:
            return next(iter(self._active_tasks), None)

    @property
    def active_task_ids(self) -> list[str]:
        with self._state_lock:
            return list(self._active_tasks)

    @property
    def reserved_models(self) -> dict[str, tuple[str, str]]:
        with self._state_lock:
            return dict(self._reserved_models)

    def wake(self) -> None:
        """Interrupt scheduler sleep so newly queued tasks or cleared cooldowns run."""
        self._wake_event.set()

    def start_recovery(self) -> list[str]:
        return self.db.recover_orphaned_running_tasks()

    def _worker_model_specs(self) -> list[tuple[str, str, bool]]:
        return worker_model_specs(
            self.config, [adapter.name for adapter in self.adapters]
        )

    def _candidate_pairs(
        self,
        allow_free_models: bool,
        now: float | None = None,
    ) -> list[tuple[WorkerAdapter, ModelSpec]]:
        adapter_map = {adapter.name: adapter for adapter in self.adapters}
        rows = self.db.list_models_with_stats(self._worker_model_specs(), now=now)
        pairs: list[tuple[WorkerAdapter, ModelSpec]] = []
        for row in rows:
            if row["disabled"]:
                continue
            if row["free"] and not allow_free_models:
                continue
            adapter = adapter_map.get(str(row["worker"]))
            if adapter is None:
                continue
            pairs.append((adapter, ModelSpec(id=str(row["model"]), free=row["free"])))
        return pairs

    def _worker_reserve_thresholds(self, worker: str) -> tuple[float, float]:
        if worker == "antigravity":
            return (
                self.config.antigravity.reserve_percent,
                self.config.antigravity.weekly_reserve_percent,
            )
        return 0.0, 0.0

    def _worker_reserves(self, now: float) -> dict[str, tuple[float, str]]:
        """Return `{worker: (until_ts, reason)}` from cached quota/stop probes."""
        reserves: dict[str, tuple[float, str]] = {}
        for adapter in self.adapters:
            snap = self._quota_cache.get(adapter.name, refresh_if_stale=True)
            if snap is None:
                continue
            r5, rw = self._worker_reserve_thresholds(adapter.name)
            is_reserved, until_ts, reason = snap.evaluate_reserve(
                reserve_percent=r5,
                weekly_reserve_percent=rw,
                now=now,
            )
            if is_reserved and until_ts is not None:
                reserves[adapter.name] = (until_ts, reason)
        return reserves

    def quota_snapshot(self) -> dict[str, dict[str, Any]]:
        """Non-blocking snapshot of cached worker quota and reserve flags."""
        now = self._clock()
        out = self._quota_cache.snapshot_all(refresh_if_stale=True)
        for worker, entry in out.items():
            snap = self._quota_cache.get(worker, refresh_if_stale=False)
            if snap is None:
                continue
            r5, rw = self._worker_reserve_thresholds(worker)
            is_reserved, until_ts, reason = snap.evaluate_reserve(
                reserve_percent=r5,
                weekly_reserve_percent=rw,
                now=now,
            )
            entry["reserved"] = is_reserved
            entry["reserved_until"] = until_ts
            entry["reserve_reason"] = reason
            entry["reserve_percent"] = r5
            entry["weekly_reserve_percent"] = rw
        return out

    def _reserve_next_model(
        self,
        task_id: str,
        ordered: list[tuple[WorkerAdapter, ModelSpec]],
        cooldowns: dict[tuple[str, str], float],
        tried: set[tuple[str, str]],
        reserved_workers: dict[str, tuple[float, str]] | None = None,
    ) -> tuple[WorkerAdapter, ModelSpec] | None:
        blocked = reserved_workers or {}
        with self._state_lock:
            busy = {key for tid, key in self._reserved_models.items() if tid != task_id}
            for adapter, model in ordered:
                key = (adapter.name, model.id)
                if (
                    key in tried
                    or key in cooldowns
                    or key in busy
                    or adapter.name in blocked
                ):
                    continue
                self._reserved_models[task_id] = key
                self._active_tasks[task_id] = _worker_model_label(
                    adapter.name, model.id
                )
                return adapter, model
        return None

    def _release_model(self, task_id: str) -> None:
        with self._state_lock:
            self._reserved_models.pop(task_id, None)

    def _capture_handoff(
        self, task_id: str, wt_info: WorktreeInfo, reason: str, prev_model: str
    ) -> str:
        wt_status, wt_diff_stat = get_worktree_progress(wt_info.worktree_path)
        recent_logs = [
            str(ev["message"]).strip()
            for ev in self.db.list_events(task_id, limit=200)
            if str(ev.get("stage", "")).upper() == "LOG"
            and str(ev.get("message", "")).strip()
        ][-12:]
        lines = [
            f"Previous model: {prev_model}",
            f"Stop reason: {reason}",
            f"Worktree status:\n{wt_status or '(clean)'}",
        ]
        if wt_diff_stat:
            lines.append(f"Diff stat:\n{wt_diff_stat}")
        if recent_logs:
            lines.append(
                "Recent log lines:\n" + "\n".join(f"- {ln[:220]}" for ln in recent_logs)
            )
        handoff = "\n\n".join(lines)
        self.db.update_task(task_id, handoff_context=handoff)
        try:
            write_worktree_notes(wt_info.worktree_path, handoff)
        except Exception as exc:
            self._log_diag(
                "task.notes_write_failed",
                str(exc),
                level="warn",
                task_id=task_id,
            )
        return handoff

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
        """Run one deterministic claim -> execute -> test -> commit cycle."""
        now = self._clock()
        self.last_cycle_at = now
        with self._state_lock:
            active_ids = set(self._active_tasks)
        task = self.db.claim_next_task(now=now, exclude_task_ids=active_ids)
        if task is None:
            return {"status": "idle"}

        task_id = str(task["task_id"])
        with self._state_lock:
            self._active_tasks[task_id] = "starting"
        try:
            return self._execute_task(task, now)
        finally:
            with self._state_lock:
                self._reserved_models.pop(task_id, None)
                self._active_tasks.pop(task_id, None)

    def _execute_task(self, task: dict[str, Any], now: float) -> dict[str, Any]:
        if str(task.get("task_kind") or "single") == "combine":
            return self._execute_combine_task(task, now)
        return self._execute_worker_task(task, now)

    def _execute_combine_task(self, task: dict[str, Any], now: float) -> dict[str, Any]:
        task_id = str(task["task_id"])
        try:
            wt_info = create_task_worktree(
                repo_path=task["repo_path"],
                task_id=task_id,
                base_branch=str(task.get("base_branch") or ""),
            )
        except Exception as exc:
            return self._handle_non_quota_error(task, f"Combine worktree error: {exc}")

        self.db.update_task(
            task_id,
            base_branch=wt_info.base_branch,
            branch_name=wt_info.branch_name,
            worktree_path=str(wt_info.worktree_path),
        )
        deps = self.db.get_tasks_by_ids(list(task.get("depends_on") or []))
        branches = [
            str(d["branch_name"])
            for d in deps
            if d.get("branch_name") and d.get("has_changes")
        ]
        all_clean, conflicts, merge_msg = merge_branches_into_worktree(
            wt_info.worktree_path, branches
        )
        if all_clean:
            self.db.add_event(task_id, "COMBINE", merge_msg)
            return self._finalize_success(
                task=task,
                worker="combine",
                model_id="git-merge",
                repo_root=wt_info.repo_root,
                base_branch=wt_info.base_branch,
                branch_name=wt_info.branch_name,
                worktree_path=wt_info.worktree_path,
                record_model_completion=False,
            )

        self.db.add_event(
            task_id,
            "COMBINE",
            f"Auto-merge conflict detected; invoking model to integrate: {merge_msg}",
            level="warn",
        )
        dep_summary = "\n".join(
            f"- {d['task_id']} ({d['title']}): branch={d.get('branch_name') or '-'} "
            f"diff_stat={d.get('diff_stat') or '(none)'}"
            for d in deps
        )
        conflict_prompt = (
            f"Combine subtask outputs for: {task['title']}\n\n"
            f"Overall goal:\n{task['prompt']}\n\n"
            f"Subtasks:\n{dep_summary}\n\n"
            f"Clean merges already applied where possible. Remaining conflict details:\n{merge_msg}\n"
            f"Inspect each conflicting branch ({', '.join(conflicts)}) with "
            f"`git diff {wt_info.base_branch}...<branch>` and apply the combined changes cleanly "
            f"inside this worktree."
        )
        return self._run_with_failover(
            task=task,
            wt_info=wt_info,
            now=now,
            prompt_override=conflict_prompt,
        )

    def _execute_worker_task(self, task: dict[str, Any], now: float) -> dict[str, Any]:
        task_id = str(task["task_id"])
        allow_free = bool(task["allow_free_models"])
        ordered = self._candidate_pairs(allow_free_models=allow_free, now=now)
        if not ordered:
            msg = (
                "allow_free_models=False but no paid models are configured "
                "in slim_mesh.yaml (provider models lists)."
                if not allow_free
                else "No enabled models available (all models are disabled)."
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
        reserves = self._worker_reserves(now)
        ready = [
            (adapter, model)
            for adapter, model in ordered
            if (adapter.name, model.id) not in cooldowns
            and adapter.name not in reserves
        ]
        if not ready:
            untils = [
                cooldowns[(adapter.name, model.id)]
                for adapter, model in ordered
                if (adapter.name, model.id) in cooldowns
            ] + [
                reserves[adapter.name][0]
                for adapter, model in ordered
                if adapter.name in reserves
            ]
            earliest = (
                min(untils)
                if untils
                else now + self.config.scheduler.cooldown_base_seconds
            )
            reason = (
                "; ".join(sorted({r[1] for r in reserves.values() if r[1]}))
                if reserves
                else "All eligible models are currently in quota cooldown"
            )
            return self._park_waiting_quota(
                task_id,
                earliest,
                reason,
            )

        with self._state_lock:
            busy = {key for tid, key in self._reserved_models.items() if tid != task_id}
            has_free_slot = any(
                (adapter.name, model.id) not in busy for adapter, model in ready
            )
        if not has_free_slot:
            self.db.update_task(task_id, status="QUEUED")
            return {
                "task_id": task_id,
                "status": "QUEUED",
                "reason": "all_models_busy",
            }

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
        return self._run_with_failover(task=task, wt_info=wt_info, now=now)

    def _run_with_failover(
        self,
        *,
        task: dict[str, Any],
        wt_info: WorktreeInfo,
        now: float,
        prompt_override: str | None = None,
    ) -> dict[str, Any]:
        task_id = str(task["task_id"])
        allow_free = bool(task["allow_free_models"])
        handoff_context = str(task.get("handoff_context") or "")
        if not handoff_context.strip():
            handoff_context = read_worktree_notes(wt_info.worktree_path)
        last_quota_err = ""
        last_timeout_err = ""
        saw_quota = False
        saw_timeout = False
        tried: set[tuple[str, str]] = set()

        while True:
            cur_now = self._clock()
            ordered = self._candidate_pairs(allow_free_models=allow_free, now=cur_now)
            if not ordered:
                msg = (
                    "allow_free_models=False but no paid models are configured "
                    "under opencode.models."
                    if not allow_free
                    else "No enabled models available (all models are disabled)."
                )
                self.db.update_task(
                    task_id,
                    status="FAILED",
                    last_error=msg,
                    finished_at=cur_now,
                )
                self.db.add_event(task_id, "FAILED", msg, level="error")
                return {"task_id": task_id, "status": "FAILED", "error": msg}

            cooldowns = self.db.get_cooldown_map(now=cur_now)
            reserves = self._worker_reserves(cur_now)
            picked = self._reserve_next_model(
                task_id, ordered, cooldowns, tried, reserved_workers=reserves
            )
            if picked is None:
                untried_ready = [
                    (a, m)
                    for a, m in ordered
                    if (a.name, m.id) not in tried
                    and (a.name, m.id) not in cooldowns
                    and a.name not in reserves
                ]
                if untried_ready and not tried:
                    self.db.update_task(task_id, status="QUEUED")
                    return {
                        "task_id": task_id,
                        "status": "QUEUED",
                        "reason": "all_models_busy",
                    }
                break

            adapter, model = picked
            key = (adapter.name, model.id)
            tried.add(key)
            label = _worker_model_label(adapter.name, model.id)
            instance_id = f"inst_{uuid.uuid4().hex[:8]}"
            turn_token = f"turn_{uuid.uuid4().hex[:8]}"
            cancel_event = threading.Event()
            updated_row = self.db.set_attempt_identity(task_id, instance_id, turn_token)
            with self._state_lock:
                self._active_cancels[task_id] = cancel_event
                self._active_identities[task_id] = (instance_id, turn_token)
            if (
                updated_row
                and str(updated_row.get("cancel_fence_state") or "") == "fenced"
            ) or cancel_event.is_set():
                with self._state_lock:
                    self._active_cancels.pop(task_id, None)
                    self._active_identities.pop(task_id, None)
                self._release_model(task_id)
                return self._finalize_cancelled(
                    task_id, "Cancelled before worker dispatch."
                )

            self.db.update_task(
                task_id,
                assigned_worker=adapter.name,
                assigned_model=model.id,
            )
            self.db.add_event(
                task_id,
                "RUNNING",
                f"Dispatching to {label}"
                + (" (with handoff)" if handoff_context.strip() else ""),
            )
            self._log_diag(
                "task.dispatch",
                "",
                task_id=task_id,
                worker=adapter.name,
                model=model.id,
                instance_id=instance_id,
                turn_token=turn_token,
            )
            pre_head, pre_status = get_repo_snapshot(wt_info.repo_root)
            prompt_text = _build_worker_prompt(
                task, wt_info, handoff_context, prompt_override=prompt_override
            )
            t0 = time.monotonic()
            ckpt_stop = threading.Event()
            ckpt_thread: threading.Thread | None = None
            interval = int(self.config.scheduler.checkpoint_interval_seconds)
            save_pct = (
                float(self.config.antigravity.save_at_percent)
                if adapter.name == "antigravity"
                else 0.0
            )
            if interval > 0 or save_pct > 0:

                def _checkpoint_loop(
                    _stop: threading.Event = ckpt_stop,
                    _wt: Path = wt_info.worktree_path,
                    _worker: str = adapter.name,
                    _interval: int = interval,
                    _save_pct: float = save_pct,
                ) -> None:
                    last_ckpt = time.monotonic()
                    near_saved = False
                    while not _stop.wait(timeout=min(float(_interval or 60), 30.0)):
                        now_m = time.monotonic()
                        if _interval > 0 and (now_m - last_ckpt) >= _interval:
                            last_ckpt = now_m
                            try:
                                res = checkpoint_worktree_changes(
                                    _wt, task_id, "periodic checkpoint"
                                )
                                if res.has_changes:
                                    self.db.add_event(
                                        task_id,
                                        "CHECKPOINT",
                                        f"Saved WIP checkpoint {res.commit_sha}",
                                    )
                            except Exception as exc:
                                self._log_diag(
                                    "task.checkpoint_failed",
                                    str(exc),
                                    level="warn",
                                    task_id=task_id,
                                )
                        if _save_pct > 0 and not near_saved:
                            snap = self._quota_cache.get(_worker, refresh_if_stale=True)
                            if snap is not None and snap.is_near_limit(
                                _save_pct, now=self._clock()
                            ):
                                near_saved = True
                                try:
                                    checkpoint_worktree_changes(
                                        _wt, task_id, f"low quota <= {_save_pct:.1f}%"
                                    )
                                    self.db.add_event(
                                        task_id,
                                        "CHECKPOINT",
                                        f"Saved WIP checkpoint (quota <= {_save_pct:.1f}%)",
                                        level="warn",
                                    )
                                except Exception as exc:
                                    self._log_diag(
                                        "task.checkpoint_failed",
                                        str(exc),
                                        level="warn",
                                        task_id=task_id,
                                    )

                ckpt_thread = threading.Thread(
                    target=_checkpoint_loop,
                    name=f"slim-mesh-ckpt-{task_id}",
                    daemon=True,
                )
                ckpt_thread.start()
            try:
                run_kwargs: dict[str, Any] = {
                    "prompt": prompt_text,
                    "model": model.id,
                    "worktree_path": wt_info.worktree_path,
                    "timeout_seconds": self.config.scheduler.task_timeout_seconds,
                    "on_log": lambda line: self.db.add_event(task_id, "LOG", line),
                }
                if _adapter_accepts_cancel_event(adapter):
                    run_kwargs["cancel_event"] = cancel_event
                result = adapter.run_task(**run_kwargs)
            finally:
                ckpt_stop.set()
                if ckpt_thread is not None:
                    ckpt_thread.join(timeout=2.0)
                duration = max(0.0, time.monotonic() - t0)
                with self._state_lock:
                    self._active_cancels.pop(task_id, None)
                    self._active_identities.pop(task_id, None)
                self._release_model(task_id)

            if (
                result.cancelled
                or cancel_event.is_set()
                or self._is_cancel_fenced(task_id)
            ):
                return self._finalize_cancelled(
                    task_id, result.error or "Cancelled by request."
                )

            post_head, post_status = get_repo_snapshot(wt_info.repo_root)
            if pre_head and (post_head != pre_head or post_status != pre_status):
                changes: list[str] = []
                if post_head != pre_head:
                    changes.append(f"HEAD moved {pre_head[:7]} -> {post_head[:7]}")
                if post_status != pre_status:
                    changes.append("tracked files changed in main repo")
                msg = (
                    f"Containment violation by {label}: "
                    f"{'; '.join(changes)} "
                    f"(expected edits only inside {wt_info.worktree_path})."
                )
                self.db.record_model_attempt(
                    worker=adapter.name,
                    model=model.id,
                    outcome="error",
                    duration_seconds=duration,
                    error=msg,
                    demote=True,
                )
                self.db.update_task(
                    task_id,
                    status="FAILED",
                    last_error=msg,
                    finished_at=self._clock(),
                )
                self.db.add_event(task_id, "CONTAINMENT_VIOLATION", msg, level="error")
                return {"task_id": task_id, "status": "FAILED", "error": msg}

            if result.status == "ok":
                self.db.record_model_attempt(
                    worker=adapter.name,
                    model=model.id,
                    outcome="ok",
                    duration_seconds=duration,
                    demote=False,
                )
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
                saw_quota = True
                last_quota_err = result.error or "Quota exceeded"
                self.db.record_model_attempt(
                    worker=adapter.name,
                    model=model.id,
                    outcome="quota_exceeded",
                    duration_seconds=duration,
                    error=last_quota_err,
                    demote=True,
                )
                until = self.db.record_model_cooldown(
                    worker=adapter.name,
                    model=model.id,
                    base_seconds=self.config.scheduler.cooldown_base_seconds,
                    max_seconds=self.config.scheduler.cooldown_max_seconds,
                    error=last_quota_err,
                    retry_after_seconds=result.retry_after_seconds,
                )
                pre_first_byte = (
                    not result.first_byte_seen
                    and adapter.capabilities.supports_pre_first_byte_failover
                )
                if pre_first_byte:
                    event_msg = (
                        f"Pre-first-byte failover: {label} hit quota limit before "
                        f"producing output; cooling down until {_fmt_utc(until)}. "
                        f"({last_quota_err})"
                    )
                else:
                    handoff_context = self._capture_handoff(
                        task_id, wt_info, last_quota_err, label
                    )
                    event_msg = (
                        f"{label} hit quota limit; moved to queue back and cooling "
                        f"down until {_fmt_utc(until)}. ({last_quota_err})"
                    )
                self.db.add_event(task_id, "FAILOVER", event_msg, level="warn")
                self._log_diag(
                    "task.failover",
                    last_quota_err,
                    level="warn",
                    task_id=task_id,
                    worker=adapter.name,
                    model=model.id,
                    pre_first_byte=pre_first_byte,
                )
                continue

            if result.status == "error" and result.timed_out:
                saw_timeout = True
                last_timeout_err = result.error or "Timed out"
                self.db.record_model_attempt(
                    worker=adapter.name,
                    model=model.id,
                    outcome="timeout",
                    duration_seconds=duration,
                    error=last_timeout_err,
                    demote=True,
                )
                until = self.db.record_model_cooldown(
                    worker=adapter.name,
                    model=model.id,
                    base_seconds=self.config.scheduler.timeout_cooldown_seconds,
                    max_seconds=self.config.scheduler.cooldown_max_seconds,
                    error=last_timeout_err,
                    retry_after_seconds=self.config.scheduler.timeout_cooldown_seconds,
                )
                handoff_context = self._capture_handoff(
                    task_id, wt_info, last_timeout_err, label
                )
                self.db.add_event(
                    task_id,
                    "FAILOVER",
                    f"{label} timed out/stalled; moved to queue back and rotating "
                    f"(short cooldown until {_fmt_utc(until)}). ({last_timeout_err})",
                    level="warn",
                )
                continue

            self.db.record_model_attempt(
                worker=adapter.name,
                model=model.id,
                outcome="error",
                duration_seconds=duration,
                error=result.error or "Worker failed",
                demote=True,
            )
            return self._handle_non_quota_error(
                task,
                f"{label} failed: {result.error}",
            )

        if saw_timeout and not saw_quota:
            return self._handle_non_quota_error(
                task,
                f"All eligible models timed out or stalled ({last_timeout_err})",
            )

        final_now = self._clock()
        all_enabled = self._candidate_pairs(allow_free_models=allow_free, now=final_now)
        refreshed = self.db.get_cooldown_map(now=final_now)
        final_reserves = self._worker_reserves(final_now)
        active_untils = [
            refreshed[(adapter.name, model.id)]
            for adapter, model in all_enabled
            if (adapter.name, model.id) in refreshed
        ] + [
            final_reserves[adapter.name][0]
            for adapter, model in all_enabled
            if adapter.name in final_reserves
        ]
        earliest = (
            min(active_untils)
            if active_untils
            else final_now + self.config.scheduler.cooldown_base_seconds
        )
        reserve_note = (
            "; ".join(sorted({r[1] for r in final_reserves.values() if r[1]}))
            if final_reserves and not last_quota_err
            else ""
        )
        return self._park_waiting_quota(
            task_id,
            earliest,
            reserve_note
            or f"All eligible models hit quota limits ({last_quota_err or last_timeout_err or '429'})",
        )

    def plan_subtasks(
        self,
        *,
        title: str,
        prompt: str,
        repo_path: str,
        allow_free_models: bool = True,
    ) -> dict[str, Any]:
        """Use the top healthy model to propose 2-5 independent subtasks as JSON."""
        repo_root = resolve_repo_root(repo_path)
        now = self._clock()
        ordered = self._candidate_pairs(allow_free_models=allow_free_models, now=now)
        cooldowns = self.db.get_cooldown_map(now=now)
        reserves = self._worker_reserves(now)
        eligible = [
            (adapter, model)
            for adapter, model in ordered
            if (adapter.name, model.id) not in cooldowns
            and adapter.name not in reserves
        ]
        if not eligible:
            raise RuntimeError(
                "No enabled, non-cooling-down models available to plan subtasks."
            )

        planner_prompt = (
            "[Read-Only Planning Request]\n"
            "Do NOT create, modify, or delete any files and do NOT run git commit.\n"
            f"Break this task for repository `{repo_root}` into 2 to 5 independent, "
            "non-overlapping parallel coding subtasks that can be executed on separate "
            "branches and merged cleanly afterward.\n\n"
            "Return ONLY a valid JSON array (no extra prose) matching:\n"
            '[{"title": "short title", "prompt": "exact scoped instructions"}]\n\n'
            f"Task Title: {title.strip()}\n"
            f"Task Goal:\n{prompt.strip()}"
        )

        last_err = ""
        pre_head, pre_status = get_repo_snapshot(repo_root)
        for adapter, model in eligible:
            label = _worker_model_label(adapter.name, model.id)
            t0 = time.monotonic()
            res = adapter.run_task(
                prompt=planner_prompt,
                model=model.id,
                worktree_path=repo_root,
                timeout_seconds=min(self.config.scheduler.task_timeout_seconds, 180),
            )
            dur = max(0.0, time.monotonic() - t0)
            post_head, post_status = get_repo_snapshot(repo_root)
            if pre_head and (post_head != pre_head or post_status != pre_status):
                self.db.record_model_attempt(
                    worker=adapter.name,
                    model=model.id,
                    outcome="error",
                    duration_seconds=dur,
                    error="Planner modified repository files",
                    demote=True,
                )
                raise RuntimeError(
                    f"Planner {label} modified repository state; aborting plan."
                )

            if res.status == "quota_exceeded":
                last_err = res.error or "Quota exceeded"
                self.db.record_model_attempt(
                    worker=adapter.name,
                    model=model.id,
                    outcome="quota_exceeded",
                    duration_seconds=dur,
                    error=last_err,
                    demote=True,
                )
                self.db.record_model_cooldown(
                    worker=adapter.name,
                    model=model.id,
                    base_seconds=self.config.scheduler.cooldown_base_seconds,
                    max_seconds=self.config.scheduler.cooldown_max_seconds,
                    error=last_err,
                    retry_after_seconds=res.retry_after_seconds,
                )
                continue

            if res.status == "error":
                last_err = res.error or "Planner failed"
                outcome = "timeout" if res.timed_out else "error"
                self.db.record_model_attempt(
                    worker=adapter.name,
                    model=model.id,
                    outcome=outcome,
                    duration_seconds=dur,
                    error=last_err,
                    demote=True,
                )
                if res.timed_out:
                    continue
                raise RuntimeError(f"Planner {label} failed: {last_err}")

            try:
                subtasks = _parse_subtask_plan(res.output)
            except ValueError as exc:
                last_err = str(exc)
                self.db.record_model_attempt(
                    worker=adapter.name,
                    model=model.id,
                    outcome="error",
                    duration_seconds=dur,
                    error=last_err,
                    demote=True,
                )
                continue

            self.db.record_model_attempt(
                worker=adapter.name,
                model=model.id,
                outcome="ok",
                duration_seconds=dur,
                demote=False,
            )
            return {"model": label, "subtasks": subtasks}

        raise RuntimeError(f"Unable to generate subtask plan: {last_err}")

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
        record_model_completion: bool = True,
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
            handoff_context="",
            last_error=last_error,
            finished_at=self._clock(),
            worktree_path="" if final_status == "MERGED" else str(worktree_path),
        )
        if record_model_completion:
            self.db.record_model_task_completed(worker=worker, model=model_id)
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

    def _run_claimed_task(self, task: dict[str, Any], now: float) -> dict[str, Any]:
        task_id = str(task["task_id"])
        try:
            return self._execute_task(task, now)
        finally:
            with self._state_lock:
                self._reserved_models.pop(task_id, None)
                self._active_tasks.pop(task_id, None)
            self.wake()

    def run_forever(self, stop_event: threading.Event) -> None:
        """Continuously dispatch up to max_concurrency ready tasks in parallel."""
        self.start_recovery()
        max_workers = max(1, int(self.config.scheduler.max_concurrency))
        active_futures: set[Future[dict[str, Any]]] = set()
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="slim-mesh-worker"
        ) as pool:
            while not stop_event.is_set():
                self._wake_event.clear()
                done = {f for f in active_futures if f.done()}
                active_futures -= done

                wait_needed = False
                while not stop_event.is_set() and len(active_futures) < max_workers:
                    now = self._clock()
                    self.last_cycle_at = now
                    with self._state_lock:
                        exclude_ids = set(self._active_tasks)
                        busy_keys = set(self._reserved_models.values())
                    # Avoid claiming extra tasks when every non-cooling-down model is already busy.
                    ordered_free = self._candidate_pairs(
                        allow_free_models=True, now=now
                    )
                    cooldowns = self.db.get_cooldown_map(now=now)
                    has_unreserved_ready = any(
                        (a.name, m.id) not in cooldowns
                        and (a.name, m.id) not in busy_keys
                        for a, m in ordered_free
                    )
                    if not has_unreserved_ready and active_futures:
                        wait_needed = True
                        break
                    task = self.db.claim_next_task(
                        now=now, exclude_task_ids=exclude_ids
                    )
                    if task is None:
                        wait_needed = True
                        break
                    tid = str(task["task_id"])
                    with self._state_lock:
                        self._active_tasks[tid] = "starting"
                    fut = pool.submit(self._run_claimed_task, task, now)
                    fut.add_done_callback(lambda _f: self.wake())
                    active_futures.add(fut)

                if wait_needed or len(active_futures) >= max_workers:
                    self._wake_event.wait(timeout=self.config.scheduler.poll_seconds)
