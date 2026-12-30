"""Single SQLite WAL database for tasks, model cooldowns, events, and FTS5 lessons."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from slim_mesh.safety import redact_text, truncate_tail

VALID_PRIORITIES = ("high", "normal", "low")
VALID_STATUSES = (
    "QUEUED",
    "RUNNING",
    "WAITING_QUOTA",
    "REVIEW",
    "MERGED",
    "FAILED",
    "CANCELLED",
)

_PRIORITY_RANK_SQL = (
    "CASE priority WHEN 'high' THEN 3 WHEN 'normal' THEN 2 WHEN 'low' THEN 1 ELSE 0 END"
)

_TASK_UPDATABLE_COLUMNS = frozenset(
    {
        "title",
        "prompt",
        "repo_path",
        "base_branch",
        "branch_name",
        "worktree_path",
        "test_cmd",
        "priority",
        "status",
        "allow_free_models",
        "auto_merge",
        "run_after",
        "next_retry_at",
        "retry_count",
        "max_retries",
        "assigned_worker",
        "assigned_model",
        "diff_stat",
        "has_changes",
        "test_passed",
        "test_output",
        "handoff_context",
        "parent_task_id",
        "task_kind",
        "depends_on_json",
        "last_error",
        "updated_at",
        "started_at",
        "finished_at",
    }
)


def parse_timestamp(value: float | str | None) -> float | None:
    """Parse unix epoch float or ISO-8601 string into UTC unix timestamp."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency_key is reused with a different request payload."""


def _compute_request_fingerprint(
    *,
    title: str,
    prompt: str,
    repo_path: str,
    base_branch: str = "",
    test_cmd: str = "",
    priority: str = "normal",
    allow_free_models: bool = True,
    auto_merge: bool = False,
) -> str:
    payload = {
        "title": title.strip(),
        "prompt": prompt.strip(),
        "repo_path": repo_path.strip(),
        "base_branch": base_branch.strip(),
        "test_cmd": test_cmd.strip(),
        "priority": priority.lower().strip(),
        "allow_free_models": bool(allow_free_models),
        "auto_merge": bool(auto_merge),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _safe_fts_query(raw: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", raw or "")
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"*' for tok in tokens[:12])


class MeshDB:
    """Lightweight SQLite WAL persistence layer for Slim Mesh."""

    def __init__(
        self,
        db_path: Path | str,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    repo_path TEXT NOT NULL,
                    base_branch TEXT NOT NULL DEFAULT '',
                    branch_name TEXT NOT NULL DEFAULT '',
                    worktree_path TEXT NOT NULL DEFAULT '',
                    test_cmd TEXT NOT NULL DEFAULT '',
                    priority TEXT NOT NULL DEFAULT 'normal',
                    status TEXT NOT NULL DEFAULT 'QUEUED',
                    allow_free_models INTEGER NOT NULL DEFAULT 1,
                    auto_merge INTEGER NOT NULL DEFAULT 0,
                    run_after REAL,
                    next_retry_at REAL,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    max_retries INTEGER NOT NULL DEFAULT 2,
                    assigned_worker TEXT NOT NULL DEFAULT '',
                    assigned_model TEXT NOT NULL DEFAULT '',
                    diff_stat TEXT NOT NULL DEFAULT '',
                    has_changes INTEGER NOT NULL DEFAULT 0,
                    test_passed INTEGER,
                    test_output TEXT NOT NULL DEFAULT '',
                    handoff_context TEXT NOT NULL DEFAULT '',
                    parent_task_id TEXT NOT NULL DEFAULT '',
                    task_kind TEXT NOT NULL DEFAULT 'single',
                    depends_on_json TEXT NOT NULL DEFAULT '[]',
                    idempotency_key TEXT NOT NULL DEFAULT '',
                    request_fingerprint TEXT NOT NULL DEFAULT '',
                    run_instance_id TEXT NOT NULL DEFAULT '',
                    turn_token TEXT NOT NULL DEFAULT '',
                    cancel_requested_at REAL,
                    cancel_fence_state TEXT NOT NULL DEFAULT '',
                    last_error TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL
                );

                CREATE INDEX IF NOT EXISTS idx_tasks_status_priority
                    ON tasks (status, priority, created_at);

                CREATE TABLE IF NOT EXISTS model_cooldowns (
                    worker TEXT NOT NULL,
                    model TEXT NOT NULL,
                    cooldown_until REAL NOT NULL,
                    consecutive_429s INTEGER NOT NULL DEFAULT 1,
                    last_error TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (worker, model)
                );

                CREATE TABLE IF NOT EXISTS model_stats (
                    worker TEXT NOT NULL,
                    model TEXT NOT NULL,
                    queue_order INTEGER NOT NULL DEFAULT 0,
                    disabled INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    tasks_completed INTEGER NOT NULL DEFAULT 0,
                    successes INTEGER NOT NULL DEFAULT 0,
                    quota_failures INTEGER NOT NULL DEFAULT 0,
                    timeouts INTEGER NOT NULL DEFAULT 0,
                    errors INTEGER NOT NULL DEFAULT 0,
                    total_duration_seconds REAL NOT NULL DEFAULT 0.0,
                    last_status TEXT NOT NULL DEFAULT '',
                    last_error TEXT NOT NULL DEFAULT '',
                    last_used_at REAL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (worker, model)
                );

                CREATE TABLE IF NOT EXISTS task_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    level TEXT NOT NULL DEFAULT 'info',
                    message TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (task_id) REFERENCES tasks(task_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_task_events_task_id
                    ON task_events (task_id, id);

                CREATE VIRTUAL TABLE IF NOT EXISTS lessons_fts USING fts5(
                    task_id UNINDEXED,
                    title,
                    summary,
                    tags
                );
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('state_version', '0')"
            )
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(tasks)").fetchall()
            }
            for col_name, col_def in (
                ("handoff_context", "TEXT NOT NULL DEFAULT ''"),
                ("parent_task_id", "TEXT NOT NULL DEFAULT ''"),
                ("task_kind", "TEXT NOT NULL DEFAULT 'single'"),
                ("depends_on_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("idempotency_key", "TEXT NOT NULL DEFAULT ''"),
                ("request_fingerprint", "TEXT NOT NULL DEFAULT ''"),
                ("run_instance_id", "TEXT NOT NULL DEFAULT ''"),
                ("turn_token", "TEXT NOT NULL DEFAULT ''"),
                ("cancel_requested_at", "REAL"),
                ("cancel_fence_state", "TEXT NOT NULL DEFAULT ''"),
            ):
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE tasks ADD COLUMN {col_name} {col_def}")
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_tasks_idempotency_key
                    ON tasks (idempotency_key) WHERE idempotency_key != ''
                """
            )

    @staticmethod
    def _bump_version(conn: sqlite3.Connection) -> None:
        conn.execute(
            "UPDATE meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) "
            "WHERE key = 'state_version'"
        )

    @staticmethod
    def _row_to_task(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        data = dict(row)
        data["allow_free_models"] = bool(data["allow_free_models"])
        data["auto_merge"] = bool(data["auto_merge"])
        data["has_changes"] = bool(data["has_changes"])
        if data["test_passed"] is not None:
            data["test_passed"] = bool(data["test_passed"])
        try:
            parsed = json.loads(str(data.get("depends_on_json") or "[]"))
            data["depends_on"] = (
                [str(item) for item in parsed] if isinstance(parsed, list) else []
            )
        except json.JSONDecodeError:
            data["depends_on"] = []
        return data

    def get_state_version(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'state_version'"
            ).fetchone()
            return int(row["value"]) if row else 0

    def integrity_check(self) -> bool:
        with self._connect() as conn:
            row = conn.execute("PRAGMA quick_check;").fetchone()
            return bool(row and row[0] == "ok")

    def add_task(
        self,
        *,
        title: str,
        prompt: str,
        repo_path: str,
        base_branch: str = "",
        test_cmd: str = "",
        priority: str = "normal",
        allow_free_models: bool = True,
        auto_merge: bool = False,
        run_after: float | str | None = None,
        max_retries: int = 2,
        idempotency_key: str = "",
    ) -> dict[str, Any]:
        task, _reused = self.add_task_with_status(
            title=title,
            prompt=prompt,
            repo_path=repo_path,
            base_branch=base_branch,
            test_cmd=test_cmd,
            priority=priority,
            allow_free_models=allow_free_models,
            auto_merge=auto_merge,
            run_after=run_after,
            max_retries=max_retries,
            idempotency_key=idempotency_key,
        )
        return task

    def add_task_with_status(
        self,
        *,
        title: str,
        prompt: str,
        repo_path: str,
        base_branch: str = "",
        test_cmd: str = "",
        priority: str = "normal",
        allow_free_models: bool = True,
        auto_merge: bool = False,
        run_after: float | str | None = None,
        max_retries: int = 2,
        idempotency_key: str = "",
    ) -> tuple[dict[str, Any], bool]:
        prio = priority.lower().strip()
        if prio not in VALID_PRIORITIES:
            raise ValueError(f"Invalid priority {priority!r}; use {VALID_PRIORITIES}")
        clean_title = title.strip()
        clean_prompt = prompt.strip()
        clean_repo = repo_path.strip()
        clean_base = base_branch.strip()
        clean_test = test_cmd.strip()
        clean_key = (idempotency_key or "").strip()
        if not clean_title or not clean_prompt or not clean_repo:
            raise ValueError("title, prompt, and repo_path are required")
        run_after_ts = parse_timestamp(run_after)
        fingerprint = _compute_request_fingerprint(
            title=clean_title,
            prompt=clean_prompt,
            repo_path=clean_repo,
            base_branch=clean_base,
            test_cmd=clean_test,
            priority=prio,
            allow_free_models=allow_free_models,
            auto_merge=auto_merge,
        )
        now = self._clock()
        task_id = f"t_{uuid.uuid4().hex[:8]}"

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if clean_key:
                existing = conn.execute(
                    "SELECT * FROM tasks WHERE idempotency_key = ?", (clean_key,)
                ).fetchone()
                if existing is not None:
                    if str(existing["request_fingerprint"]) == fingerprint:
                        return self._row_to_task(existing), True  # type: ignore[return-value]
                    raise IdempotencyConflictError(
                        f"Idempotency key {clean_key!r} already used with a different request payload"
                    )
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, title, prompt, repo_path, base_branch, test_cmd,
                    priority, status, allow_free_models, auto_merge,
                    run_after, max_retries, idempotency_key, request_fingerprint,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    clean_title,
                    clean_prompt,
                    clean_repo,
                    clean_base,
                    clean_test,
                    prio,
                    int(bool(allow_free_models)),
                    int(bool(auto_merge)),
                    run_after_ts,
                    max(0, int(max_retries)),
                    clean_key,
                    fingerprint,
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO task_events (task_id, stage, level, message, created_at)
                VALUES (?, 'QUEUED', 'info', ?, ?)
                """,
                (
                    task_id,
                    redact_text(f"Task queued (priority={prio}, repo={clean_repo})"),
                    now,
                ),
            )
            self._bump_version(conn)
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        return self._row_to_task(row), False  # type: ignore[return-value]

    def set_attempt_identity(
        self, task_id: str, instance_id: str, turn_token: str
    ) -> dict[str, Any] | None:
        """Persist per-attempt fencing tokens without clearing an active fence."""
        now = self._clock()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET run_instance_id = ?,
                    turn_token = ?,
                    cancel_fence_state = CASE
                        WHEN cancel_fence_state = 'fenced' THEN 'fenced'
                        ELSE ''
                    END,
                    cancel_requested_at = CASE
                        WHEN cancel_fence_state = 'fenced' THEN cancel_requested_at
                        ELSE NULL
                    END,
                    updated_at = ?
                WHERE task_id = ?
                """,
                (instance_id.strip(), turn_token.strip(), now, task_id),
            )
            self._bump_version(conn)
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        return self._row_to_task(row)

    def resolve_cancel_fence(
        self, task_id: str, state: Literal["confirmed", "failed", ""]
    ) -> dict[str, Any] | None:
        """Record final cancel fence state after worker teardown completes."""
        if state not in ("confirmed", "failed", ""):
            raise ValueError(f"Invalid cancel_fence_state: {state!r}")
        now = self._clock()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET cancel_fence_state = ?, updated_at = ?
                WHERE task_id = ?
                """,
                (state, now, task_id),
            )
            self._bump_version(conn)
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        return self._row_to_task(row)

    def request_cancel(
        self,
        task_id: str,
        *,
        instance_id: str = "",
        turn_token: str = "",
    ) -> dict[str, Any]:
        """Cancel a task immediately or fence a live RUNNING attempt.

        Returns a dict with outcome in {'not_found', 'skipped', 'cancelled', 'fenced'}.
        """
        want_inst = (instance_id or "").strip()
        want_turn = (turn_token or "").strip()
        now = self._clock()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if row is None:
                return {"outcome": "not_found"}
            task = self._row_to_task(row)
            assert task is not None
            status = str(task["status"])
            if status in ("MERGED", "CANCELLED", "FAILED"):
                return {"outcome": "skipped", "task": task}
            if want_inst and want_inst != str(task.get("run_instance_id") or ""):
                return {"outcome": "skipped", "reason": "stale_target", "task": task}
            if want_turn and want_turn != str(task.get("turn_token") or ""):
                return {"outcome": "skipped", "reason": "stale_target", "task": task}
            if status in ("QUEUED", "WAITING_QUOTA", "REVIEW"):
                conn.execute(
                    """
                    UPDATE tasks
                    SET status = 'CANCELLED',
                        next_retry_at = NULL,
                        cancel_requested_at = COALESCE(cancel_requested_at, ?),
                        cancel_fence_state = '',
                        finished_at = ?,
                        updated_at = ?
                    WHERE task_id = ?
                    """,
                    (now, now, now, task_id),
                )
                conn.execute(
                    """
                    INSERT INTO task_events (task_id, stage, level, message, created_at)
                    VALUES (?, 'CANCELLED', 'warn', 'Cancelled by request.', ?)
                    """,
                    (task_id, now),
                )
                self._bump_version(conn)
                updated = conn.execute(
                    "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
                ).fetchone()
                return {"outcome": "cancelled", "task": self._row_to_task(updated)}

            already_fenced = str(task.get("cancel_fence_state") or "") == "fenced"
            conn.execute(
                """
                UPDATE tasks
                SET cancel_fence_state = 'fenced',
                    cancel_requested_at = COALESCE(cancel_requested_at, ?),
                    updated_at = ?
                WHERE task_id = ?
                """,
                (now, now, task_id),
            )
            if not already_fenced:
                conn.execute(
                    """
                    INSERT INTO task_events (task_id, stage, level, message, created_at)
                    VALUES (?, 'CANCEL_REQUESTED', 'warn',
                            'Cancellation fenced; awaiting active worker exit.', ?)
                    """,
                    (task_id, now),
                )
            self._bump_version(conn)
            updated = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            return {"outcome": "fenced", "task": self._row_to_task(updated)}

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        return self._row_to_task(row)

    def get_tasks_by_ids(self, task_ids: list[str]) -> list[dict[str, Any]]:
        clean = [tid.strip() for tid in task_ids if tid and tid.strip()]
        if not clean:
            return []
        placeholders = ",".join("?" for _ in clean)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM tasks WHERE task_id IN ({placeholders})", clean
            ).fetchall()
        by_id = {str(r["task_id"]): self._row_to_task(r) for r in rows}
        return [by_id[tid] for tid in clean if by_id.get(tid) is not None]  # type: ignore[misc]

    def add_split_task(
        self,
        *,
        title: str,
        prompt: str,
        repo_path: str,
        subtasks: list[dict[str, str]],
        base_branch: str = "",
        test_cmd: str = "",
        priority: str = "normal",
        allow_free_models: bool = True,
        auto_merge: bool = False,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        """Atomically queue parallel subtasks plus a final dependent combine task."""
        prio = priority.lower().strip()
        if prio not in VALID_PRIORITIES:
            raise ValueError(f"Invalid priority {priority!r}; use {VALID_PRIORITIES}")
        clean_title = title.strip()
        clean_prompt = prompt.strip()
        clean_repo = repo_path.strip()
        if not clean_title or not clean_repo:
            raise ValueError("title and repo_path are required")
        cleaned_subs: list[tuple[str, str]] = []
        for idx, item in enumerate(subtasks):
            st_title = str(item.get("title") or "").strip()
            st_prompt = str(item.get("prompt") or "").strip()
            if not st_title or not st_prompt:
                raise ValueError(f"subtasks[{idx}] requires title and prompt")
            cleaned_subs.append((st_title, st_prompt))
        if len(cleaned_subs) < 2:
            raise ValueError("At least 2 subtasks are required for a split task")

        now = self._clock()
        parent_id = f"p_{uuid.uuid4().hex[:8]}"
        sub_ids: list[str] = []
        with self._connect() as conn:
            for st_title, st_prompt in cleaned_subs:
                sub_id = f"t_{uuid.uuid4().hex[:8]}"
                sub_ids.append(sub_id)
                conn.execute(
                    """
                    INSERT INTO tasks (
                        task_id, title, prompt, repo_path, base_branch, test_cmd,
                        priority, status, allow_free_models, auto_merge,
                        max_retries, parent_task_id, task_kind, depends_on_json,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, '', ?, 'QUEUED', ?, 0, ?, ?, 'subtask', '[]', ?, ?)
                    """,
                    (
                        sub_id,
                        st_title,
                        st_prompt,
                        clean_repo,
                        base_branch.strip(),
                        prio,
                        int(bool(allow_free_models)),
                        max(0, int(max_retries)),
                        parent_id,
                        now,
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO task_events (task_id, stage, level, message, created_at)
                    VALUES (?, 'QUEUED', 'info', ?, ?)
                    """,
                    (
                        sub_id,
                        redact_text(
                            f"Queued parallel subtask under {parent_id} (repo={clean_repo})"
                        ),
                        now,
                    ),
                )

            combine_id = f"t_{uuid.uuid4().hex[:8]}"
            combine_prompt = clean_prompt or (
                f"Combine outputs from subtasks {', '.join(sub_ids)} for: {clean_title}"
            )
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, title, prompt, repo_path, base_branch, test_cmd,
                    priority, status, allow_free_models, auto_merge,
                    max_retries, parent_task_id, task_kind, depends_on_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?, ?, ?, ?, 'combine', ?, ?, ?)
                """,
                (
                    combine_id,
                    f"Combine: {clean_title}",
                    combine_prompt,
                    clean_repo,
                    base_branch.strip(),
                    test_cmd.strip(),
                    prio,
                    int(bool(allow_free_models)),
                    int(bool(auto_merge)),
                    max(0, int(max_retries)),
                    parent_id,
                    json.dumps(sub_ids),
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO task_events (task_id, stage, level, message, created_at)
                VALUES (?, 'QUEUED', 'info', ?, ?)
                """,
                (
                    combine_id,
                    f"Combine task waiting on {len(sub_ids)} subtask(s): {', '.join(sub_ids)}",
                    now,
                ),
            )
            self._bump_version(conn)
            all_ids = [*sub_ids, combine_id]
            ph = ",".join("?" for _ in all_ids)
            rows = conn.execute(
                f"SELECT * FROM tasks WHERE task_id IN ({ph})", all_ids
            ).fetchall()

        by_id = {str(r["task_id"]): self._row_to_task(r) for r in rows}
        return {
            "parent_task_id": parent_id,
            "subtasks": [by_id[sid] for sid in sub_ids],
            "combine_task": by_id[combine_id],
        }

    def fail_blocked_combine_tasks(self) -> list[str]:
        """Fail waiting combine tasks if any dependency failed or was cancelled."""
        now = self._clock()
        failed_ids: list[str] = []
        with self._connect() as conn:
            candidates = conn.execute(
                """
                SELECT task_id, depends_on_json FROM tasks
                WHERE status IN ('QUEUED', 'WAITING_QUOTA')
                  AND depends_on_json != '[]'
                """
            ).fetchall()
            for row in candidates:
                tid = str(row["task_id"])
                try:
                    deps = [str(d) for d in json.loads(str(row["depends_on_json"]))]
                except json.JSONDecodeError:
                    continue
                if not deps:
                    continue
                ph = ",".join("?" for _ in deps)
                dep_rows = conn.execute(
                    f"SELECT task_id, status FROM tasks WHERE task_id IN ({ph})", deps
                ).fetchall()
                dep_map = {str(r["task_id"]): str(r["status"]) for r in dep_rows}
                bad = [
                    f"{d}={dep_map.get(d, 'MISSING')}"
                    for d in deps
                    if dep_map.get(d) in ("FAILED", "CANCELLED") or d not in dep_map
                ]
                if not bad:
                    continue
                msg = f"Blocked by failed/cancelled dependency: {', '.join(bad)}"
                conn.execute(
                    """
                    UPDATE tasks
                    SET status = 'FAILED', last_error = ?, finished_at = ?, updated_at = ?
                    WHERE task_id = ?
                    """,
                    (msg, now, now, tid),
                )
                conn.execute(
                    """
                    INSERT INTO task_events (task_id, stage, level, message, created_at)
                    VALUES (?, 'FAILED', 'error', ?, ?)
                    """,
                    (tid, msg, now),
                )
                failed_ids.append(tid)
            if failed_ids:
                self._bump_version(conn)
        return failed_ids

    def list_tasks(
        self, status: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    f"""
                    SELECT * FROM tasks
                    WHERE status = ?
                    ORDER BY {_PRIORITY_RANK_SQL} DESC, created_at ASC
                    LIMIT ?
                    """,
                    (status.upper().strip(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM tasks
                    ORDER BY
                        CASE status
                            WHEN 'RUNNING' THEN 1
                            WHEN 'REVIEW' THEN 2
                            WHEN 'WAITING_QUOTA' THEN 3
                            WHEN 'QUEUED' THEN 4
                            WHEN 'FAILED' THEN 5
                            WHEN 'MERGED' THEN 6
                            ELSE 7
                        END,
                        created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [self._row_to_task(r) for r in rows if r is not None]

    def task_counts(self) -> dict[str, int]:
        counts = {s: 0 for s in VALID_STATUSES}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM tasks GROUP BY status"
            ).fetchall()
        for row in rows:
            counts[str(row["status"])] = int(row["cnt"])
        return counts

    def add_event(
        self, task_id: str, stage: str, message: str, level: str = "info"
    ) -> None:
        now = self._clock()
        clean_msg = truncate_tail(message, max_chars=2000)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO task_events (task_id, stage, level, message, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (task_id, stage.upper(), level.lower(), clean_msg, now),
            )
            self._bump_version(conn)

    def list_events(self, task_id: str, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, task_id, stage, level, message, created_at
                FROM task_events
                WHERE task_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (task_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_task(self, task_id: str, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            return self.get_task(task_id)
        unknown = set(fields) - _TASK_UPDATABLE_COLUMNS
        if unknown:
            raise ValueError(f"Non-updatable task columns: {sorted(unknown)}")
        updates = dict(fields)
        updates["updated_at"] = self._clock()
        if "status" in updates:
            status_val = str(updates["status"]).upper()
            if status_val not in VALID_STATUSES:
                raise ValueError(f"Invalid status: {status_val}")
            updates["status"] = status_val
        for bool_col in ("allow_free_models", "auto_merge", "has_changes"):
            if bool_col in updates and updates[bool_col] is not None:
                updates[bool_col] = int(bool(updates[bool_col]))
        if "test_passed" in updates and updates["test_passed"] is not None:
            updates["test_passed"] = int(bool(updates["test_passed"]))
        if "last_error" in updates and updates["last_error"] is not None:
            updates["last_error"] = truncate_tail(str(updates["last_error"]), 3000)
        if "test_output" in updates and updates["test_output"] is not None:
            updates["test_output"] = truncate_tail(str(updates["test_output"]), 4000)
        if "handoff_context" in updates and updates["handoff_context"] is not None:
            updates["handoff_context"] = truncate_tail(
                redact_text(str(updates["handoff_context"])), 3000
            )

        set_clause = ", ".join(f"{col} = ?" for col in updates)
        params = list(updates.values()) + [task_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE tasks SET {set_clause} WHERE task_id = ?", params)
            self._bump_version(conn)
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        return self._row_to_task(row)

    def claim_next_task(
        self,
        now: float | None = None,
        exclude_task_ids: set[str] | None = None,
    ) -> dict[str, Any] | None:
        """Atomically claim the highest-priority ready QUEUED/WAITING_QUOTA task."""
        ts = self._clock() if now is None else float(now)
        self.fail_blocked_combine_tasks()
        excluded = exclude_task_ids or set()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                f"""
                SELECT * FROM tasks
                WHERE (
                    status = 'QUEUED'
                    AND (run_after IS NULL OR run_after <= ?)
                ) OR (
                    status = 'WAITING_QUOTA'
                    AND (next_retry_at IS NULL OR next_retry_at <= ?)
                )
                ORDER BY {_PRIORITY_RANK_SQL} DESC, created_at ASC
                """,
                (ts, ts),
            ).fetchall()
            chosen = None
            for row in rows:
                tid = str(row["task_id"])
                if tid in excluded:
                    continue
                raw_deps = str(row["depends_on_json"] or "[]")
                if raw_deps != "[]":
                    try:
                        deps = [str(d) for d in json.loads(raw_deps)]
                    except json.JSONDecodeError:
                        deps = []
                    if deps:
                        ph = ",".join("?" for _ in deps)
                        dep_rows = conn.execute(
                            f"SELECT task_id, status FROM tasks WHERE task_id IN ({ph})",
                            deps,
                        ).fetchall()
                        dep_map = {
                            str(r["task_id"]): str(r["status"]) for r in dep_rows
                        }
                        if not all(
                            dep_map.get(d) in ("REVIEW", "MERGED") for d in deps
                        ):
                            continue
                chosen = row
                break
            if chosen is None:
                return None
            task_id = str(chosen["task_id"])
            started = chosen["started_at"] if chosen["started_at"] is not None else ts
            conn.execute(
                """
                UPDATE tasks
                SET status = 'RUNNING',
                    next_retry_at = NULL,
                    started_at = ?,
                    updated_at = ?
                WHERE task_id = ?
                """,
                (started, ts, task_id),
            )
            self._bump_version(conn)
            updated = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        return self._row_to_task(updated)

    def recover_orphaned_running_tasks(self) -> list[str]:
        """Reset unfenced RUNNING tasks to QUEUED and finalize fenced cancellations."""
        now = self._clock()
        recovered: list[str] = []
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT task_id, cancel_fence_state FROM tasks WHERE status = 'RUNNING'"
            ).fetchall()
            for row in rows:
                tid = str(row["task_id"])
                recovered.append(tid)
                if str(row["cancel_fence_state"] or "") == "fenced":
                    conn.execute(
                        """
                        UPDATE tasks
                        SET status = 'CANCELLED',
                            cancel_fence_state = 'confirmed',
                            next_retry_at = NULL,
                            finished_at = ?,
                            updated_at = ?
                        WHERE task_id = ?
                        """,
                        (now, now, tid),
                    )
                    conn.execute(
                        """
                        INSERT INTO task_events (task_id, stage, level, message, created_at)
                        VALUES (?, 'CANCELLED', 'warn',
                                'Finalized fenced cancellation during crash recovery', ?)
                        """,
                        (tid, now),
                    )
                else:
                    conn.execute(
                        "UPDATE tasks SET status = 'QUEUED', updated_at = ? "
                        "WHERE task_id = ?",
                        (now, tid),
                    )
                    conn.execute(
                        """
                        INSERT INTO task_events (task_id, stage, level, message, created_at)
                        VALUES (?, 'RECOVERY', 'warn',
                                'Recovered orphaned RUNNING task back to QUEUED after restart', ?)
                        """,
                        (tid, now),
                    )
            if recovered:
                self._bump_version(conn)
        return recovered

    def record_model_cooldown(
        self,
        *,
        worker: str,
        model: str,
        base_seconds: int,
        max_seconds: int,
        error: str,
        retry_after_seconds: int | None = None,
    ) -> float:
        """Apply exponential backoff (or explicit Retry-After) for (worker, model)."""
        now = self._clock()
        clean_err = truncate_tail(error, 500)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT consecutive_429s FROM model_cooldowns "
                "WHERE worker = ? AND model = ?",
                (worker, model),
            ).fetchone()
            streak = (int(existing["consecutive_429s"]) + 1) if existing else 1
            if retry_after_seconds is not None and retry_after_seconds > 0:
                delay = min(int(retry_after_seconds), max_seconds)
            else:
                delay = min(int(base_seconds * (3 ** (streak - 1))), max_seconds)
            cooldown_until = now + delay
            conn.execute(
                """
                INSERT INTO model_cooldowns (
                    worker, model, cooldown_until, consecutive_429s, last_error, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(worker, model) DO UPDATE SET
                    cooldown_until = excluded.cooldown_until,
                    consecutive_429s = excluded.consecutive_429s,
                    last_error = excluded.last_error,
                    updated_at = excluded.updated_at
                """,
                (worker, model, cooldown_until, streak, clean_err, now),
            )
            self._bump_version(conn)
        return cooldown_until

    def clear_model_cooldown(
        self, worker: str | None = None, model: str | None = None
    ) -> int:
        with self._connect() as conn:
            if worker and model:
                cur = conn.execute(
                    "DELETE FROM model_cooldowns WHERE worker = ? AND model = ?",
                    (worker, model),
                )
            elif worker:
                cur = conn.execute(
                    "DELETE FROM model_cooldowns WHERE worker = ?", (worker,)
                )
            else:
                cur = conn.execute("DELETE FROM model_cooldowns")
            deleted = cur.rowcount
            if deleted:
                self._bump_version(conn)
        return deleted

    def list_cooldowns(self, now: float | None = None) -> list[dict[str, Any]]:
        ts = self._clock() if now is None else float(now)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT worker, model, cooldown_until, consecutive_429s, last_error, updated_at
                FROM model_cooldowns
                ORDER BY cooldown_until ASC
                """
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["remaining_seconds"] = max(0, round(item["cooldown_until"] - ts))
            item["active"] = item["cooldown_until"] > ts
            results.append(item)
        return results

    def get_cooldown_map(
        self, now: float | None = None
    ) -> dict[tuple[str, str], float]:
        ts = self._clock() if now is None else float(now)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT worker, model, cooldown_until FROM model_cooldowns "
                "WHERE cooldown_until > ?",
                (ts,),
            ).fetchall()
        return {
            (str(r["worker"]), str(r["model"])): float(r["cooldown_until"])
            for r in rows
        }

    @staticmethod
    def _ensure_model_row(
        conn: sqlite3.Connection, worker: str, model: str, now: float
    ) -> None:
        existing = conn.execute(
            "SELECT 1 FROM model_stats WHERE worker = ? AND model = ?",
            (worker, model),
        ).fetchone()
        if existing is not None:
            return
        max_row = conn.execute(
            "SELECT COALESCE(MAX(queue_order), -1) AS mx FROM model_stats"
        ).fetchone()
        next_pos = int(max_row["mx"]) + 1 if max_row else 0
        conn.execute(
            """
            INSERT INTO model_stats (worker, model, queue_order, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (worker, model, next_pos, now),
        )

    def ensure_models_seeded(self, worker_models: list[tuple[str, str]]) -> None:
        now = self._clock()
        with self._connect() as conn:
            changed = False
            for worker, model in worker_models:
                before = conn.execute(
                    "SELECT 1 FROM model_stats WHERE worker = ? AND model = ?",
                    (worker, model),
                ).fetchone()
                if before is None:
                    self._ensure_model_row(conn, worker, model, now)
                    changed = True
            if changed:
                self._bump_version(conn)

    def record_model_attempt(
        self,
        *,
        worker: str,
        model: str,
        outcome: str,
        duration_seconds: float = 0.0,
        error: str = "",
        demote: bool = False,
    ) -> None:
        """Record one dispatch attempt outcome and optionally demote to queue back."""
        now = self._clock()
        col = {
            "ok": "successes",
            "quota_exceeded": "quota_failures",
            "timeout": "timeouts",
        }.get(outcome, "errors")
        clean_err = redact_text(truncate_tail(error, 500)) if error else ""
        dur = max(0.0, float(duration_seconds))
        with self._connect() as conn:
            self._ensure_model_row(conn, worker, model, now)
            conn.execute(
                f"""
                UPDATE model_stats
                SET attempts = attempts + 1,
                    {col} = {col} + 1,
                    total_duration_seconds = total_duration_seconds + ?,
                    last_status = ?,
                    last_error = ?,
                    last_used_at = ?,
                    updated_at = ?
                WHERE worker = ? AND model = ?
                """,
                (dur, outcome, clean_err, now, now, worker, model),
            )
            if demote:
                max_row = conn.execute(
                    "SELECT COALESCE(MAX(queue_order), -1) AS mx FROM model_stats"
                ).fetchone()
                next_pos = int(max_row["mx"]) + 1 if max_row else 0
                conn.execute(
                    "UPDATE model_stats SET queue_order = ?, updated_at = ? "
                    "WHERE worker = ? AND model = ?",
                    (next_pos, now, worker, model),
                )
            self._bump_version(conn)

    def record_model_task_completed(self, *, worker: str, model: str) -> None:
        now = self._clock()
        with self._connect() as conn:
            self._ensure_model_row(conn, worker, model, now)
            conn.execute(
                """
                UPDATE model_stats
                SET tasks_completed = tasks_completed + 1, updated_at = ?
                WHERE worker = ? AND model = ?
                """,
                (now, worker, model),
            )
            self._bump_version(conn)

    def demote_model_to_back(self, *, worker: str, model: str) -> int:
        now = self._clock()
        with self._connect() as conn:
            self._ensure_model_row(conn, worker, model, now)
            max_row = conn.execute(
                "SELECT COALESCE(MAX(queue_order), -1) AS mx FROM model_stats"
            ).fetchone()
            next_pos = int(max_row["mx"]) + 1 if max_row else 0
            conn.execute(
                "UPDATE model_stats SET queue_order = ?, updated_at = ? "
                "WHERE worker = ? AND model = ?",
                (next_pos, now, worker, model),
            )
            self._bump_version(conn)
            return next_pos

    def set_model_disabled(
        self, *, worker: str, model: str, disabled: bool
    ) -> dict[str, Any]:
        now = self._clock()
        with self._connect() as conn:
            self._ensure_model_row(conn, worker, model, now)
            conn.execute(
                "UPDATE model_stats SET disabled = ?, updated_at = ? "
                "WHERE worker = ? AND model = ?",
                (int(bool(disabled)), now, worker, model),
            )
            self._bump_version(conn)
            row = conn.execute(
                "SELECT * FROM model_stats WHERE worker = ? AND model = ?",
                (worker, model),
            ).fetchone()
        res = dict(row)
        res["disabled"] = bool(res["disabled"])
        return res

    def reset_model_rotation(
        self,
        worker_models: list[tuple[str, str]],
        clear_disabled: bool = False,
    ) -> None:
        now = self._clock()
        with self._connect() as conn:
            for idx, (worker, model) in enumerate(worker_models):
                self._ensure_model_row(conn, worker, model, now)
                if clear_disabled:
                    conn.execute(
                        "UPDATE model_stats SET queue_order = ?, disabled = 0, updated_at = ? "
                        "WHERE worker = ? AND model = ?",
                        (idx, now, worker, model),
                    )
                else:
                    conn.execute(
                        "UPDATE model_stats SET queue_order = ?, updated_at = ? "
                        "WHERE worker = ? AND model = ?",
                        (idx, now, worker, model),
                    )
            self._bump_version(conn)

    def list_models_with_stats(
        self,
        worker_models: list[tuple[str, str, bool]],
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return configured models ordered by `(disabled, queue_order)` with stats."""
        ts = self._clock() if now is None else float(now)
        self.ensure_models_seeded([(w, m) for w, m, _free in worker_models])
        with self._connect() as conn:
            stat_rows = conn.execute("SELECT * FROM model_stats").fetchall()
            cd_rows = conn.execute(
                "SELECT worker, model, cooldown_until, last_error "
                "FROM model_cooldowns WHERE cooldown_until > ?",
                (ts,),
            ).fetchall()
        stats_map = {(str(r["worker"]), str(r["model"])): dict(r) for r in stat_rows}
        cd_map = {(str(r["worker"]), str(r["model"])): dict(r) for r in cd_rows}
        results: list[dict[str, Any]] = []
        for idx, (worker, model, is_free) in enumerate(worker_models):
            st = stats_map.get((worker, model), {})
            cd = cd_map.get((worker, model))
            attempts = int(st.get("attempts") or 0)
            successes = int(st.get("successes") or 0)
            total_dur = float(st.get("total_duration_seconds") or 0.0)
            results.append(
                {
                    "worker": worker,
                    "model": model,
                    "free": bool(is_free),
                    "config_index": idx,
                    "queue_order": int(st.get("queue_order") or 0),
                    "disabled": bool(st.get("disabled")),
                    "attempts": attempts,
                    "tasks_completed": int(st.get("tasks_completed") or 0),
                    "successes": successes,
                    "quota_failures": int(st.get("quota_failures") or 0),
                    "timeouts": int(st.get("timeouts") or 0),
                    "errors": int(st.get("errors") or 0),
                    "success_rate": (
                        round((successes / attempts) * 100.0, 1)
                        if attempts > 0
                        else None
                    ),
                    "avg_duration_seconds": (
                        round(total_dur / attempts, 1) if attempts > 0 else None
                    ),
                    "last_status": str(st.get("last_status") or ""),
                    "last_error": str(st.get("last_error") or ""),
                    "last_used_at": st.get("last_used_at"),
                    "in_cooldown": cd is not None,
                    "cooldown_until": float(cd["cooldown_until"]) if cd else None,
                    "remaining_seconds": (
                        max(0, round(float(cd["cooldown_until"]) - ts)) if cd else 0
                    ),
                }
            )
        results.sort(
            key=lambda item: (
                bool(item["disabled"]),
                int(item["queue_order"]),
                int(item["config_index"]),
            )
        )
        return results

    def save_lesson(
        self, task_id: str, title: str, summary: str, tags: str = ""
    ) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM lessons_fts WHERE task_id = ?", (task_id,))
            conn.execute(
                "INSERT INTO lessons_fts (task_id, title, summary, tags) VALUES (?, ?, ?, ?)",
                (
                    task_id,
                    redact_text(title),
                    truncate_tail(summary, 2000),
                    redact_text(tags),
                ),
            )
            self._bump_version(conn)

    def search_lessons(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        fts_query = _safe_fts_query(query)
        with self._connect() as conn:
            if not fts_query:
                rows = conn.execute(
                    "SELECT task_id, title, summary, tags FROM lessons_fts "
                    "ORDER BY rowid DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT task_id, title, summary, tags FROM lessons_fts "
                    "WHERE lessons_fts MATCH ? ORDER BY bm25(lessons_fts) LIMIT ?",
                    (fts_query, limit),
                ).fetchall()
        return [dict(r) for r in rows]
