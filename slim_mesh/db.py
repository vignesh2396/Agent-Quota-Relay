"""Single SQLite WAL database for tasks, model cooldowns, events, and FTS5 lessons."""

from __future__ import annotations

import re
import sqlite3
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
            if "handoff_context" not in cols:
                conn.execute(
                    "ALTER TABLE tasks ADD COLUMN handoff_context TEXT NOT NULL DEFAULT ''"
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
    ) -> dict[str, Any]:
        prio = priority.lower().strip()
        if prio not in VALID_PRIORITIES:
            raise ValueError(f"Invalid priority {priority!r}; use {VALID_PRIORITIES}")
        clean_title = title.strip()
        clean_prompt = prompt.strip()
        clean_repo = repo_path.strip()
        if not clean_title or not clean_prompt or not clean_repo:
            raise ValueError("title, prompt, and repo_path are required")
        run_after_ts = parse_timestamp(run_after)
        now = self._clock()
        task_id = f"t_{uuid.uuid4().hex[:8]}"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, title, prompt, repo_path, base_branch, test_cmd,
                    priority, status, allow_free_models, auto_merge,
                    run_after, max_retries, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    clean_title,
                    clean_prompt,
                    clean_repo,
                    base_branch.strip(),
                    test_cmd.strip(),
                    prio,
                    int(bool(allow_free_models)),
                    int(bool(auto_merge)),
                    run_after_ts,
                    max(0, int(max_retries)),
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
        return self._row_to_task(row)  # type: ignore[return-value]

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        return self._row_to_task(row)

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

    def claim_next_task(self, now: float | None = None) -> dict[str, Any] | None:
        """Atomically claim the highest-priority runnable QUEUED/WAITING_QUOTA task."""
        ts = self._clock() if now is None else float(now)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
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
                LIMIT 1
                """,
                (ts, ts),
            ).fetchone()
            if row is None:
                return None
            task_id = str(row["task_id"])
            started = row["started_at"] if row["started_at"] is not None else ts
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
        """Reset any tasks left in RUNNING after a crash back to QUEUED."""
        now = self._clock()
        recovered: list[str] = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT task_id FROM tasks WHERE status = 'RUNNING'"
            ).fetchall()
            for row in rows:
                tid = str(row["task_id"])
                recovered.append(tid)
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
