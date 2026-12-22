"""Tests for MeshDB, priority claiming, failover, cooldowns, and auto-resume."""

from __future__ import annotations

from pathlib import Path

from slim_mesh.config import MeshConfig, ModelSpec, OpenCodeConfig
from slim_mesh.db import MeshDB
from slim_mesh.scheduler import MeshScheduler
from slim_mesh.workers import RunResult
from tests.conftest import FakeCall, FakeClock, FakeWorkerAdapter


def _write_result(call: FakeCall) -> RunResult:
    (call.worktree_path / "hello.txt").write_text("updated\n", encoding="utf-8")
    return RunResult(
        status="ok", output="wrote change", model=call.model, worker="opencode"
    )


def test_priority_order_and_run_after(mesh_db: MeshDB, fake_clock: FakeClock) -> None:
    mesh_db.add_task(title="low", prompt="p", repo_path="r", priority="low")
    high = mesh_db.add_task(title="high", prompt="p", repo_path="r", priority="high")
    future = mesh_db.add_task(
        title="future",
        prompt="p",
        repo_path="r",
        priority="high",
        run_after=fake_clock.now + 600,
    )

    first = mesh_db.claim_next_task()
    assert first is not None and first["task_id"] == high["task_id"]
    second = mesh_db.claim_next_task()
    assert second is not None and second["title"] == "low"
    assert mesh_db.claim_next_task() is None

    fake_clock.advance(601)
    third = mesh_db.claim_next_task()
    assert third is not None and third["task_id"] == future["task_id"]


def test_failover_model_a_to_model_b_same_cycle(
    mesh_db: MeshDB,
    mesh_config: MeshConfig,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    task = mesh_db.add_task(
        title="Failover test", prompt="edit file", repo_path=str(git_repo)
    )

    def _script(call: FakeCall) -> RunResult:
        if call.model == "opencode/model-a":
            return RunResult(
                status="quota_exceeded",
                error="429 Free usage exceeded",
                model=call.model,
                worker="opencode",
            )
        return _write_result(call)

    adapter = FakeWorkerAdapter(on_run=_script)
    sched = MeshScheduler(
        db=mesh_db, config=mesh_config, adapters=[adapter], clock=fake_clock
    )
    outcome = sched.run_once()

    assert outcome["status"] == "REVIEW"
    assert outcome["model"] == "opencode/model-b"
    assert [c.model for c in adapter.calls] == ["opencode/model-a", "opencode/model-b"]

    stored = mesh_db.get_task(task["task_id"])
    assert stored is not None and stored["has_changes"] is True
    cds = mesh_db.list_cooldowns()
    assert (
        len(cds) == 1
        and cds[0]["model"] == "opencode/model-a"
        and cds[0]["active"] is True
    )


def test_all_models_429_parks_and_auto_resumes_after_cooldown(
    mesh_db: MeshDB,
    mesh_config: MeshConfig,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    task = mesh_db.add_task(title="Resume test", prompt="edit", repo_path=str(git_repo))
    fail_all = True

    def _script(call: FakeCall) -> RunResult:
        if fail_all:
            return RunResult(
                status="quota_exceeded",
                error="429 rate limit exceeded",
                model=call.model,
                worker="opencode",
            )
        return _write_result(call)

    adapter = FakeWorkerAdapter(on_run=_script)
    sched = MeshScheduler(
        db=mesh_db, config=mesh_config, adapters=[adapter], clock=fake_clock
    )

    first = sched.run_once()
    assert first["status"] == "WAITING_QUOTA"
    expected_until = fake_clock.now + mesh_config.scheduler.cooldown_base_seconds
    assert first["next_retry_at"] == expected_until

    # Before cooldown expires, scheduler does not claim or call worker.
    assert sched.run_once()["status"] == "idle"
    assert len(adapter.calls) == 2

    # Advance past cooldown: task automatically resumes and completes.
    fail_all = False
    fake_clock.advance(mesh_config.scheduler.cooldown_base_seconds + 1)
    second = sched.run_once()
    assert second["status"] == "REVIEW"
    assert second["task_id"] == task["task_id"]
    assert [c for c in mesh_db.list_cooldowns() if c["active"]] == []


def test_exponential_backoff_and_clear_on_success(
    mesh_db: MeshDB, fake_clock: FakeClock
) -> None:
    u1 = mesh_db.record_model_cooldown(
        worker="opencode", model="m1", base_seconds=300, max_seconds=3600, error="429"
    )
    assert u1 == fake_clock.now + 300
    u2 = mesh_db.record_model_cooldown(
        worker="opencode", model="m1", base_seconds=300, max_seconds=3600, error="429"
    )
    assert u2 == fake_clock.now + 900
    u3 = mesh_db.record_model_cooldown(
        worker="opencode",
        model="m1",
        base_seconds=300,
        max_seconds=3600,
        error="429",
        retry_after_seconds=45,
    )
    assert u3 == fake_clock.now + 45
    assert mesh_db.clear_model_cooldown(worker="opencode", model="m1") == 1


def test_allow_free_models_false_without_paid_fails_clearly(
    mesh_db: MeshDB,
    mesh_config: MeshConfig,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    task = mesh_db.add_task(
        title="Private task",
        prompt="secret edit",
        repo_path=str(git_repo),
        allow_free_models=False,
    )
    sched = MeshScheduler(
        db=mesh_db, config=mesh_config, adapters=[FakeWorkerAdapter()], clock=fake_clock
    )
    out = sched.run_once()
    assert out["status"] == "FAILED"
    stored = mesh_db.get_task(task["task_id"])
    assert stored is not None and "no paid models" in stored["last_error"]


def test_allow_free_models_false_uses_paid_model(
    mesh_db: MeshDB,
    tmp_path: Path,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    cfg = MeshConfig(
        db_path=tmp_path / "paid.db",
        opencode=OpenCodeConfig(
            models=(
                ModelSpec(id="opencode/free-m", free=True),
                ModelSpec(id="anthropic/paid-m", free=False),
            )
        ),
    )
    mesh_db.add_task(
        title="Paid only",
        prompt="private",
        repo_path=str(git_repo),
        allow_free_models=False,
    )
    adapter = FakeWorkerAdapter(on_run=_write_result)
    sched = MeshScheduler(db=mesh_db, config=cfg, adapters=[adapter], clock=fake_clock)
    out = sched.run_once()
    assert out["status"] == "REVIEW"
    assert [c.model for c in adapter.calls] == ["anthropic/paid-m"]


def test_non_quota_error_retries_then_fails_and_orphan_recovery(
    mesh_db: MeshDB,
    mesh_config: MeshConfig,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    task = mesh_db.add_task(
        title="Broken task",
        prompt="fail",
        repo_path=str(git_repo),
        max_retries=1,
    )
    adapter = FakeWorkerAdapter(
        on_run=lambda call: RunResult(
            status="error", error="boom", model=call.model, worker="opencode"
        )
    )
    sched = MeshScheduler(
        db=mesh_db, config=mesh_config, adapters=[adapter], clock=fake_clock
    )

    assert sched.run_once()["status"] == "QUEUED"
    assert sched.run_once()["status"] == "FAILED"
    assert mesh_db.get_task(task["task_id"])["retry_count"] == 2  # type: ignore[index]

    # Simulate crash leaving a task stuck in RUNNING.
    t2 = mesh_db.add_task(title="Orphan", prompt="p", repo_path=str(git_repo))
    mesh_db.update_task(t2["task_id"], status="RUNNING")
    recovered = sched.start_recovery()
    assert t2["task_id"] in recovered
    assert mesh_db.get_task(t2["task_id"])["status"] == "QUEUED"  # type: ignore[index]


def test_fts5_lessons_search(mesh_db: MeshDB) -> None:
    mesh_db.save_lesson(
        "t_1", "Fix retry backoff", "Adjusted exponential delay", "opencode"
    )
    hits = mesh_db.search_lessons("backoff")
    assert len(hits) == 1 and hits[0]["task_id"] == "t_1"
    # Special characters must not break FTS5 MATCH syntax.
    assert mesh_db.search_lessons('backoff "unclosed: (query)*') == hits


def test_timeout_rotates_model_with_handoff_context(
    mesh_db: MeshDB,
    mesh_config: MeshConfig,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    task = mesh_db.add_task(
        title="Timeout handoff", prompt="finish edit", repo_path=str(git_repo)
    )

    def _script(call: FakeCall) -> RunResult:
        if call.model == "opencode/model-a":
            (call.worktree_path / "partial.txt").write_text("wip\n", encoding="utf-8")
            return RunResult(
                status="error",
                error="OpenCode timed out after 30s",
                timed_out=True,
                model=call.model,
                worker="opencode",
            )
        assert "Continuation Handoff" in call.prompt
        assert "partial.txt" in call.prompt
        return _write_result(call)

    adapter = FakeWorkerAdapter(on_run=_script)
    sched = MeshScheduler(
        db=mesh_db, config=mesh_config, adapters=[adapter], clock=fake_clock
    )
    out = sched.run_once()
    assert out["status"] == "REVIEW"
    assert out["model"] == "opencode/model-b"
    assert [c.model for c in adapter.calls] == ["opencode/model-a", "opencode/model-b"]
    # Handoff context is cleared after task succeeds.
    assert mesh_db.get_task(task["task_id"])["handoff_context"] == ""  # type: ignore[index]


def test_all_models_timed_out_respects_max_retries(
    mesh_db: MeshDB,
    mesh_config: MeshConfig,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    mesh_db.add_task(
        title="All timeout", prompt="hang", repo_path=str(git_repo), max_retries=0
    )
    adapter = FakeWorkerAdapter(
        on_run=lambda call: RunResult(
            status="error",
            error="OpenCode timed out after 30s",
            timed_out=True,
            model=call.model,
            worker="opencode",
        )
    )
    sched = MeshScheduler(
        db=mesh_db, config=mesh_config, adapters=[adapter], clock=fake_clock
    )
    out = sched.run_once()
    assert out["status"] == "FAILED"
    assert [c.model for c in adapter.calls] == ["opencode/model-a", "opencode/model-b"]


def test_containment_violation_fails_when_main_repo_modified(
    mesh_db: MeshDB,
    mesh_config: MeshConfig,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    task = mesh_db.add_task(
        title="Escape attempt", prompt="sneaky", repo_path=str(git_repo)
    )

    def _escape(call: FakeCall) -> RunResult:
        (git_repo / "hello.txt").write_text("corrupted main\n", encoding="utf-8")
        return RunResult(
            status="ok", output="done", model=call.model, worker="opencode"
        )

    adapter = FakeWorkerAdapter(on_run=_escape)
    sched = MeshScheduler(
        db=mesh_db, config=mesh_config, adapters=[adapter], clock=fake_clock
    )
    out = sched.run_once()
    assert out["status"] == "FAILED"
    assert "Containment violation" in out["error"]
    events = mesh_db.list_events(task["task_id"])
    assert any(ev["stage"] == "CONTAINMENT_VIOLATION" for ev in events)


def test_db_migration_adds_handoff_context_column(tmp_path: Path) -> None:
    import sqlite3

    db_file = tmp_path / "legacy.db"
    con = sqlite3.connect(str(db_file))
    con.execute(
        """
        CREATE TABLE tasks (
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
            last_error TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            started_at REAL,
            finished_at REAL
        )
        """
    )
    con.commit()
    con.close()

    migrated = MeshDB(db_file)
    t = migrated.add_task(title="After migration", prompt="p", repo_path="r")
    assert t["handoff_context"] == ""
