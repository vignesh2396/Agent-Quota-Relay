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
    assert t["parent_task_id"] == ""
    assert t["task_kind"] == "single"
    assert t["depends_on"] == []


def test_demote_to_back_rotation_persists_after_cooldown_expires(
    tmp_path: Path,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    cfg = MeshConfig(
        db_path=tmp_path / "rot.db",
        opencode=OpenCodeConfig(
            models=(
                ModelSpec(id="opencode/m1", free=True),
                ModelSpec(id="opencode/m2", free=True),
                ModelSpec(id="opencode/m3", free=True),
            )
        ),
    )
    db = MeshDB(cfg.db_path, clock=fake_clock)
    db.add_task(title="Task 1", prompt="edit", repo_path=str(git_repo))

    def _script(call: FakeCall) -> RunResult:
        if call.model in ("opencode/m1", "opencode/m2"):
            return RunResult(
                status="quota_exceeded",
                error="429 limit",
                model=call.model,
                worker="opencode",
            )
        return _write_result(call)

    adapter = FakeWorkerAdapter(on_run=_script)
    sched = MeshScheduler(db=db, config=cfg, adapters=[adapter], clock=fake_clock)
    out1 = sched.run_once()
    assert out1["status"] == "REVIEW"
    assert out1["model"] == "opencode/m3"
    assert [c.model for c in adapter.calls] == [
        "opencode/m1",
        "opencode/m2",
        "opencode/m3",
    ]

    # Advance well past cooldown expiry: m1 and m2 MUST remain at the back!
    fake_clock.advance(7200)
    db.add_task(title="Task 2", prompt="edit again", repo_path=str(git_repo))
    adapter.calls.clear()
    out2 = sched.run_once()
    assert out2["status"] == "REVIEW"
    assert out2["model"] == "opencode/m3"
    assert [c.model for c in adapter.calls] == ["opencode/m3"]

    specs = [("opencode", m.id, m.free) for m in cfg.opencode.models]
    stats = {
        s["model"]: s for s in db.list_models_with_stats(specs, now=fake_clock.now)
    }
    assert stats["opencode/m1"]["attempts"] == 1
    assert stats["opencode/m1"]["quota_failures"] == 1
    assert stats["opencode/m3"]["successes"] == 2
    assert stats["opencode/m3"]["tasks_completed"] == 2
    assert stats["opencode/m3"]["success_rate"] == 100.0
    assert stats["opencode/m3"]["queue_order"] < stats["opencode/m1"]["queue_order"]


def test_model_disable_toggle_and_rotation_reset(
    tmp_path: Path,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    cfg = MeshConfig(
        db_path=tmp_path / "dis.db",
        opencode=OpenCodeConfig(
            models=(
                ModelSpec(id="opencode/m1", free=True),
                ModelSpec(id="opencode/m2", free=True),
            )
        ),
    )
    db = MeshDB(cfg.db_path, clock=fake_clock)
    db.set_model_disabled(worker="opencode", model="opencode/m1", disabled=True)
    db.add_task(title="Skip disabled", prompt="edit", repo_path=str(git_repo))

    adapter = FakeWorkerAdapter(on_run=_write_result)
    sched = MeshScheduler(db=db, config=cfg, adapters=[adapter], clock=fake_clock)
    out = sched.run_once()
    assert out["status"] == "REVIEW"
    assert [c.model for c in adapter.calls] == ["opencode/m2"]

    db.reset_model_rotation(
        [("opencode", "opencode/m1"), ("opencode", "opencode/m2")],
        clear_disabled=True,
    )
    db.add_task(title="After reset", prompt="edit", repo_path=str(git_repo))
    adapter.calls.clear()
    out2 = sched.run_once()
    assert out2["status"] == "REVIEW"
    assert [c.model for c in adapter.calls] == ["opencode/m1"]


def test_split_task_parallel_distinct_models_and_auto_combine(
    tmp_path: Path,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    import threading
    import time

    from slim_mesh.config import SchedulerConfig

    cfg = MeshConfig(
        db_path=tmp_path / "par.db",
        scheduler=SchedulerConfig(poll_seconds=0.05, max_concurrency=2),
        opencode=OpenCodeConfig(
            models=(
                ModelSpec(id="opencode/m1", free=True),
                ModelSpec(id="opencode/m2", free=True),
                ModelSpec(id="opencode/m3", free=True),
            )
        ),
    )
    db = MeshDB(cfg.db_path, clock=fake_clock)
    split = db.add_split_task(
        title="Add two files",
        prompt="Create part1.txt and part2.txt",
        repo_path=str(git_repo),
        subtasks=[
            {"title": "Part 1", "prompt": "Write part1.txt"},
            {"title": "Part 2", "prompt": "Write part2.txt"},
        ],
    )
    barrier = threading.Barrier(2, timeout=5.0)
    used_models: list[str] = []
    lock = threading.Lock()

    def _parallel_worker(call: FakeCall) -> RunResult:
        with lock:
            used_models.append(call.model)
        # Proves both subtasks execute simultaneously on separate threads.
        barrier.wait()
        fname = "part1.txt" if "part1" in call.prompt else "part2.txt"
        (call.worktree_path / fname).write_text(f"by {call.model}\n", encoding="utf-8")
        return RunResult(
            status="ok", output="done", model=call.model, worker="opencode"
        )

    adapter = FakeWorkerAdapter(on_run=_parallel_worker)
    sched = MeshScheduler(db=db, config=cfg, adapters=[adapter], clock=fake_clock)
    stop = threading.Event()
    worker_thread = threading.Thread(
        target=sched.run_forever, args=(stop,), daemon=True
    )
    worker_thread.start()
    try:
        combine_id = split["combine_task"]["task_id"]
        deadline = time.monotonic() + 10.0
        combine = None
        while time.monotonic() < deadline:
            combine = db.get_task(combine_id)
            if combine and combine["status"] in ("REVIEW", "FAILED"):
                break
            time.sleep(0.05)
    finally:
        stop.set()
        sched.wake()
        worker_thread.join(timeout=5.0)

    assert len(set(used_models)) == 2
    assert combine is not None and combine["status"] == "REVIEW"
    assert combine["has_changes"] is True
    # Clean combine uses git merge directly without invoking an extra model call.
    assert len(adapter.calls) == 2
    wt_dir = Path(combine["worktree_path"])
    assert (wt_dir / "part1.txt").is_file()
    assert (wt_dir / "part2.txt").is_file()


def test_combine_task_fails_when_subtask_fails(
    mesh_db: MeshDB,
    mesh_config: MeshConfig,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    split = mesh_db.add_split_task(
        title="Fail dep",
        prompt="Goal",
        repo_path=str(git_repo),
        subtasks=[
            {"title": "S1", "prompt": "p1"},
            {"title": "S2", "prompt": "p2"},
        ],
    )
    sub1_id = split["subtasks"][0]["task_id"]
    combine_id = split["combine_task"]["task_id"]
    mesh_db.update_task(sub1_id, status="FAILED", last_error="boom")
    assert mesh_db.claim_next_task(now=fake_clock.now) is not None  # claims sub2
    combine = mesh_db.get_task(combine_id)
    assert combine is not None and combine["status"] == "FAILED"
    assert "Blocked by failed/cancelled" in combine["last_error"]


def test_combine_task_invokes_model_on_merge_conflict(
    mesh_db: MeshDB,
    mesh_config: MeshConfig,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    split = mesh_db.add_split_task(
        title="Conflicting edits",
        prompt="Merge both updates into hello.txt",
        repo_path=str(git_repo),
        subtasks=[
            {"title": "S1", "prompt": "Edit hello line A"},
            {"title": "S2", "prompt": "Edit hello line B"},
        ],
    )

    def _script(call: FakeCall) -> RunResult:
        if "Combine subtask outputs" in call.prompt:
            (call.worktree_path / "hello.txt").write_text(
                "line A + line B\n", encoding="utf-8"
            )
        elif "line A" in call.prompt:
            (call.worktree_path / "hello.txt").write_text("line A\n", encoding="utf-8")
        else:
            (call.worktree_path / "hello.txt").write_text("line B\n", encoding="utf-8")
        return RunResult(status="ok", output="ok", model=call.model, worker="opencode")

    adapter = FakeWorkerAdapter(on_run=_script)
    sched = MeshScheduler(
        db=mesh_db, config=mesh_config, adapters=[adapter], clock=fake_clock
    )
    assert sched.run_once()["status"] == "REVIEW"
    assert sched.run_once()["status"] == "REVIEW"
    out_c = sched.run_once()
    assert out_c["task_id"] == split["combine_task"]["task_id"]
    assert out_c["status"] == "REVIEW"
    combine = mesh_db.get_task(split["combine_task"]["task_id"])
    assert combine is not None
    assert (Path(combine["worktree_path"]) / "hello.txt").read_text(
        encoding="utf-8"
    ) == "line A + line B\n"


def test_plan_subtasks_parses_opencode_jsonl_and_rotates_on_429(
    mesh_db: MeshDB,
    mesh_config: MeshConfig,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    import json

    def _planner(call: FakeCall) -> RunResult:
        if call.model == "opencode/model-a":
            return RunResult(
                status="quota_exceeded",
                error="429",
                model=call.model,
                worker="opencode",
            )
        txt = (
            "```json\n"
            + json.dumps(
                [
                    {"title": "Backend helper", "prompt": "Add helper function"},
                    {"title": "Unit tests", "prompt": "Add pytest coverage"},
                ]
            )
            + "\n```"
        )
        jsonl = json.dumps({"type": "text", "part": {"text": txt}})
        return RunResult(status="ok", output=jsonl, model=call.model, worker="opencode")

    adapter = FakeWorkerAdapter(on_run=_planner)
    sched = MeshScheduler(
        db=mesh_db, config=mesh_config, adapters=[adapter], clock=fake_clock
    )
    plan = sched.plan_subtasks(
        title="Add helper", prompt="Build and test helper", repo_path=str(git_repo)
    )
    assert plan["model"] == "opencode/model-b"
    assert len(plan["subtasks"]) == 2
    assert plan["subtasks"][0]["title"] == "Backend helper"
    # Failed model-a was demoted behind model-b.
    specs = [("opencode", m.id, m.free) for m in mesh_config.opencode.models]
    ordered = mesh_db.list_models_with_stats(specs, now=fake_clock.now)
    assert ordered[0]["model"] == "opencode/model-b"
