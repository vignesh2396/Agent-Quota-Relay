"""Tests for idempotency keys, fenced cancellation, capabilities, and pre-first-byte failover."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from slim_mesh.cli import main as cli_main
from slim_mesh.config import MeshConfig
from slim_mesh.db import IdempotencyConflictError, MeshDB
from slim_mesh.scheduler import MeshScheduler
from slim_mesh.server import create_app
from slim_mesh.workers import OpenCodeAdapter, RunResult, WorkerAdapter
from tests.conftest import FakeCall, FakeClock, FakeWorkerAdapter


class _LegacyNoCancelAdapter(WorkerAdapter):
    """Custom adapter omitting cancel_event to verify backwards compatibility."""

    name = "legacy"

    def __init__(self, on_run: Callable[[str, str, Path], RunResult]) -> None:
        self._on_run = on_run
        self.calls: list[str] = []

    def is_available(self) -> tuple[bool, str]:
        return True, "legacy ok"

    def run_task(
        self,
        prompt: str,
        model: str,
        worktree_path: Path,
        timeout_seconds: int,
        on_log: Callable[[str], None] | None = None,
    ) -> RunResult:
        self.calls.append(model)
        return self._on_run(prompt, model, worktree_path)


def test_db_migration_adds_idempotency_and_cancel_columns(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy_v2.db"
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
            handoff_context TEXT NOT NULL DEFAULT '',
            parent_task_id TEXT NOT NULL DEFAULT '',
            task_kind TEXT NOT NULL DEFAULT 'single',
            depends_on_json TEXT NOT NULL DEFAULT '[]',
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
    # Re-opening confirms migrations and index creation are idempotent.
    migrated = MeshDB(db_file)
    task, reused = migrated.add_task_with_status(
        title="After v2 migration",
        prompt="do work",
        repo_path="r",
        idempotency_key="mig-key-1",
    )
    assert reused is False
    assert task["idempotency_key"] == "mig-key-1"
    assert len(task["request_fingerprint"]) == 64
    assert task["run_instance_id"] == ""
    assert task["turn_token"] == ""
    assert task["cancel_requested_at"] is None
    assert task["cancel_fence_state"] == ""


def test_db_idempotency_reuse_conflict_and_empty_key(mesh_db: MeshDB) -> None:
    t_empty_1 = mesh_db.add_task(title="Same", prompt="p", repo_path="r")
    t_empty_2 = mesh_db.add_task(title="Same", prompt="p", repo_path="r")
    assert t_empty_1["task_id"] != t_empty_2["task_id"]

    t1, reused1 = mesh_db.add_task_with_status(
        title="Dedup",
        prompt="exact prompt",
        repo_path="r",
        priority="high",
        idempotency_key="idem-123",
    )
    assert reused1 is False
    events_before = mesh_db.list_events(t1["task_id"])

    t2, reused2 = mesh_db.add_task_with_status(
        title="Dedup",
        prompt="exact prompt",
        repo_path="r",
        priority="high",
        idempotency_key="idem-123",
    )
    assert reused2 is True
    assert t2["task_id"] == t1["task_id"]
    assert len(mesh_db.list_events(t1["task_id"])) == len(events_before)

    with pytest.raises(IdempotencyConflictError):
        mesh_db.add_task_with_status(
            title="Dedup",
            prompt="DIFFERENT prompt",
            repo_path="r",
            priority="high",
            idempotency_key="idem-123",
        )


def test_db_request_cancel_outcomes_and_fence_preservation(mesh_db: MeshDB) -> None:
    assert mesh_db.request_cancel("t_missing") == {"outcome": "not_found"}

    queued = mesh_db.add_task(title="Q", prompt="p", repo_path="r")
    stale = mesh_db.request_cancel(queued["task_id"], instance_id="inst_old")
    assert stale["outcome"] == "skipped"
    assert stale["reason"] == "stale_target"
    assert stale["task"]["status"] == "QUEUED"

    cancelled = mesh_db.request_cancel(queued["task_id"])
    assert cancelled["outcome"] == "cancelled"
    assert cancelled["task"]["status"] == "CANCELLED"

    skipped = mesh_db.request_cancel(queued["task_id"])
    assert skipped["outcome"] == "skipped"

    running = mesh_db.add_task(title="R", prompt="p", repo_path="r")
    mesh_db.claim_next_task()
    mesh_db.set_attempt_identity(running["task_id"], "inst_1", "turn_1")

    wrong_tok = mesh_db.request_cancel(
        running["task_id"], instance_id="inst_1", turn_token="turn_wrong"
    )
    assert wrong_tok["outcome"] == "skipped"
    assert wrong_tok["reason"] == "stale_target"

    fenced = mesh_db.request_cancel(
        running["task_id"], instance_id="inst_1", turn_token="turn_1"
    )
    assert fenced["outcome"] == "fenced"
    assert fenced["task"]["cancel_fence_state"] == "fenced"
    assert fenced["task"]["cancel_requested_at"] is not None

    # Persisting a new identity must not silently wipe an active fence.
    still_fenced = mesh_db.set_attempt_identity(running["task_id"], "inst_2", "turn_2")
    assert still_fenced is not None
    assert still_fenced["cancel_fence_state"] == "fenced"

    resolved = mesh_db.resolve_cancel_fence(running["task_id"], "confirmed")
    assert resolved is not None and resolved["cancel_fence_state"] == "confirmed"


def test_recover_orphaned_running_tasks_finalizes_fenced_cancel(
    mesh_db: MeshDB,
) -> None:
    fenced_task = mesh_db.add_task(title="Fenced", prompt="p", repo_path="r")
    unfenced_task = mesh_db.add_task(title="Unfenced", prompt="p", repo_path="r")
    mesh_db.update_task(fenced_task["task_id"], status="RUNNING")
    mesh_db.update_task(unfenced_task["task_id"], status="RUNNING")
    fenced = mesh_db.request_cancel(fenced_task["task_id"])
    assert fenced["outcome"] == "fenced"

    recovered = mesh_db.recover_orphaned_running_tasks()
    assert fenced_task["task_id"] in recovered
    assert unfenced_task["task_id"] in recovered

    fenced_after = mesh_db.get_task(fenced_task["task_id"])
    assert fenced_after is not None
    assert fenced_after["status"] == "CANCELLED"
    assert fenced_after["cancel_fence_state"] == "confirmed"
    assert fenced_after["next_retry_at"] is None
    assert fenced_after["finished_at"] is not None
    assert any(
        ev["stage"] == "CANCELLED" for ev in mesh_db.list_events(fenced_task["task_id"])
    )

    unfenced_after = mesh_db.get_task(unfenced_task["task_id"])
    assert unfenced_after is not None
    assert unfenced_after["status"] == "QUEUED"
    assert unfenced_after["cancel_fence_state"] == ""


def test_api_idempotency_and_cancel_contract(
    mesh_config: MeshConfig,
    mesh_db: MeshDB,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    sched = MeshScheduler(
        db=mesh_db,
        config=mesh_config,
        adapters=[FakeWorkerAdapter()],
        clock=fake_clock,
    )
    app = create_app(
        config=mesh_config, db=mesh_db, scheduler=sched, start_scheduler=False
    )
    client = TestClient(app)

    payload = {
        "title": "Idem API",
        "prompt": "do task once",
        "repo_path": str(git_repo),
        "idempotency_key": "api-key-1",
    }
    r1 = client.post("/api/tasks", json=payload)
    assert r1.status_code == 201
    assert r1.json()["reused"] is False
    task_id = r1.json()["task_id"]

    r2 = client.post("/api/tasks", json=payload)
    assert r2.status_code == 200
    assert r2.json()["reused"] is True
    assert r2.json()["task_id"] == task_id

    r3 = client.post("/api/tasks", json={**payload, "prompt": "mutated prompt"})
    assert r3.status_code == 409

    assert client.post("/api/tasks/t_nope/cancel").status_code == 404

    # Empty POST body stays backwards compatible.
    c1 = client.post(f"/api/tasks/{task_id}/cancel")
    assert c1.status_code == 200
    assert c1.json()["outcome"] == "cancelled"
    assert c1.json()["task"]["status"] == "CANCELLED"

    c2 = client.post(f"/api/tasks/{task_id}/cancel", json={})
    assert c2.status_code == 200
    assert c2.json()["outcome"] == "skipped"


def test_cli_idempotency_get_and_fenced_cancel(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    db_file = tmp_path / "cli_idem.db"
    monkeypatch.setenv("SLIM_MESH_DB", str(db_file))

    rc1 = cli_main(
        [
            "add",
            "--title",
            "CLI idem",
            "--prompt",
            "hello",
            "--repo",
            str(tmp_path),
            "--idempotency-key",
            "cli-k1",
        ]
    )
    assert rc1 == 0
    first = json.loads(capsys.readouterr().out)
    assert first["reused"] is False

    rc2 = cli_main(
        [
            "add",
            "--title",
            "CLI idem",
            "--prompt",
            "hello",
            "--repo",
            str(tmp_path),
            "--idempotency-key",
            "cli-k1",
        ]
    )
    assert rc2 == 0
    second = json.loads(capsys.readouterr().out)
    assert second["reused"] is True
    assert second["task_id"] == first["task_id"]

    rc_conflict = cli_main(
        [
            "add",
            "--title",
            "CLI idem",
            "--prompt",
            "different",
            "--repo",
            str(tmp_path),
            "--idempotency-key",
            "cli-k1",
        ]
    )
    assert rc_conflict == 1
    assert "Conflict" in capsys.readouterr().err

    assert cli_main(["get", first["task_id"]]) == 0
    fetched = json.loads(capsys.readouterr().out)
    assert fetched["task_id"] == first["task_id"]

    assert cli_main(["get", "t_missing"]) == 1
    capsys.readouterr()

    assert cli_main(["cancel", "t_missing"]) == 1
    nf = json.loads(capsys.readouterr().out)
    assert nf == {"outcome": "not_found", "task": None}

    assert cli_main(["cancel", first["task_id"], "--instance-id", "inst_old"]) == 0
    stale = json.loads(capsys.readouterr().out)
    assert stale["outcome"] == "skipped"
    assert stale["reason"] == "stale_target"

    assert cli_main(["cancel", first["task_id"]]) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["outcome"] == "cancelled"
    assert done["task"]["status"] == "CANCELLED"


def test_pre_first_byte_quota_failover_skips_partial_handoff(
    mesh_db: MeshDB,
    mesh_config: MeshConfig,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    task = mesh_db.add_task(
        title="Pre-first-byte", prompt="edit", repo_path=str(git_repo)
    )
    seen_prompts: list[str] = []

    def _script(call: FakeCall) -> RunResult:
        seen_prompts.append(call.prompt)
        if call.model == "opencode/model-a":
            return RunResult(
                status="quota_exceeded",
                error="429 before output",
                first_byte_seen=False,
                model=call.model,
                worker="opencode",
            )
        (call.worktree_path / "hello.txt").write_text("clean retry\n", encoding="utf-8")
        return RunResult(
            status="ok",
            output="ok",
            first_byte_seen=True,
            model=call.model,
            worker="opencode",
        )

    sched = MeshScheduler(
        db=mesh_db,
        config=mesh_config,
        adapters=[FakeWorkerAdapter(on_run=_script)],
        clock=fake_clock,
    )
    out = sched.run_once()
    assert out["status"] == "REVIEW"
    assert "Continuation Handoff" not in seen_prompts[1]
    events = mesh_db.list_events(task["task_id"])
    assert any("Pre-first-byte failover" in ev["message"] for ev in events)

    # Diagnostic rotating log exists next to DB and records dispatch/failover.
    log_file = mesh_config.db_path.parent / "logs" / "slim_mesh.log"
    assert log_file.is_file()
    log_text = log_file.read_text(encoding="utf-8")
    assert "task.dispatch" in log_text
    assert "pre_first_byte=True" in log_text

    # Contrast: when first_byte_seen=True, handoff context IS attached.
    mesh_db.clear_model_cooldown()
    mesh_db.reset_model_rotation(
        [("opencode", "opencode/model-a"), ("opencode", "opencode/model-b")]
    )
    seen_prompts.clear()
    mesh_db.add_task(title="Mid-run quota", prompt="edit", repo_path=str(git_repo))

    def _mid_run(call: FakeCall) -> RunResult:
        seen_prompts.append(call.prompt)
        if call.model == "opencode/model-a":
            (call.worktree_path / "partial.txt").write_text("wip\n", encoding="utf-8")
            return RunResult(
                status="quota_exceeded",
                error="429 after output",
                first_byte_seen=True,
                model=call.model,
                worker="opencode",
            )
        (call.worktree_path / "hello.txt").write_text("resumed\n", encoding="utf-8")
        return RunResult(
            status="ok",
            output="ok",
            first_byte_seen=True,
            model=call.model,
            worker="opencode",
        )

    sched2 = MeshScheduler(
        db=mesh_db,
        config=mesh_config,
        adapters=[FakeWorkerAdapter(on_run=_mid_run)],
        clock=fake_clock,
    )
    assert sched2.run_once()["status"] == "REVIEW"
    assert "Continuation Handoff" in seen_prompts[1]
    assert "partial.txt" in seen_prompts[1]


def test_live_fenced_cancel_terminates_without_failover(
    mesh_db: MeshDB,
    mesh_config: MeshConfig,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    task = mesh_db.add_task(title="Cancel live", prompt="hang", repo_path=str(git_repo))
    started = threading.Event()
    saw_cancel = threading.Event()

    class _CancellableAdapter(WorkerAdapter):
        name = "opencode"

        def __init__(self) -> None:
            self.calls: list[str] = []

        def is_available(self) -> tuple[bool, str]:
            return True, "ok"

        def run_task(
            self,
            prompt: str,
            model: str,
            worktree_path: Path,
            timeout_seconds: int,
            on_log: Callable[[str], None] | None = None,
            cancel_event: threading.Event | None = None,
        ) -> RunResult:
            self.calls.append(model)
            started.set()
            assert cancel_event is not None
            if cancel_event.wait(timeout=5.0):
                saw_cancel.set()
                return RunResult(
                    status="error",
                    error="Cancelled by request",
                    cancelled=True,
                    model=model,
                    worker=self.name,
                )
            return RunResult(status="ok", model=model, worker=self.name)

    adapter = _CancellableAdapter()
    sched = MeshScheduler(
        db=mesh_db, config=mesh_config, adapters=[adapter], clock=fake_clock
    )
    result_holder: list[dict[str, object]] = []
    worker = threading.Thread(target=lambda: result_holder.append(sched.run_once()))
    worker.start()
    try:
        assert started.wait(timeout=5.0)
        live_row = mesh_db.get_task(task["task_id"])
        assert live_row is not None
        inst = live_row["run_instance_id"]
        turn = live_row["turn_token"]
        assert inst.startswith("inst_") and turn.startswith("turn_")

        stale = sched.cancel_active_task(
            task["task_id"], instance_id="inst_wrong", turn_token=turn
        )
        assert stale["outcome"] == "skipped"
        assert stale["reason"] == "stale_target"
        assert not saw_cancel.is_set()

        fenced = sched.cancel_active_task(
            task["task_id"], instance_id=inst, turn_token=turn
        )
        assert fenced["outcome"] == "fenced"
        assert saw_cancel.wait(timeout=5.0)
    finally:
        worker.join(timeout=5.0)

    assert result_holder[0]["status"] == "CANCELLED"
    assert adapter.calls == ["opencode/model-a"]
    final = mesh_db.get_task(task["task_id"])
    assert final is not None
    assert final["status"] == "CANCELLED"
    assert final["cancel_fence_state"] == "confirmed"
    specs = [("opencode", m.id, m.free) for m in mesh_config.opencode.models]
    stats = {s["model"]: s for s in mesh_db.list_models_with_stats(specs)}
    assert stats["opencode/model-a"]["attempts"] == 0


def test_legacy_adapter_without_cancel_event_honors_fenced_exit(
    mesh_db: MeshDB,
    mesh_config: MeshConfig,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    task = mesh_db.add_task(
        title="Legacy fenced", prompt="run", repo_path=str(git_repo)
    )
    started = threading.Event()
    release = threading.Event()

    def _run(_prompt: str, model: str, _wt: Path) -> RunResult:
        started.set()
        release.wait(timeout=5.0)
        return RunResult(
            status="quota_exceeded", error="429", model=model, worker="legacy"
        )

    adapter = _LegacyNoCancelAdapter(on_run=_run)
    sched = MeshScheduler(
        db=mesh_db, config=mesh_config, adapters=[adapter], clock=fake_clock
    )
    result_holder: list[dict[str, object]] = []
    worker = threading.Thread(target=lambda: result_holder.append(sched.run_once()))
    worker.start()
    try:
        assert started.wait(timeout=5.0)
        res = sched.cancel_active_task(task["task_id"])
        assert res["outcome"] == "fenced"
        release.set()
    finally:
        worker.join(timeout=5.0)

    # Fenced exit must NOT fail over to model-b or mark model-a failed.
    assert result_holder[0]["status"] == "CANCELLED"
    assert adapter.calls == ["opencode/model-a"]
    final = mesh_db.get_task(task["task_id"])
    assert final is not None
    assert final["status"] == "CANCELLED"
    assert final["cancel_fence_state"] == "confirmed"


def test_opencode_adapter_cancel_event_and_first_byte_tracking(
    tmp_path: Path, monkeypatch, allow_subprocess
) -> None:
    allow_subprocess([sys.executable])
    script = tmp_path / "cancel_opencode.py"
    script.write_text(
        "import json, sys, time\n"
        "mode = sys.argv[-1]\n"
        "if mode == 'silent_hang':\n"
        "    time.sleep(30)\n"
        "elif mode == 'noisy_hang':\n"
        "    print(json.dumps({'type': 'text', 'part': {'text': 'started'}}), flush=True)\n"
        "    time.sleep(30)\n",
        encoding="utf-8",
    )

    class _FakeSubprocAdapter(OpenCodeAdapter):
        def resolve_binary(self) -> str | None:
            return sys.executable

    orig_popen = subprocess.Popen

    def _patched_popen(cmd, **kwargs):
        return orig_popen([cmd[0], str(script), *cmd[1:]], **kwargs)

    monkeypatch.setattr("slim_mesh.workers.subprocess.Popen", _patched_popen)
    adapter = _FakeSubprocAdapter(binary="opencode")
    assert adapter.capabilities.supports_cancel is True

    pre_set = threading.Event()
    pre_set.set()
    pre_res = adapter.run_task(
        "silent_hang", "opencode/model-a", tmp_path, 15, cancel_event=pre_set
    )
    assert pre_res.cancelled is True
    assert pre_res.first_byte_seen is False

    ev1 = threading.Event()
    timer1 = threading.Timer(0.3, ev1.set)
    timer1.start()
    t0 = time.monotonic()
    try:
        res1 = adapter.run_task(
            "silent_hang", "opencode/model-a", tmp_path, 15, cancel_event=ev1
        )
    finally:
        timer1.cancel()
    assert res1.cancelled is True
    assert res1.first_byte_seen is False
    assert (time.monotonic() - t0) < 5.0

    logs: list[str] = []
    ev2 = threading.Event()
    got_line = threading.Event()

    def _on_log(line: str) -> None:
        logs.append(line)
        got_line.set()
        ev2.set()

    res2 = adapter.run_task(
        "noisy_hang",
        "opencode/model-a",
        tmp_path,
        15,
        on_log=_on_log,
        cancel_event=ev2,
    )
    assert got_line.is_set()
    assert res2.cancelled is True
    assert res2.first_byte_seen is True
