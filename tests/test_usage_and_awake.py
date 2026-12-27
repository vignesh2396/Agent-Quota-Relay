"""Tests for proactive quota polling, reserves, sandbox flags, checkpoints, and awake guard."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from slim_mesh.awake import keep_awake
from slim_mesh.config import AntigravityConfig, MeshConfig, ModelSpec, SchedulerConfig
from slim_mesh.db import MeshDB
from slim_mesh.scheduler import MeshScheduler
from slim_mesh.usage import (
    QuotaCache,
    UsageSnapshot,
    parse_agy_usage_json,
    run_stop_hook,
)
from slim_mesh.workers import AntigravityAdapter, RunResult, WorkerAdapter
from slim_mesh.worktree import (
    checkpoint_worktree_changes,
    read_worktree_notes,
    write_worktree_notes,
)

LIVE_AGY_SAMPLE = json.dumps(
    {
        "conversation_id": "",
        "status": "SUCCESS",
        "command": {
            "name": "usage",
            "data": {
                "groups": [
                    {
                        "name": "Gemini Models",
                        "description": "Models within this group: Gemini Helium, Gemini Hydrogen",
                        "buckets": [
                            {
                                "id": "gemini-weekly",
                                "window": "weekly",
                                "remaining_fraction": 0.7935,
                                "reset_time": "2026-12-28T02:41:33Z",
                            },
                            {
                                "id": "gemini-5h",
                                "window": "5h",
                                "remaining_fraction": 0.04,
                                "reset_time": "2026-12-26T18:33:31Z",
                            },
                        ],
                    }
                ]
            },
        },
    }
)


def test_parse_agy_usage_json_and_reserve_thresholds() -> None:
    now = 1798300000.0  # 2026-12-26T15:46:40Z (before 18:33:31Z reset)
    snap = parse_agy_usage_json(LIVE_AGY_SAMPLE, now=now)
    assert snap is not None
    assert round(snap.weekly_pct or 0.0, 2) == 79.35
    assert round(snap.five_hour_pct or 0.0, 2) == 4.0
    assert snap.five_hour_reset_at is not None and snap.five_hour_reset_at > now

    reserved, until, reason = snap.evaluate_reserve(
        reserve_percent=5.0, weekly_reserve_percent=5.0, now=now
    )
    assert reserved is True
    assert until == snap.five_hour_reset_at
    assert "5h quota" in reason

    not_reserved, _u, _r = snap.evaluate_reserve(
        reserve_percent=0.0, weekly_reserve_percent=5.0, now=now
    )
    assert not_reserved is False

    # After 5h reset expires, 4% stale value no longer blocks.
    after_reset = (snap.five_hour_reset_at or now) + 10.0
    expired_reserved, _u2, _r2 = snap.evaluate_reserve(
        reserve_percent=5.0, weekly_reserve_percent=5.0, now=after_reset
    )
    assert expired_reserved is False


def test_run_stop_hook_ok_stop_and_fail_safe(tmp_path: Path, allow_subprocess) -> None:
    allow_subprocess([sys.executable])
    script = tmp_path / "hook.py"
    script.write_text(
        "import json, sys\nprint(json.dumps({'stop': False}))\n", encoding="utf-8"
    )
    ok_snap = run_stop_hook("opencode", [sys.executable, str(script)], now=1000.0)
    assert ok_snap.blocked_until is None

    script.write_text(
        "import json\nprint(json.dumps({'stop': True, 'recheck_at': '2099-01-01T00:00:00Z'}))\n",
        encoding="utf-8",
    )
    stop_snap = run_stop_hook("opencode", [sys.executable, str(script)], now=1000.0)
    assert stop_snap.blocked_until is not None and stop_snap.blocked_until > 1000.0

    script.write_text("print('not json')\n", encoding="utf-8")
    bad_snap = run_stop_hook("opencode", [sys.executable, str(script)], now=1000.0)
    assert bad_snap.blocked_until == 1300.0
    assert "invalid JSON" in bad_snap.stop_reason


def test_quota_cache_never_blocks_and_preserves_last_good() -> None:
    snap = UsageSnapshot(
        worker="antigravity",
        five_hour_pct=60.0,
        weekly_pct=80.0,
        fetched_at=100.0,
        source="test",
    )
    cache = QuotaCache(clock=lambda: 100.0)
    cache.set_snapshot(snap)
    got = cache.get("antigravity", refresh_if_stale=False)
    assert got is not None and got.five_hour_pct == 60.0

    cache.register(
        "antigravity",
        lambda: UsageSnapshot(
            worker="antigravity", fetched_at=500.0, source="test", error="boom"
        ),
        ttl_seconds=10.0,
    )
    cache._run_refresh("antigravity", cache._probes["antigravity"][0])
    preserved = cache.get("antigravity", refresh_if_stale=False)
    assert preserved is not None
    assert preserved.five_hour_pct == 60.0
    assert preserved.error == "boom"


def test_antigravity_adapter_sandbox_flags(tmp_path: Path) -> None:
    captured: list[str] = []

    class DummyProc:
        stdout = None
        stderr = None

        def poll(self) -> int:
            return 0

    def fake_popen(cmd, **_kwargs):
        captured.extend(cmd)
        import io

        p = DummyProc()
        p.stdout = io.StringIO(
            json.dumps({"event": "result", "status": "SUCCESS", "response": "ok"})
            + "\n"
        )
        p.stderr = io.StringIO("")
        return p

    adapter = AntigravityAdapter(binary="agy", sandbox=True)
    with (
        patch.object(adapter, "resolve_binary", return_value="agy.exe"),
        patch("slim_mesh.workers.subprocess.Popen", side_effect=fake_popen),
    ):
        res = adapter.run_task("do work", "gemini-helium-high", tmp_path, 30)

    assert res.status == "ok"
    assert "--mode" in captured
    assert "accept-edits" in captured
    assert "--sandbox" in captured
    assert "--disable-slash-commands" in captured
    assert "--dangerously-skip-permissions" not in captured
    assert "[Safety boundaries]" in captured[captured.index("-p") + 1]


def test_checkpoint_and_notes_handoff_no_verify(git_repo: Path) -> None:
    # Install a failing pre-commit hook to confirm checkpoint bypasses it.
    hook = git_repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)

    notes_path = write_worktree_notes(git_repo, "Completed step 1\nRemaining: step 2")
    assert notes_path.is_file()
    assert "step 2" in read_worktree_notes(git_repo)

    (git_repo / "a.txt").write_text("wip\n", encoding="utf-8")
    ckpt = checkpoint_worktree_changes(git_repo, "t_123", "mid-turn save")
    assert ckpt.has_changes is True
    assert ckpt.commit_sha

    log = subprocess.run(
        ["git", "log", "-1", "--pretty=%s"],
        cwd=git_repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert log == "slim-mesh(wip:t_123): mid-turn save"
    # Excluded .slim_mesh/NOTES.md must not be committed.
    shown = subprocess.run(
        ["git", "show", "--name-only", "--format=", "HEAD"],
        cwd=git_repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert ".slim_mesh" not in shown


class _SimpleFakeAdapter(WorkerAdapter):
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[str] = []

    def is_available(self) -> tuple[bool, str]:
        return True, "fake"

    def run_task(self, prompt, model, worktree_path, timeout_seconds, on_log=None):
        self.calls.append(model)
        return RunResult(status="ok", output="done", model=model, worker=self.name)


def test_scheduler_parks_task_when_agy_below_reserve(
    tmp_path: Path, git_repo: Path
) -> None:
    now = 1000.0
    cache = QuotaCache(clock=lambda: now)
    cache.set_snapshot(
        UsageSnapshot(
            worker="antigravity",
            five_hour_pct=3.0,
            weekly_pct=80.0,
            five_hour_reset_at=now + 600.0,
            fetched_at=now,
            source="test",
        )
    )
    cfg = MeshConfig(
        db_path=tmp_path / "mesh.db",
        scheduler=SchedulerConfig(checkpoint_interval_seconds=0),
        antigravity=AntigravityConfig(
            enabled=True,
            reserve_percent=5.0,
            weekly_reserve_percent=5.0,
            models=(ModelSpec(id="gemini-helium-high", free=True),),
        ),
    )
    db = MeshDB(cfg.db_path, clock=lambda: now)
    fake = _SimpleFakeAdapter("antigravity")
    sched = MeshScheduler(
        db=db, config=cfg, adapters=[fake], clock=lambda: now, quota_cache=cache
    )
    task = db.add_task(title="t", prompt="p", repo_path=str(git_repo))
    res = sched.run_once()
    assert res["status"] == "WAITING_QUOTA"
    assert fake.calls == []
    updated = db.get_task(task["task_id"])
    assert updated is not None
    assert updated["next_retry_at"] == now + 600.0


def test_keep_awake_context_manager_toggles_flag() -> None:
    calls: list[int] = []
    with (
        patch("slim_mesh.awake.sys.platform", "win32"),
        patch(
            "slim_mesh.awake._set_execution_state",
            side_effect=lambda flags: calls.append(flags) or True,
        ),
        keep_awake(True) as active,
    ):
        assert active is True
    assert len(calls) == 2
    assert calls[1] == 0x80000000

    with keep_awake(False) as active:
        assert active is False
