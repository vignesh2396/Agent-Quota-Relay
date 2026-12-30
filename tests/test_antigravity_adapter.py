"""Tests for AntigravityAdapter, interleaved config rotation, and per-adapter isolation."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from slim_mesh.config import load_config, worker_model_specs
from slim_mesh.db import MeshDB
from slim_mesh.scheduler import MeshScheduler
from slim_mesh.server import create_app
from slim_mesh.workers import (
    AntigravityAdapter,
    RunResult,
    WorkerAdapter,
    discover_antigravity_binary,
    extract_antigravity_response,
    summarize_antigravity_line,
)


def test_discover_antigravity_binary(tmp_path: Path, monkeypatch) -> None:
    fake_exe = tmp_path / "agy.exe"
    fake_exe.write_bytes(b"x")
    assert discover_antigravity_binary(str(fake_exe)) == str(fake_exe)
    assert discover_antigravity_binary(str(tmp_path / "missing-agy.exe")) is None

    monkeypatch.setattr("slim_mesh.workers.shutil.which", lambda _name: None)
    monkeypatch.setattr("slim_mesh.workers.Path.home", lambda: tmp_path)
    win_dir = tmp_path / ".gemini" / "bin"
    win_dir.mkdir(parents=True)
    win_agy = win_dir / "agy.exe"
    win_agy.write_bytes(b"x")
    if sys.platform == "win32":
        assert discover_antigravity_binary("agy") == str(win_agy)
    else:
        assert discover_antigravity_binary("agy") is None

    monkeypatch.setattr("slim_mesh.workers.shutil.which", lambda _name: "/usr/bin/agy")
    assert discover_antigravity_binary("agy") == "/usr/bin/agy"


def test_summarize_antigravity_v16_stream_json_lines() -> None:
    init_line = json.dumps(
        {
            "event": "init",
            "conversation_id": "abc",
            "init": {"model": "gemini-helium-low", "cwd": "D:\\repo"},
        }
    )
    assert summarize_antigravity_line(init_line) == ("", False)

    user_line = json.dumps(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 0,
                "state": "DONE",
                "step_type": "user_input",
            },
        }
    )
    assert summarize_antigravity_line(user_line) == ("", False)

    delta_line = json.dumps(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 2,
                "state": "ACTIVE",
                "step_type": "agent_response",
                "text_delta": "ok",
            },
        }
    )
    assert summarize_antigravity_line(delta_line) == ("ok", False)

    tool_line = json.dumps(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 3,
                "state": "DONE",
                "step_type": "tool_call",
                "tool_name": "edit_file",
            },
        }
    )
    assert summarize_antigravity_line(tool_line) == ("[edit_file] DONE", False)

    result_ok = json.dumps(
        {
            "event": "result",
            "result": {"status": "SUCCESS", "response": "ok\n"},
        }
    )
    assert summarize_antigravity_line(result_ok) == ("[result] SUCCESS", False)

    result_err = json.dumps(
        {
            "event": "result",
            "result": {"status": "ERROR", "error": "429 quota exceeded retry after 60"},
        }
    )
    assert summarize_antigravity_line(result_err) == (
        "429 quota exceeded retry after 60",
        True,
    )

    top_err = json.dumps({"event": "error", "error": {"message": "rate limit hit"}})
    assert summarize_antigravity_line(top_err) == ("rate limit hit", True)

    assert summarize_antigravity_line("plain text stderr") == (
        "plain text stderr",
        False,
    )


def test_extract_antigravity_response_prefers_result_then_deltas() -> None:
    lines_with_result = [
        json.dumps(
            {
                "event": "step_update",
                "step_update": {"step_type": "agent_response", "text_delta": "he"},
            }
        ),
        json.dumps(
            {
                "event": "result",
                "result": {"status": "SUCCESS", "response": "hello\n"},
            }
        ),
    ]
    assert extract_antigravity_response(lines_with_result) == "hello"

    lines_deltas_only = [
        json.dumps(
            {
                "event": "step_update",
                "step_update": {"step_type": "agent_response", "text_delta": "hel"},
            }
        ),
        json.dumps(
            {
                "event": "step_update",
                "step_update": {"step_type": "agent_response", "text_delta": "lo"},
            }
        ),
    ]
    assert extract_antigravity_response(lines_deltas_only) == "hello"
    assert extract_antigravity_response(["raw fallback"]) == "raw fallback"


def test_antigravity_adapter_runs_streams_quota_and_cancel(
    tmp_path: Path, monkeypatch, allow_subprocess
) -> None:
    allow_subprocess([sys.executable])
    script = tmp_path / "fake_agy.py"
    script.write_text(
        "import json, sys, time\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        "print(json.dumps({'event': 'init', 'init': {'model': 'gemini-helium-high'}}), flush=True)\n"
        "if prompt == 'ok_task':\n"
        "    print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'state': 'ACTIVE', 'text_delta': 'done'}}), flush=True)\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'response': 'done\\n'}}), flush=True)\n"
        "elif prompt == 'quota_hang':\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'ERROR', 'error': '429 rate limit retry after 45'}}), flush=True)\n"
        "    time.sleep(30)\n"
        "elif prompt == 'prose_429':\n"
        "    print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'state': 'ACTIVE', 'text_delta': 'Handled HTTP 429 quota exceeded gracefully'}}), flush=True)\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'response': 'Handled HTTP 429 quota exceeded gracefully'}}), flush=True)\n"
        "elif prompt == 'stall':\n"
        "    time.sleep(30)\n",
        encoding="utf-8",
    )

    class _FakeAgyAdapter(AntigravityAdapter):
        def resolve_binary(self) -> str | None:
            return sys.executable

    orig_popen = subprocess.Popen
    seen_cmds: list[list[str]] = []

    def _patched_popen(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        return orig_popen([cmd[0], str(script), *cmd[1:]], **kwargs)

    monkeypatch.setattr("slim_mesh.workers.subprocess.Popen", _patched_popen)

    adapter = _FakeAgyAdapter(binary="agy", idle_timeout_seconds=10)
    logs: list[str] = []
    ok_res = adapter.run_task(
        "ok_task",
        "gemini-helium-high",
        tmp_path,
        timeout_seconds=10,
        on_log=logs.append,
    )
    assert ok_res.status == "ok"
    assert ok_res.worker == "antigravity"
    assert ok_res.output == "done"
    assert "done" in logs and "[result] SUCCESS" in logs
    cmd = seen_cmds[0]
    assert "-p" in cmd and "ok_task" in cmd
    assert "--model" in cmd and "gemini-helium-high" in cmd
    assert "--output-format" in cmd and "stream-json" in cmd
    assert "--dangerously-skip-permissions" in cmd
    assert "--no-server" in cmd
    assert "--sandbox" not in cmd

    # Mid-run quota error aborts immediately.
    t0 = time.monotonic()
    q_res = adapter.run_task("quota_hang", "gemini-helium-high", tmp_path, 15)
    assert q_res.status == "quota_exceeded"
    assert q_res.retry_after_seconds == 45
    assert (time.monotonic() - t0) < 6.0

    # Normal text mentioning 429 must not falsely abort.
    prose_res = adapter.run_task("prose_429", "gemini-helium-high", tmp_path, 10)
    assert prose_res.status == "ok"

    # Cancellation stops a stalled subprocess promptly.
    cancel_ev = threading.Event()
    timer = threading.Timer(0.4, cancel_ev.set)
    timer.start()
    try:
        c_res = adapter.run_task(
            "stall",
            "gemini-helium-high",
            tmp_path,
            15,
            cancel_event=cancel_ev,
        )
    finally:
        timer.cancel()
    assert c_res.cancelled is True and c_res.status == "error"


def test_interleaved_rotation_and_config_override(tmp_path: Path) -> None:
    cfg_path = tmp_path / "slim_mesh.yaml"
    cfg_path.write_text(
        "db_path: ./test.db\nantigravity:\n  enabled: true\n  binary: agy\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    specs = worker_model_specs(cfg)
    assert [(w, m) for w, m, _f in specs] == [
        ("opencode", "opencode/deepseek-v4.1-flash-free"),
        ("antigravity", "gemini-helium-high"),
        ("opencode", "opencode/big-pickle"),
        ("opencode", "opencode/flint-v1.1-free"),
        ("antigravity", "gemini-4-hydrogen-high"),
        ("opencode", "opencode/mimo-v2.6-flash-free"),
        ("opencode", "opencode/nemotron-3.5-lightning-free"),
        ("antigravity", "gemini-helium-medium"),
        ("opencode", "opencode/hy4-flash-free"),
        ("opencode", "opencode/iceman-free"),
        ("antigravity", "gemini-4-hydrogen-medium"),
        ("opencode", "opencode/muse-ember-1.1-free"),
        ("github_copilot", "fusion"),
        ("codex", "gpt-6.2-sol"),
    ]
    assert [is_free for _w, _m, is_free in specs] == [True] * 12 + [False, False]

    # Explicit rotation puts chosen entries first and appends leftovers.
    cfg_path.write_text(
        "db_path: ./test.db\n"
        "rotation:\n"
        "  - antigravity/gemini-4-hydrogen-high\n"
        "  - opencode/big-pickle\n"
        "antigravity:\n"
        "  enabled: true\n"
        "  models:\n"
        "    - id: gemini-helium-high\n"
        "      free: true\n"
        "    - id: gemini-4-hydrogen-high\n"
        "      free: true\n"
        "opencode:\n"
        "  models:\n"
        "    - id: opencode/a\n"
        "      free: true\n"
        "    - id: opencode/big-pickle\n"
        "      free: true\n"
        "github_copilot:\n  enabled: false\n"
        "codex:\n  enabled: false\n",
        encoding="utf-8",
    )
    cfg_rot = load_config(cfg_path)
    rot_specs = [(w, m) for w, m, _f in worker_model_specs(cfg_rot)]
    assert rot_specs == [
        ("antigravity", "gemini-4-hydrogen-high"),
        ("opencode", "opencode/big-pickle"),
        ("opencode", "opencode/a"),
        ("antigravity", "gemini-helium-high"),
    ]

    # Disabling antigravity excludes its models.
    cfg_path.write_text(
        "db_path: ./test.db\n"
        "antigravity:\n  enabled: false\n"
        "github_copilot:\n  enabled: false\n"
        "codex:\n  enabled: false\n",
        encoding="utf-8",
    )
    cfg_off = load_config(cfg_path)
    assert all(w == "opencode" for w, _m, _f in worker_model_specs(cfg_off))


def test_scheduler_and_api_isolate_models_per_adapter(
    tmp_path: Path, fake_clock
) -> None:
    cfg_path = tmp_path / "slim_mesh.yaml"
    cfg_path.write_text(
        "db_path: ./mesh.db\n"
        "opencode:\n"
        "  models:\n"
        "    - id: opencode/m1\n"
        "      free: true\n"
        "    - id: opencode/m2\n"
        "      free: true\n"
        "antigravity:\n"
        "  enabled: true\n"
        "  models:\n"
        "    - id: gemini-helium-high\n"
        "      free: true\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    db = MeshDB(cfg.db_path, clock=fake_clock)

    class _StubAdapter(WorkerAdapter):
        def __init__(self, name: str) -> None:
            self.name = name

        def is_available(self) -> tuple[bool, str]:
            return True, "ok"

        def run_task(self, prompt, model, worktree_path, timeout_seconds, on_log=None):
            return RunResult(status="ok", output="ok", model=model, worker=self.name)

    sched = MeshScheduler(
        db=db,
        config=cfg,
        adapters=[_StubAdapter("opencode"), _StubAdapter("antigravity")],
        clock=fake_clock,
    )
    app = create_app(config=cfg, db=db, scheduler=sched, start_scheduler=False)
    client = TestClient(app)

    models = client.get("/api/models").json()["models"]
    assert [(m["worker"], m["model"]) for m in models] == [
        ("opencode", "opencode/m1"),
        ("antigravity", "gemini-helium-high"),
        ("opencode", "opencode/m2"),
    ]

    rst = client.post("/api/models/rotation/reset", json={"clear_disabled": True})
    assert rst.status_code == 200 and rst.json()["count"] == 3
    after = client.get("/api/models").json()["models"]
    assert [(m["worker"], m["model"]) for m in after] == [
        ("opencode", "opencode/m1"),
        ("antigravity", "gemini-helium-high"),
        ("opencode", "opencode/m2"),
    ]
