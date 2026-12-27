"""Tests for OpenCodeAdapter JSONL parsing, quota classification, and errors."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from slim_mesh.workers import (
    OpenCodeAdapter,
    discover_opencode_binary,
    is_quota_error,
    parse_retry_after,
    summarize_opencode_line,
)


def test_quota_detection_and_retry_after() -> None:
    assert is_quota_error("HTTP 429: Free usage exceeded")
    assert is_quota_error("rate limit reached, retry after 90 seconds")
    assert is_quota_error("insufficient_quota")
    assert not is_quota_error("SyntaxError: invalid syntax")
    assert parse_retry_after("Retry-After: 120") == 120
    assert parse_retry_after("retry after 45 seconds") == 45
    assert parse_retry_after("no delay hint") is None


def test_summarize_opencode_json_lines() -> None:
    msg, is_err = summarize_opencode_line(
        json.dumps({"type": "text", "part": {"text": "Editing hello.py"}})
    )
    assert msg == "Editing hello.py" and is_err is False

    tool_msg, is_err = summarize_opencode_line(
        json.dumps(
            {
                "type": "tool_use",
                "part": {"tool": "edit", "state": {"status": "completed"}},
            }
        )
    )
    assert tool_msg == "[edit] completed" and is_err is False

    err_msg, is_err = summarize_opencode_line(
        json.dumps({"type": "error", "error": {"data": {"message": "429 limit hit"}}})
    )
    assert err_msg == "429 limit hit" and is_err is True


def test_opencode_adapter_missing_binary(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("slim_mesh.workers.shutil.which", lambda _name: None)
    adapter = OpenCodeAdapter(binary="nonexistent-opencode")
    ok, detail = adapter.is_available()
    assert ok is False and "not found in PATH" in detail
    res = adapter.run_task("hi", "opencode/model-a", tmp_path, timeout_seconds=5)
    assert res.status == "error" and "not found in PATH" in res.error


def test_opencode_adapter_streams_logs_and_classifies_429(
    tmp_path: Path, monkeypatch, allow_subprocess
) -> None:
    allow_subprocess([sys.executable])
    script = tmp_path / "fake_opencode.py"
    script.write_text(
        "import json, sys\n"
        "print(json.dumps({'type': 'text', 'part': {'text': 'working'}}), flush=True)\n"
        "if 'limit' in sys.argv[-1]:\n"
        "    print(json.dumps({'type': 'error', 'error': {'message': '429 Free usage exceeded retry after 75'}}), flush=True)\n"
        "    sys.exit(1)\n"
        "print(json.dumps({'type': 'step_finish', 'part': {'reason': 'stop'}}), flush=True)\n",
        encoding="utf-8",
    )

    class _FakeSubprocAdapter(OpenCodeAdapter):
        def resolve_binary(self) -> str | None:
            return sys.executable

    adapter = _FakeSubprocAdapter(binary="opencode")
    logs: list[str] = []
    seen_cmds: list[list[str]] = []

    def _patched_popen(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        # Replace ["python", "run", ...] with ["python", str(script), ...]
        real_cmd = [cmd[0], str(script), *cmd[1:]]
        return orig_popen(real_cmd, **kwargs)

    import subprocess

    orig_popen = subprocess.Popen
    monkeypatch.setattr("slim_mesh.workers.subprocess.Popen", _patched_popen)

    ok_res = adapter.run_task(
        "normal task",
        "opencode/model-a",
        tmp_path,
        timeout_seconds=10,
        on_log=logs.append,
    )
    assert ok_res.status == "ok"
    assert "working" in logs and "[step_finish] stop" in logs
    assert "--auto" in seen_cmds[0] and "--archived" in seen_cmds[0]

    cd_res = adapter.run_task(
        "hit limit",
        "opencode/model-a",
        tmp_path,
        timeout_seconds=10,
        on_log=logs.append,
    )
    assert cd_res.status == "quota_exceeded"
    assert cd_res.retry_after_seconds == 75


def test_opencode_adapter_mid_run_quota_abort_and_idle_stall(
    tmp_path: Path, monkeypatch, allow_subprocess
) -> None:
    import subprocess
    import time

    allow_subprocess([sys.executable])
    script = tmp_path / "slow_opencode.py"
    script.write_text(
        "import json, sys, time\n"
        "mode = sys.argv[-1]\n"
        "if mode == 'quota_hang':\n"
        "    print(json.dumps({'type': 'error', 'error': {'message': '429 rate limit retry after 30'}}), flush=True)\n"
        "    time.sleep(30)\n"
        "elif mode == 'prose_429':\n"
        "    print(json.dumps({'type': 'text', 'part': {'text': 'Explaining HTTP 429 quota exceeded handling'}}), flush=True)\n"
        "    print(json.dumps({'type': 'step_finish', 'part': {'reason': 'stop'}}), flush=True)\n"
        "elif mode == 'stall':\n"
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

    # 1. Mid-run structured quota error aborts immediately instead of waiting 15s.
    adapter = _FakeSubprocAdapter(binary="opencode", idle_timeout_seconds=10)
    t0 = time.monotonic()
    res_q = adapter.run_task("quota_hang", "opencode/model-a", tmp_path, 15)
    assert res_q.status == "quota_exceeded"
    assert res_q.retry_after_seconds == 30
    assert (time.monotonic() - t0) < 6.0

    # 2. Normal model prose mentioning 429 must NOT trigger early abort.
    res_ok = adapter.run_task("prose_429", "opencode/model-a", tmp_path, 10)
    assert res_ok.status == "ok"

    # 3. Silent hang hits idle_timeout_seconds and returns timed_out=True.
    stall_adapter = _FakeSubprocAdapter(binary="opencode", idle_timeout_seconds=1)
    t1 = time.monotonic()
    res_s = stall_adapter.run_task("stall", "opencode/model-a", tmp_path, 15)
    assert res_s.status == "error"
    assert res_s.timed_out is True
    assert "stalled" in res_s.error
    assert (time.monotonic() - t1) < 6.0


def test_discover_opencode_binary_unwraps_npm_cmd_shim(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr("slim_mesh.workers.os.name", "nt")
    npm_dir = tmp_path / "npm"
    target_exe = npm_dir / "node_modules" / "@opencode" / "cli" / "bin" / "opencode.exe"
    target_exe.parent.mkdir(parents=True)
    target_exe.write_bytes(b"")
    shim = npm_dir / "opencode.cmd"
    shim.write_text(
        '@ECHO off\r\n"%dp0%\\node_modules\\@opencode\\cli\\bin\\opencode.exe" %*\r\n',
        encoding="utf-8",
    )

    monkeypatch.setattr("slim_mesh.workers.shutil.which", lambda _name: str(shim))
    assert discover_opencode_binary("opencode") == str(target_exe)
    assert OpenCodeAdapter(binary=str(shim)).resolve_binary() == str(target_exe)


def test_discover_opencode_binary_parses_custom_shim_and_skips_node(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr("slim_mesh.workers.os.name", "nt")
    custom_dir = tmp_path / "custom"
    custom_exe = tmp_path / "bin" / "opencode.exe"
    custom_exe.parent.mkdir(parents=True)
    custom_exe.write_bytes(b"")
    fake_node = tmp_path / "bin" / "node.exe"
    fake_node.write_bytes(b"")
    custom_dir.mkdir()

    shim = custom_dir / "opencode.cmd"
    shim.write_text(
        f'@ECHO off\r\n"{custom_exe}" %*\r\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("slim_mesh.workers.shutil.which", lambda _name: str(shim))
    assert discover_opencode_binary("opencode") == str(custom_exe)

    # Shims referencing only node.exe must not be mis-resolved to node.exe.
    node_shim = custom_dir / "opencode_node.cmd"
    node_shim.write_text(f'@ECHO off\r\n"{fake_node}" %*\r\n', encoding="utf-8")
    monkeypatch.setattr("slim_mesh.workers.shutil.which", lambda _name: str(node_shim))
    assert discover_opencode_binary("opencode") == str(node_shim)


def test_discover_opencode_binary_appdata_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("slim_mesh.workers.os.name", "nt")
    monkeypatch.setattr("slim_mesh.workers.shutil.which", lambda _name: None)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    fallback_exe = (
        tmp_path / "npm" / "node_modules" / "@opencode" / "cli" / "bin" / "opencode.exe"
    )
    fallback_exe.parent.mkdir(parents=True)
    fallback_exe.write_bytes(b"")

    assert discover_opencode_binary("opencode") == str(fallback_exe)
    assert discover_opencode_binary("nonexistent-opencode") is None
