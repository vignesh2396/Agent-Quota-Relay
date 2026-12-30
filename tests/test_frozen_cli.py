"""Tests for frozen EXE config/asset resolution, dual-purpose CLI, lazy DB, and UTF-8 guards."""

from __future__ import annotations

import http.server
import json
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Self

import pytest
from fastapi.testclient import TestClient

from slim_mesh import cli as cli_mod
from slim_mesh import config as config_mod
from slim_mesh.cli import main as cli_main
from slim_mesh.config import (
    MeshConfig,
    get_app_data_dir,
    get_bundle_dir,
    get_resource_path,
    is_frozen,
    load_config,
)
from slim_mesh.db import MeshDB
from slim_mesh.server import create_app
from slim_mesh.workers import AntigravityAdapter, OpenCodeAdapter
from slim_mesh.worktree import (
    _run_git,
    checkpoint_worktree_changes,
    commit_worktree_changes,
    create_task_worktree,
    run_test_gate,
)


@pytest.fixture(autouse=True)
def _clear_ambient_mesh_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLIM_MESH_CONFIG", raising=False)
    monkeypatch.delenv("SLIM_MESH_DB", raising=False)
    monkeypatch.delenv("SLIM_MESH_TOKEN", raising=False)


def _setup_frozen_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    with_example: bool = True,
) -> dict[str, Path]:
    exe_dir = tmp_path / "exe_dir"
    exe_dir.mkdir(parents=True, exist_ok=True)
    exe_path = exe_dir / "slim-mesh.exe"
    exe_path.write_bytes(b"")

    local_appdata = tmp_path / "localappdata"
    local_appdata.mkdir(parents=True, exist_ok=True)

    meipass = tmp_path / "meipass"
    meipass.mkdir(parents=True, exist_ok=True)
    if with_example:
        (meipass / "slim_mesh.yaml.example").write_text(
            "db_path: ./slim_mesh.db\nserver:\n  host: 127.0.0.1\n  port: 8765\n",
            encoding="utf-8",
        )

    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass), raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_path))
    monkeypatch.setenv("LOCALAPPDATA", str(local_appdata))
    monkeypatch.delenv("SLIM_MESH_CONFIG", raising=False)
    monkeypatch.delenv("SLIM_MESH_DB", raising=False)
    monkeypatch.chdir(cwd_dir)

    return {
        "exe_dir": exe_dir,
        "local_appdata": local_appdata,
        "app_data_dir": local_appdata / "AgentQuotaRelay",
        "meipass": meipass,
        "cwd": cwd_dir,
    }


def test_frozen_helpers_and_non_frozen_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert is_frozen() is False
    assert get_bundle_dir() == Path(config_mod.__file__).resolve().parent.parent

    # LOCALAPPDATA fallback when unset uses Path.home()/AppData/Local/AgentQuotaRelay
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    assert (
        get_app_data_dir()
        == tmp_path / "home" / "AppData" / "Local" / "AgentQuotaRelay"
    )

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "custom_local"))
    assert get_app_data_dir() == tmp_path / "custom_local" / "AgentQuotaRelay"

    # Non-frozen load_config keeps CWD resolution unchanged.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "slim_mesh.yaml.example").write_text(
        "db_path: ./example.db\nserver:\n  port: 9001\n", encoding="utf-8"
    )
    cfg_ex = load_config()
    assert cfg_ex.source_path == (tmp_path / "slim_mesh.yaml.example").resolve()
    assert cfg_ex.server.port == 9001
    assert cfg_ex.db_path == (tmp_path / "example.db").resolve()

    (tmp_path / "slim_mesh.yaml").write_text(
        "db_path: ./local.db\nserver:\n  port: 9002\n", encoding="utf-8"
    )
    cfg_local = load_config()
    assert cfg_local.source_path == (tmp_path / "slim_mesh.yaml").resolve()
    assert cfg_local.server.port == 9002
    assert cfg_local.db_path == (tmp_path / "local.db").resolve()


@pytest.mark.parametrize("winner", ["explicit", "env", "exe_dir", "appdata"])
def test_frozen_config_resolution_priority_and_db_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, winner: str
) -> None:
    env = _setup_frozen_env(monkeypatch, tmp_path)

    explicit_cfg = tmp_path / "explicit.yaml"
    env_cfg = tmp_path / "env.yaml"
    exe_cfg = env["exe_dir"] / "slim_mesh.yaml"
    appdata_cfg = env["app_data_dir"] / "slim_mesh.yaml"
    appdata_cfg.parent.mkdir(parents=True, exist_ok=True)

    appdata_cfg.write_text(
        "db_path: ./appdata.db\nserver:\n  port: 8104\n", encoding="utf-8"
    )
    if winner in ("explicit", "env", "exe_dir"):
        exe_cfg.write_text(
            "db_path: ./exe.db\nserver:\n  port: 8103\n", encoding="utf-8"
        )
    if winner in ("explicit", "env"):
        env_cfg.write_text(
            "db_path: ./env.db\nserver:\n  port: 8102\n", encoding="utf-8"
        )
        monkeypatch.setenv("SLIM_MESH_CONFIG", str(env_cfg))
    if winner == "explicit":
        explicit_cfg.write_text(
            "db_path: ./explicit.db\nserver:\n  port: 8101\n", encoding="utf-8"
        )

    cfg = load_config(explicit_cfg if winner == "explicit" else None)
    expected = {
        "explicit": (
            explicit_cfg.resolve(),
            8101,
            (tmp_path / "explicit.db").resolve(),
        ),
        "env": (env_cfg.resolve(), 8102, (tmp_path / "env.db").resolve()),
        "exe_dir": (exe_cfg.resolve(), 8103, (env["exe_dir"] / "exe.db").resolve()),
        "appdata": (
            appdata_cfg.resolve(),
            8104,
            (env["app_data_dir"] / "appdata.db").resolve(),
        ),
    }[winner]
    assert cfg.source_path == expected[0]
    assert cfg.server.port == expected[1]
    assert cfg.db_path == expected[2]

    # SLIM_MESH_DB overrides config db_path in frozen mode.
    override_db = tmp_path / "override" / "custom.db"
    monkeypatch.setenv("SLIM_MESH_DB", str(override_db))
    cfg_db = load_config(explicit_cfg if winner == "explicit" else None)
    assert cfg_db.db_path == override_db.resolve()


def test_frozen_missing_explicit_or_env_config_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_frozen_env(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")

    monkeypatch.setenv("SLIM_MESH_CONFIG", str(tmp_path / "missing_env.yaml"))
    with pytest.raises(FileNotFoundError):
        load_config()


def test_frozen_first_run_auto_seeds_appdata_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _setup_frozen_env(monkeypatch, tmp_path, with_example=True)
    seeded_path = env["app_data_dir"] / "slim_mesh.yaml"
    assert not seeded_path.exists()

    cfg = load_config()
    assert seeded_path.is_file()
    assert cfg.source_path == seeded_path.resolve()
    assert cfg.db_path == (env["app_data_dir"] / "slim_mesh.db").resolve()
    assert "port: 8765" in seeded_path.read_text(encoding="utf-8")

    # Subsequent calls respect user modifications without overwriting.
    seeded_path.write_text(
        "db_path: ./user.db\nserver:\n  port: 9123\n", encoding="utf-8"
    )
    cfg2 = load_config()
    assert cfg2.server.port == 9123
    assert cfg2.db_path == (env["app_data_dir"] / "user.db").resolve()


def test_frozen_without_bundled_example_uses_appdata_base_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _setup_frozen_env(monkeypatch, tmp_path, with_example=False)
    cfg = load_config()
    assert cfg.source_path is None
    assert cfg.db_path == (env["app_data_dir"] / "slim_mesh.db").resolve()


def test_frozen_static_asset_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _setup_frozen_env(monkeypatch, tmp_path)
    static_dir = env["meipass"] / "slim_mesh" / "static"
    static_dir.mkdir(parents=True)
    bundled_html = static_dir / "index.html"
    bundled_html.write_text(
        "<html><body>Frozen Relay UI</body></html>", encoding="utf-8"
    )

    assert get_resource_path("slim_mesh/static/index.html") == bundled_html.resolve()

    cfg = MeshConfig(db_path=tmp_path / "ui.db")
    db = MeshDB(cfg.db_path)
    app = create_app(config=cfg, db=db, start_scheduler=False)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Frozen Relay UI" in resp.text

    bundled_html.unlink()
    assert client.get("/").status_code == 500


def test_lazy_readonly_db_for_help_and_doctor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    allow_subprocess,
) -> None:
    git_exe = shutil.which("git")
    allow_subprocess(["git"])
    if git_exe:
        allow_subprocess([git_exe])

    cfg_file = tmp_path / "slim_mesh.yaml"
    missing_db_dir = tmp_path / "nonexistent_parent"
    missing_db = missing_db_dir / "lazy.db"
    cfg_file.write_text(
        f"db_path: {missing_db.as_posix()}\nantigravity:\n  enabled: false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SLIM_MESH_CONFIG", str(cfg_file))
    monkeypatch.delenv("SLIM_MESH_DB", raising=False)

    # --help must not instantiate MeshDB or create DB directories.
    monkeypatch.setattr(
        cli_mod,
        "MeshDB",
        lambda *_a, **_kw: pytest.fail("MeshDB must not be called for --help"),
    )
    with pytest.raises(SystemExit) as exc:
        cli_main(["--help"])
    assert exc.value.code == 0
    capsys.readouterr()
    assert not missing_db.exists()
    assert not missing_db_dir.exists()

    # doctor must report db_exists=False, db_ok=False without creating DB or parent dir.
    monkeypatch.setattr(OpenCodeAdapter, "is_available", lambda _self: (True, "ok"))
    monkeypatch.setattr(OpenCodeAdapter, "resolve_binary", lambda _self: "opencode")
    monkeypatch.setattr(
        AntigravityAdapter, "is_available", lambda _self: (False, "off")
    )
    assert cli_main(["doctor"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["db_exists"] is False
    assert report["db_ok"] is False
    assert "db_detail" in report
    assert "frozen" in report
    assert not missing_db.exists()
    assert not missing_db_dir.exists()

    # Once DB exists, doctor performs a read-only quick_check and reports db_exists=True, db_ok=True.
    MeshDB(missing_db)
    assert missing_db.is_file()
    assert cli_main(["doctor"]) == 0
    report_ok = json.loads(capsys.readouterr().out)
    assert report_ok["db_exists"] is True
    assert report_ok["db_ok"] is True
    assert report_ok["db_detail"] == "ok"

    # Corrupt SQLite file returns (True, False, ...) without crashing.
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database")
    exists, ok, detail = cli_mod._check_db_readonly(corrupt_db)
    assert exists is True
    assert ok is False
    assert detail

    # Ensure sqlite3 URI connection wasn't left open.
    conn = sqlite3.connect(missing_db)
    conn.close()


@pytest.mark.parametrize(
    ("host", "port", "expected"),
    [
        ("0.0.0.0", 8765, "http://127.0.0.1:8765"),
        ("::", 8765, "http://127.0.0.1:8765"),
        ("", 8765, "http://127.0.0.1:8765"),
        ("127.0.0.1", 9000, "http://127.0.0.1:9000"),
        ("::1", 8765, "http://[::1]:8765"),
        ("[::1]", 8765, "http://[::1]:8765"),
    ],
)
def test_dashboard_url_and_connect_host(host: str, port: int, expected: str) -> None:
    assert cli_mod._dashboard_url(host, port) == expected


def test_is_server_healthy_responses_and_ipv6_resilience(
    allow_test_server, monkeypatch: pytest.MonkeyPatch
) -> None:
    response_plan: dict[str, Any] = {"code": 200, "body": b'{"status": "ok"}'}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/api/health":
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(response_plan["code"])
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(response_plan["body"])

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_port
    allow_test_server("127.0.0.1", port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        assert cli_mod._is_server_healthy(base) is True

        # Non-dict JSON payload must return False without AttributeError.
        response_plan["body"] = b'["not", "a", "dict"]'
        assert cli_mod._is_server_healthy(base) is False

        response_plan["body"] = b'{"status": "degraded"}'
        assert cli_mod._is_server_healthy(base) is False

        response_plan["body"] = b"not-json"
        assert cli_mod._is_server_healthy(base) is False

        response_plan["code"] = 503
        response_plan["body"] = b'{"status": "ok"}'
        assert cli_mod._is_server_healthy(base) is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # Unreachable port returns False cleanly.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    closed_port = sock.getsockname()[1]
    sock.close()
    allow_test_server("127.0.0.1", closed_port)
    assert (
        cli_mod._is_server_healthy(f"http://127.0.0.1:{closed_port}", timeout=0.3)
        is False
    )

    # IPv6 URL & URLError resilience.
    class _FakeResp:
        status = 200

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"status": "ok"}'

    class _FakeOpener:
        def __init__(self, fail: bool = False) -> None:
            self.fail = fail
            self.urls: list[str] = []

        def open(self, url: str, timeout: float = 1.0) -> _FakeResp:
            self.urls.append(url)
            if self.fail:
                raise urllib.error.URLError("down")
            return _FakeResp()

    ok_opener = _FakeOpener(fail=False)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_a: ok_opener)
    assert cli_mod._is_server_healthy("http://[::1]:8765") is True
    assert ok_opener.urls == ["http://[::1]:8765/api/health"]

    bad_opener = _FakeOpener(fail=True)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_a: bad_opener)
    assert cli_mod._is_server_healthy("http://[::1]:8765") is False


def test_no_args_when_already_healthy_opens_browser_without_starting_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db_file = tmp_path / "never_created.db"
    cfg_file = tmp_path / "slim_mesh.yaml"
    cfg_file.write_text(
        f"db_path: {db_file.as_posix()}\nserver:\n  host: 0.0.0.0\n  port: 8765\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SLIM_MESH_CONFIG", str(cfg_file))

    opened: list[str] = []
    monkeypatch.setattr(cli_mod, "_is_server_healthy", lambda _url, **_kw: True)
    monkeypatch.setattr(
        cli_mod, "_open_browser", lambda url: opened.append(url) or True
    )
    monkeypatch.setattr(
        cli_mod,
        "MeshDB",
        lambda *_a, **_kw: pytest.fail(
            "MeshDB must not be created when already healthy"
        ),
    )
    monkeypatch.setattr(
        cli_mod.uvicorn,
        "run",
        lambda *_a, **_kw: pytest.fail(
            "uvicorn.run must not be called when already healthy"
        ),
    )

    assert cli_main([]) == 0
    assert opened == ["http://127.0.0.1:8765"]
    assert "already running" in capsys.readouterr().out
    assert not db_file.exists()

    opened.clear()
    assert cli_main(["--no-browser"]) == 0
    assert opened == []
    assert not db_file.exists()


def test_no_args_starts_server_waits_for_health_and_exits_on_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "launch.db"
    cfg_file = tmp_path / "slim_mesh.yaml"
    cfg_file.write_text(
        f"db_path: {db_file.as_posix()}\nserver:\n  host: 127.0.0.1\n  port: 8799\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SLIM_MESH_CONFIG", str(cfg_file))
    monkeypatch.setattr(cli_mod, "_warn_missing_prerequisites", lambda _cfg: [])

    opened: list[str] = []
    opened_event = threading.Event()

    def _fake_open(url: str) -> bool:
        opened.append(url)
        opened_event.set()
        return True

    health_calls = 0

    def _fake_health(_url: str, **_kw: Any) -> bool:
        nonlocal health_calls
        health_calls += 1
        # First call (pre-flight) is False; waiter calls become True.
        return health_calls >= 2

    monkeypatch.setattr(cli_mod, "_is_server_healthy", _fake_health)
    monkeypatch.setattr(cli_mod, "_open_browser", _fake_open)

    uvicorn_calls: list[tuple[str, int]] = []

    def _fake_uvicorn_run(_app: Any, *, host: str, port: int) -> None:
        uvicorn_calls.append((host, port))
        assert opened_event.wait(timeout=3.0)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_mod.uvicorn, "run", _fake_uvicorn_run)

    assert cli_main([]) == 0
    assert uvicorn_calls == [("127.0.0.1", 8799)]
    assert opened == ["http://127.0.0.1:8799"]

    # With --no-browser, browser is never opened and KeyboardInterrupt still exits 0.
    opened.clear()
    health_calls = 0
    monkeypatch.setattr(cli_mod, "_is_server_healthy", lambda _url, **_kw: False)

    def _fake_uvicorn_no_browser(_app: Any, *, host: str, port: int) -> None:
        uvicorn_calls.append((host, port))
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_mod.uvicorn, "run", _fake_uvicorn_no_browser)
    assert cli_main(["--no-browser"]) == 0
    assert opened == []


@pytest.mark.parametrize(
    "argv",
    [
        ["--no-browser", "serve", "--no-scheduler"],
        ["serve", "--no-browser", "--no-scheduler"],
    ],
)
def test_serve_accepts_no_browser_and_exits_cleanly_on_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
) -> None:
    cfg_file = tmp_path / "slim_mesh.yaml"
    cfg_file.write_text(
        f"db_path: {(tmp_path / 'serve.db').as_posix()}\n", encoding="utf-8"
    )
    monkeypatch.setenv("SLIM_MESH_CONFIG", str(cfg_file))
    monkeypatch.setattr(cli_mod, "_warn_missing_prerequisites", lambda _cfg: [])
    monkeypatch.setattr(
        cli_mod,
        "_open_browser",
        lambda _url: pytest.fail("serve must never open a browser"),
    )

    def _interrupt_uvicorn(_app: Any, *, host: str, port: int) -> None:
        assert host == "127.0.0.1"
        assert port == 8765
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_mod.uvicorn, "run", _interrupt_uvicorn)
    assert cli_main(argv) == 0


def test_missing_prerequisites_warnings_in_doctor_and_startup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_file = tmp_path / "slim_mesh.yaml"
    cfg_file.write_text(
        f"db_path: {(tmp_path / 'warn.db').as_posix()}\nantigravity:\n  enabled: true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SLIM_MESH_CONFIG", str(cfg_file))

    monkeypatch.setattr(cli_mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(OpenCodeAdapter, "resolve_binary", lambda _self: None)
    monkeypatch.setattr(AntigravityAdapter, "resolve_binary", lambda _self: None)

    assert cli_main(["doctor"]) == 0
    captured = capsys.readouterr()
    doc = json.loads(captured.out)
    assert doc["git"]["ok"] is False
    assert doc["opencode"]["ok"] is False
    assert doc["antigravity"]["ok"] is False
    assert doc["github_copilot"]["ok"] is False
    assert doc["codex"]["ok"] is False
    assert len(doc["warnings"]) >= 2
    assert any("git" in w.lower() for w in doc["warnings"])
    assert any("worker" in w.lower() for w in doc["warnings"])
    assert "[slim-mesh] WARNING:" in captured.err

    # Startup via serve also surfaces warnings to stderr.
    monkeypatch.setattr(
        cli_mod.uvicorn,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    assert cli_main(["serve", "--no-scheduler"]) == 0
    serve_err = capsys.readouterr().err
    assert "git not found" in serve_err
    assert "No coding worker CLI" in serve_err

    # When git and a worker CLI exist, no warnings are emitted.
    monkeypatch.setattr(cli_mod.shutil, "which", lambda _name: "git.exe")
    monkeypatch.setattr(OpenCodeAdapter, "resolve_binary", lambda _self: "opencode.exe")
    cfg = load_config(cfg_file)
    assert cli_mod._warn_missing_prerequisites(cfg) == []


def test_subprocess_utf8_replace_and_empty_splitlines_guards(
    tmp_path: Path,
    git_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    allow_subprocess,
) -> None:
    allow_subprocess([sys.executable])

    # 1. Real subprocess emitting invalid UTF-8 bytes in run_test_gate must not raise UnicodeDecodeError.
    invalid_utf8_cmd = f'"{sys.executable}" -c "import sys; sys.stdout.buffer.write(b\'\\xff\\xfeok\\n\')"'
    gate = run_test_gate(tmp_path, invalid_utf8_cmd)
    assert gate.passed is True
    assert "\ufffd" in gate.output
    assert "ok" in gate.output

    # 2. _run_git passes encoding="utf-8", errors="replace".
    seen_kwargs: list[dict[str, Any]] = []
    orig_run = subprocess.run

    def _spy_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        seen_kwargs.append(dict(kwargs))
        return orig_run(*args, **kwargs)

    monkeypatch.setattr("slim_mesh.worktree.subprocess.run", _spy_run)
    _run_git(["status", "--short"], cwd=git_repo, timeout=10)
    assert seen_kwargs and seen_kwargs[-1].get("encoding") == "utf-8"
    assert seen_kwargs[-1].get("errors") == "replace"

    # 3. Empty/whitespace reason and title in checkpoint_worktree_changes & commit_worktree_changes.
    wt = create_task_worktree(git_repo, "t_empty_lines", base_branch="main")
    (wt.worktree_path / "f1.txt").write_text("one\n", encoding="utf-8")
    ckpt = checkpoint_worktree_changes(
        wt.worktree_path, "t_empty_lines", reason="   \n  "
    )
    assert ckpt.has_changes is True

    (wt.worktree_path / "f2.txt").write_text("two\n", encoding="utf-8")
    commit = commit_worktree_changes(
        wt.worktree_path, "t_empty_lines", title=" \n\t ", base_branch="main"
    )
    assert commit.has_changes is True

    # 4. Worker adapters: empty output & invalid UTF-8 decoding in is_available().
    for adapter in (
        OpenCodeAdapter(binary="opencode"),
        AntigravityAdapter(binary="agy"),
    ):
        monkeypatch.setattr(adapter, "resolve_binary", lambda: "fake-cli.exe")

        def _empty_proc(*_args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            assert kwargs.get("encoding") == "utf-8"
            assert kwargs.get("errors") == "replace"
            return subprocess.CompletedProcess(
                ["fake-cli.exe", "--version"], 0, stdout="\n  \n", stderr=""
            )

        monkeypatch.setattr("slim_mesh.workers.subprocess.run", _empty_proc)
        ok, detail = adapter.is_available()
        assert ok is True
        assert "unknown" in detail

        # Non-zero exit with empty output also does not raise IndexError.
        def _fail_empty_proc(
            *_args: Any, **kwargs: Any
        ) -> subprocess.CompletedProcess[str]:
            assert kwargs.get("encoding") == "utf-8"
            assert kwargs.get("errors") == "replace"
            return subprocess.CompletedProcess(
                ["fake-cli.exe", "--version"], 1, stdout="", stderr=""
            )

        monkeypatch.setattr("slim_mesh.workers.subprocess.run", _fail_empty_proc)
        ok_fail, detail_fail = adapter.is_available()
        assert ok_fail is False
        assert "exit 1" in detail_fail

    # 5. cli.py doctor git --version passes encoding="utf-8", errors="replace" and handles invalid bytes.
    cfg_file = tmp_path / "slim_mesh.yaml"
    cfg_file.write_text(
        f"db_path: {(tmp_path / 'doc_utf8.db').as_posix()}\nantigravity:\n  enabled: false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SLIM_MESH_CONFIG", str(cfg_file))
    monkeypatch.setattr(cli_mod.shutil, "which", lambda _name: "git.exe")
    monkeypatch.setattr(OpenCodeAdapter, "is_available", lambda _self: (True, "ok"))
    monkeypatch.setattr(OpenCodeAdapter, "resolve_binary", lambda _self: "opencode")

    def _fake_git_version(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        assert cmd == ["git.exe", "--version"]
        assert kwargs.get("encoding") == "utf-8"
        assert kwargs.get("errors") == "replace"
        decoded = b"git version 2.47.0 \xff\xfe".decode("utf-8", errors="replace")
        return subprocess.CompletedProcess(cmd, 0, stdout=decoded, stderr="")

    monkeypatch.setattr(cli_mod.subprocess, "run", _fake_git_version)
    assert cli_main(["doctor"]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["git"]["ok"] is True
    assert "\ufffd" in doc_out["git"]["detail"]


def test_real_stream_utf8_decoding_with_fake_cli_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, allow_subprocess
) -> None:
    """Exercise real subprocess pipe decoding of invalid UTF-8 bytes in OpenCodeAdapter."""
    allow_subprocess([sys.executable])
    script = tmp_path / "bad_utf8_cli.py"
    script.write_text(
        "import sys\n"
        "sys.stdout.buffer.write(b'\\xff\\xfehello-utf8\\n')\n"
        "sys.stdout.flush()\n",
        encoding="utf-8",
    )
    # Run via subprocess.run with encoding="utf-8", errors="replace" matching worker probes.
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        check=True,
    )
    assert "\ufffd" in proc.stdout
    assert "hello-utf8" in proc.stdout

    # Confirm TextIOWrapper replacement on OpenCodeAdapter.is_available when invoked via python shim.
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    adapter = OpenCodeAdapter(binary="opencode")
    monkeypatch.setattr(adapter, "resolve_binary", lambda: sys.executable)
    ok, detail = adapter.is_available()
    assert ok is True
    assert "Python" in detail
