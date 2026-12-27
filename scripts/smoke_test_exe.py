"""Isolated end-to-end smoke test for the PyInstaller-built slim-mesh.exe.

Uses Python standard library only so CI/release workflows can run it directly
with bare Python 3.12 without dev dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
LIVE_REPO_FILES = ("slim_mesh.yaml", "slim_mesh.db")
CLEAN_WINDOWS_BREAK_CODES = frozenset({0, 3, 3221225786, -1073741510})


def _snapshot_live_files(repo_root: Path) -> dict[str, tuple[bool, int, int, str]]:
    snap: dict[str, tuple[bool, int, int, str]] = {}
    for name in LIVE_REPO_FILES:
        path = repo_root / name
        if not path.exists():
            snap[name] = (False, 0, 0, "")
            continue
        stat = path.stat()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        snap[name] = (True, stat.st_size, stat.st_mtime_ns, digest)
    return snap


def _verify_live_files_unchanged(
    repo_root: Path, before: dict[str, tuple[bool, int, int, str]]
) -> None:
    after = _snapshot_live_files(repo_root)
    changed = [name for name in LIVE_REPO_FILES if before[name] != after[name]]
    if changed:
        raise AssertionError(
            f"Live repository files were modified during smoke test: {changed}"
        )


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_get(
    opener: urllib.request.OpenerDirector, url: str, timeout: float = 15.0
) -> tuple[int, str]:
    with opener.open(url, timeout=timeout) as resp:
        status = int(getattr(resp, "status", resp.getcode()))
        body = resp.read().decode("utf-8", errors="replace")
        return status, body


def _run_cli(
    exe_path: Path,
    args: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(exe_path), *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _build_isolated_env(
    *,
    local_appdata: Path,
    config_path: Path | None,
    db_path: Path | None,
) -> dict[str, str]:
    env = os.environ.copy()
    env["SLIM_MESH_TOKEN"] = ""
    env["LOCALAPPDATA"] = str(local_appdata)
    if config_path is not None:
        env["SLIM_MESH_CONFIG"] = str(config_path)
    else:
        env.pop("SLIM_MESH_CONFIG", None)
    if db_path is not None:
        env["SLIM_MESH_DB"] = str(db_path)
    else:
        env.pop("SLIM_MESH_DB", None)
    return env


def _force_kill_tree(proc: subprocess.Popen[str]) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
    else:
        proc.kill()
    proc.wait(timeout=5)


def run_smoke_test(exe_path: Path) -> None:
    resolved_exe = exe_path.expanduser()
    if not resolved_exe.is_absolute():
        cwd_candidate = (Path.cwd() / resolved_exe).resolve()
        repo_candidate = (REPO_ROOT / resolved_exe).resolve()
        resolved_exe = cwd_candidate if cwd_candidate.is_file() else repo_candidate
    if not resolved_exe.is_file():
        raise FileNotFoundError(f"Executable not found: {resolved_exe}")

    before_live = _snapshot_live_files(REPO_ROOT)

    try:
        with tempfile.TemporaryDirectory(prefix="slim-mesh-smoke-") as tmp:
            tmp_dir = Path(tmp)

            # 1. Verify first-run auto-seeding when SLIM_MESH_CONFIG/DB are unset.
            seed_appdata = tmp_dir / "seed_localappdata"
            seed_appdata.mkdir(parents=True, exist_ok=True)
            seed_env = _build_isolated_env(
                local_appdata=seed_appdata,
                config_path=None,
                db_path=None,
            )
            seed_doc = _run_cli(resolved_exe, ["doctor"], cwd=tmp_dir, env=seed_env)
            if seed_doc.returncode != 0:
                raise AssertionError(
                    f"Auto-seed doctor failed ({seed_doc.returncode}):\n"
                    f"STDOUT:\n{seed_doc.stdout}\nSTDERR:\n{seed_doc.stderr}"
                )
            seed_payload = json.loads(seed_doc.stdout)
            if seed_payload.get("frozen") is not True:
                raise AssertionError(f"Expected frozen=True, got: {seed_payload}")
            if seed_payload.get("db_exists") is not False:
                raise AssertionError(f"Expected db_exists=False, got: {seed_payload}")
            if seed_payload.get("db_ok") is not False:
                raise AssertionError(f"Expected db_ok=False, got: {seed_payload}")

            seeded_cfg = seed_appdata / "AgentQuotaRelay" / "slim_mesh.yaml"
            seeded_db = seed_appdata / "AgentQuotaRelay" / "slim_mesh.db"
            if not seeded_cfg.is_file():
                raise AssertionError(
                    f"First-run auto-seeded config missing: {seeded_cfg}"
                )
            if seeded_db.exists():
                raise AssertionError(
                    f"doctor must not create database on disk: {seeded_db}"
                )
            print("[smoke] PASS: first-run auto-seeding and lazy doctor check")

            # 2. Explicit isolated SLIM_MESH_CONFIG + SLIM_MESH_DB for --help, doctor, serve.
            iso_appdata = tmp_dir / "iso_localappdata"
            iso_appdata.mkdir(parents=True, exist_ok=True)
            iso_cfg = tmp_dir / "slim_mesh.yaml"
            example_cfg = REPO_ROOT / "slim_mesh.yaml.example"
            if example_cfg.is_file():
                shutil.copyfile(example_cfg, iso_cfg)
            else:
                iso_cfg.write_text(
                    "db_path: ./smoke.db\nserver:\n  host: 127.0.0.1\n  port: 8765\n",
                    encoding="utf-8",
                )
            iso_db = tmp_dir / "smoke.db"
            iso_env = _build_isolated_env(
                local_appdata=iso_appdata,
                config_path=iso_cfg,
                db_path=iso_db,
            )

            help_res = _run_cli(resolved_exe, ["--help"], cwd=tmp_dir, env=iso_env)
            if help_res.returncode != 0 or "slim-mesh" not in help_res.stdout:
                raise AssertionError(
                    f"--help failed ({help_res.returncode}):\n"
                    f"STDOUT:\n{help_res.stdout}\nSTDERR:\n{help_res.stderr}"
                )
            if iso_db.exists():
                raise AssertionError(f"--help created database file: {iso_db}")
            print("[smoke] PASS: --help without DB creation")

            doc_res = _run_cli(resolved_exe, ["doctor"], cwd=tmp_dir, env=iso_env)
            if doc_res.returncode != 0:
                raise AssertionError(
                    f"doctor failed ({doc_res.returncode}):\n"
                    f"STDOUT:\n{doc_res.stdout}\nSTDERR:\n{doc_res.stderr}"
                )
            doc_payload = json.loads(doc_res.stdout)
            if doc_payload.get("frozen") is not True:
                raise AssertionError(f"Expected frozen=True, got: {doc_payload}")
            if doc_payload.get("db_exists") is not False:
                raise AssertionError(f"Expected db_exists=False, got: {doc_payload}")
            if doc_payload.get("db_ok") is not False:
                raise AssertionError(f"Expected db_ok=False, got: {doc_payload}")
            if iso_db.exists():
                raise AssertionError(f"doctor created database file: {iso_db}")
            print("[smoke] PASS: doctor JSON & lazy DB verification")

            # 3. Start isolated `serve` on free ephemeral loopback port.
            port = _free_loopback_port()
            base_url = f"http://127.0.0.1:{port}"
            log_path = tmp_dir / "serve.log"
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            creationflags = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                if os.name == "nt"
                else 0
            )

            with log_path.open("w", encoding="utf-8", errors="replace") as log_fh:
                proc = subprocess.Popen(
                    [
                        str(resolved_exe),
                        "serve",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                        "--no-scheduler",
                        "--no-browser",
                    ],
                    cwd=str(tmp_dir),
                    env=iso_env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    text=True,
                    creationflags=creationflags,
                )

                forced_cleanup = False
                try:
                    deadline = time.monotonic() + 45.0
                    healthy = False
                    last_err = ""
                    while time.monotonic() < deadline:
                        if proc.poll() is not None:
                            raise AssertionError(
                                f"Server exited prematurely with code {proc.returncode}"
                            )
                        try:
                            status, body = _http_get(
                                opener, f"{base_url}/api/health", timeout=20.0
                            )
                            if status == 200:
                                health_json = json.loads(body)
                                if (
                                    isinstance(health_json, dict)
                                    and health_json.get("status") == "ok"
                                    and health_json.get("db_ok") is True
                                ):
                                    healthy = True
                                    break
                        except (OSError, urllib.error.URLError, ValueError) as exc:
                            last_err = str(exc)
                        time.sleep(0.25)

                    if not healthy:
                        raise AssertionError(
                            f"Timed out waiting for /api/health on {base_url}: {last_err}"
                        )
                    print(f"[smoke] PASS: /api/health OK on {base_url}")

                    status_root, body_root = _http_get(opener, f"{base_url}/")
                    if status_root != 200 or "Agent Quota Relay" not in body_root:
                        raise AssertionError(
                            f"GET / failed: status={status_root}, len={len(body_root)}"
                        )
                    print("[smoke] PASS: GET / returned bundled dashboard HTML")

                    status_models, body_models = _http_get(
                        opener, f"{base_url}/api/models"
                    )
                    models_json: dict[str, Any] = json.loads(body_models)
                    if status_models != 200 or not isinstance(
                        models_json.get("models"), list
                    ):
                        raise AssertionError(
                            f"GET /api/models invalid: status={status_models}, body={body_models}"
                        )
                    if not models_json["models"]:
                        raise AssertionError(
                            "GET /api/models returned empty models list"
                        )
                    print("[smoke] PASS: GET /api/models returned valid models list")

                    status_sse, body_sse = _http_get(
                        opener, f"{base_url}/api/stream?once=true"
                    )
                    if status_sse != 200 or "event: snapshot" not in body_sse:
                        raise AssertionError(
                            f"GET /api/stream?once=true invalid: status={status_sse}, body={body_sse}"
                        )
                    data_line = next(
                        (
                            line
                            for line in body_sse.splitlines()
                            if line.startswith("data: ")
                        ),
                        None,
                    )
                    if not data_line:
                        raise AssertionError(
                            f"SSE response missing data line: {body_sse}"
                        )
                    sse_payload = json.loads(data_line[6:])
                    if "counts" not in sse_payload:
                        raise AssertionError(
                            f"SSE snapshot missing 'counts': {sse_payload}"
                        )
                    print(
                        "[smoke] PASS: GET /api/stream?once=true returned valid SSE snapshot"
                    )
                except Exception:
                    if proc.poll() is None:
                        _force_kill_tree(proc)
                    log_fh.flush()
                    print(
                        f"--- serve.log ---\n{log_path.read_text(encoding='utf-8', errors='replace')}",
                        file=sys.stderr,
                    )
                    raise
                else:
                    if proc.poll() is None:
                        if os.name == "nt":
                            proc.send_signal(signal.CTRL_BREAK_EVENT)
                        else:
                            proc.terminate()
                        try:
                            proc.wait(timeout=10.0)
                        except subprocess.TimeoutExpired:
                            forced_cleanup = True
                            _force_kill_tree(proc)
                    if forced_cleanup:
                        raise AssertionError(
                            "Server did not shut down cleanly on CTRL_BREAK_EVENT; had to taskkill"
                        )
                    allowed_codes = (
                        CLEAN_WINDOWS_BREAK_CODES if os.name == "nt" else frozenset({0})
                    )
                    log_fh.flush()
                    serve_log_text = log_path.read_text(
                        encoding="utf-8", errors="replace"
                    )
                    if proc.returncode not in allowed_codes or (
                        proc.returncode != 0
                        and "Application shutdown complete." not in serve_log_text
                    ):
                        print(
                            f"--- serve.log ---\n{serve_log_text}",
                            file=sys.stderr,
                        )
                        raise AssertionError(
                            f"Unexpected server exit code after CTRL_BREAK_EVENT: {proc.returncode}"
                        )
                    print(f"[smoke] PASS: clean shutdown (exit code {proc.returncode})")

            if not iso_db.is_file():
                raise AssertionError(f"Expected isolated DB to be created: {iso_db}")
    finally:
        _verify_live_files_unchanged(REPO_ROOT, before_live)

    print("[smoke] PASS: live repository files remained completely unmodified")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run isolated end-to-end smoke checks against dist/slim-mesh.exe."
    )
    parser.add_argument(
        "--exe",
        default="dist/slim-mesh.exe",
        help="Path to the built slim-mesh executable (default: dist/slim-mesh.exe)",
    )
    args = parser.parse_args(argv)
    run_smoke_test(Path(args.exe))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
