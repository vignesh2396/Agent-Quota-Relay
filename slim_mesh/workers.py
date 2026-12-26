"""Pluggable WorkerAdapter interface and OpenCode CLI adapter."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from slim_mesh.safety import redact_text, truncate_tail

_QUOTA_PATTERNS = re.compile(
    r"(?:\b429\b|free usage exceeded|rate[ _-]?limit|quota[ _-]?exceeded|"
    r"too many requests|usage limit|limit reached|insufficient_quota|"
    r"at capacity|overloaded)",
    flags=re.IGNORECASE,
)
_RETRY_AFTER_RE = re.compile(
    r"retry[-_\s]?after[\s:=]+(\d+)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class WorkerCapabilities:
    supports_cancel: bool = False
    supports_pre_first_byte_failover: bool = True
    supports_resume: bool = False


@dataclass(frozen=True)
class RunResult:
    status: Literal["ok", "quota_exceeded", "error"]
    output: str = ""
    error: str = ""
    retry_after_seconds: int | None = None
    timed_out: bool = False
    model: str = ""
    worker: str = ""
    first_byte_seen: bool = False
    cancelled: bool = False


def is_quota_error(text: str) -> bool:
    """Return True when output or stderr indicates rate limit / quota exhaustion."""
    return bool(_QUOTA_PATTERNS.search(text or ""))


def parse_retry_after(text: str) -> int | None:
    """Extract an integer Retry-After delay in seconds when present."""
    match = _RETRY_AFTER_RE.search(text or "")
    if not match:
        return None
    try:
        seconds = int(match.group(1))
        return seconds if seconds > 0 else None
    except ValueError:
        return None


def summarize_opencode_line(line: str) -> tuple[str, bool]:
    """Parse one stdout line from `opencode run --format json`.

    Returns (display_text, is_error_event).
    """
    stripped = line.strip()
    if not stripped:
        return "", False
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return stripped, False
    if not isinstance(payload, dict):
        return stripped, False

    event_type = str(payload.get("type") or "").lower()
    if event_type == "error":
        err = payload.get("error") or payload.get("message") or stripped
        if isinstance(err, dict):
            err_data = err.get("data") if isinstance(err.get("data"), dict) else {}
            err = err_data.get("message") or err.get("message") or json.dumps(err)
        return str(err), True

    part = payload.get("part") if isinstance(payload.get("part"), dict) else {}
    if event_type == "text":
        text = part.get("text") or payload.get("text") or ""
        return str(text).strip(), False
    if event_type in ("tool_use", "tool_call", "tool"):
        tool = part.get("tool") or payload.get("tool") or "tool"
        state = part.get("state") if isinstance(part.get("state"), dict) else {}
        status = state.get("status") or event_type
        return f"[{tool}] {status}", False
    if event_type == "step_finish":
        reason = part.get("reason") or "done"
        return f"[step_finish] {reason}", False
    if "message" in payload:
        return str(payload["message"]).strip(), False
    return "", False


class WorkerAdapter(ABC):
    """Minimal contract for headless or future IDE/MCP coding workers."""

    name: str

    @property
    def capabilities(self) -> WorkerCapabilities:
        """Advertise optional runtime capabilities for this adapter."""
        return WorkerCapabilities()

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Return (available, detail_message)."""

    @abstractmethod
    def run_task(
        self,
        prompt: str,
        model: str,
        worktree_path: Path,
        timeout_seconds: int,
        on_log: Callable[[str], None] | None = None,
    ) -> RunResult:
        """Execute a coding prompt inside worktree_path using model."""


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class OpenCodeAdapter(WorkerAdapter):
    """Runs OpenCode v2 CLI headlessly: `opencode run --standalone --format json`."""

    name = "opencode"

    def __init__(
        self,
        binary: str = "opencode",
        idle_timeout_seconds: int | None = None,
    ) -> None:
        self.binary = binary
        self.idle_timeout_seconds = idle_timeout_seconds

    @property
    def capabilities(self) -> WorkerCapabilities:
        return WorkerCapabilities(
            supports_cancel=True,
            supports_pre_first_byte_failover=True,
            supports_resume=False,
        )

    def resolve_binary(self) -> str | None:
        return shutil.which(self.binary)

    def is_available(self) -> tuple[bool, str]:
        exe = self.resolve_binary()
        if not exe:
            return (
                False,
                (
                    f"'{self.binary}' not found in PATH. Install with "
                    "`npm install -g @opencode/cli` or download from https://opencode.ai"
                ),
            )
        try:
            proc = subprocess.run(
                [exe, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            version = (proc.stdout or proc.stderr).strip().splitlines()[0]
            if proc.returncode == 0:
                return True, f"{exe} ({version})"
            return False, f"{exe} returned exit {proc.returncode}: {version}"
        except Exception as exc:
            return False, f"Failed to probe {exe}: {exc}"

    def run_task(
        self,
        prompt: str,
        model: str,
        worktree_path: Path,
        timeout_seconds: int,
        on_log: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> RunResult:
        if cancel_event is not None and cancel_event.is_set():
            return RunResult(
                status="error",
                error="Cancelled by request",
                cancelled=True,
                first_byte_seen=False,
                model=model,
                worker=self.name,
            )
        exe = self.resolve_binary()
        if not exe:
            return RunResult(
                status="error",
                error=f"OpenCode CLI '{self.binary}' not found in PATH.",
                model=model,
                worker=self.name,
            )

        cmd = [
            exe,
            "run",
            "--standalone",
            "--format",
            "json",
            "--auto",
            "--archived",
            "--model",
            model,
            prompt,
        ]
        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        error_events: list[str] = []
        early_quota_reason: list[str] = []
        state_lock = threading.Lock()
        last_output_at = time.monotonic()
        first_byte_seen = False
        early_quota_event = threading.Event()

        def _drain(stream, sink: list[str], parse_json: bool) -> None:
            nonlocal last_output_at, first_byte_seen
            for raw_line in iter(stream.readline, ""):
                line = raw_line.rstrip("\r\n")
                sink.append(line)
                if line.strip():
                    with state_lock:
                        last_output_at = time.monotonic()
                        first_byte_seen = True
                if parse_json:
                    summary, is_err = summarize_opencode_line(line)
                    if is_err and summary:
                        with state_lock:
                            error_events.append(summary)
                            if is_quota_error(summary):
                                early_quota_reason.append(summary)
                                early_quota_event.set()
                    if summary and on_log:
                        on_log(redact_text(summary[:300]))
                elif line.strip():
                    if is_quota_error(line):
                        with state_lock:
                            early_quota_reason.append(line.strip())
                            early_quota_event.set()
                    if on_log:
                        on_log(redact_text(line.strip()[:300]))
            stream.close()

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(worktree_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except Exception as exc:
            return RunResult(
                status="error",
                error=truncate_tail(f"Failed to launch OpenCode: {exc}", 1000),
                model=model,
                worker=self.name,
            )

        t_out = threading.Thread(
            target=_drain, args=(proc.stdout, stdout_lines, True), daemon=True
        )
        t_err = threading.Thread(
            target=_drain, args=(proc.stderr, stderr_lines, False), daemon=True
        )
        t_out.start()
        t_err.start()

        started_at = time.monotonic()
        idle_limit = (
            min(self.idle_timeout_seconds, timeout_seconds)
            if self.idle_timeout_seconds is not None and self.idle_timeout_seconds > 0
            else None
        )
        timed_out = False
        timeout_msg = ""
        early_quota = False
        was_cancelled = False
        returncode: int | None = None

        while True:
            returncode = proc.poll()
            if returncode is not None:
                break
            if cancel_event is not None and cancel_event.is_set():
                _kill_process_tree(proc)
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
                was_cancelled = True
                break
            if early_quota_event.is_set():
                try:
                    returncode = proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    _kill_process_tree(proc)
                    returncode = proc.poll()
                early_quota = True
                break
            now = time.monotonic()
            if (now - started_at) >= timeout_seconds:
                _kill_process_tree(proc)
                timed_out = True
                timeout_msg = f"OpenCode timed out after {timeout_seconds}s"
                break
            with state_lock:
                idle_for = now - last_output_at
            if idle_limit is not None and idle_for >= idle_limit:
                _kill_process_tree(proc)
                timed_out = True
                timeout_msg = f"OpenCode stalled (no output for {idle_limit}s)"
                break
            if cancel_event is not None:
                cancel_event.wait(timeout=0.2)
            else:
                time.sleep(0.2)

        t_out.join(timeout=3)
        t_err.join(timeout=3)

        with state_lock:
            err_snapshot = list(error_events)
            early_snapshot = list(early_quota_reason)
            saw_first_byte = first_byte_seen

        if was_cancelled:
            return RunResult(
                status="error",
                output=truncate_tail("\n".join(stdout_lines), 2000),
                error="Cancelled by request",
                cancelled=True,
                first_byte_seen=saw_first_byte,
                model=model,
                worker=self.name,
            )

        if timed_out:
            return RunResult(
                status="error",
                output=truncate_tail("\n".join(stdout_lines), 3000),
                error=timeout_msg,
                timed_out=True,
                first_byte_seen=saw_first_byte,
                model=model,
                worker=self.name,
            )

        combined_stdout = "\n".join(stdout_lines)
        combined_stderr = "\n".join(stderr_lines)
        combined_err_signals = "\n".join(
            [*err_snapshot, *early_snapshot, combined_stderr]
        )
        combined_all = f"{combined_err_signals}\n{combined_stdout}"

        if early_quota:
            return RunResult(
                status="quota_exceeded",
                output=truncate_tail(combined_stdout, 2000),
                error=truncate_tail(
                    combined_err_signals.strip() or "Quota exceeded mid-run",
                    1000,
                ),
                retry_after_seconds=parse_retry_after(combined_err_signals),
                first_byte_seen=saw_first_byte,
                model=model,
                worker=self.name,
            )

        if returncode == 0 and not err_snapshot:
            return RunResult(
                status="ok",
                output=truncate_tail(combined_stdout, 4000),
                first_byte_seen=saw_first_byte,
                model=model,
                worker=self.name,
            )

        if is_quota_error(combined_err_signals) or (
            returncode != 0 and is_quota_error(combined_all)
        ):
            hint_text = (
                combined_err_signals
                if is_quota_error(combined_err_signals)
                else combined_all
            )
            return RunResult(
                status="quota_exceeded",
                output=truncate_tail(combined_stdout, 2000),
                error=truncate_tail(
                    combined_err_signals.strip()
                    or f"Exit {returncode}: quota exceeded",
                    1000,
                ),
                retry_after_seconds=parse_retry_after(hint_text),
                first_byte_seen=saw_first_byte,
                model=model,
                worker=self.name,
            )

        detail = (
            "\n".join(error_events).strip()
            or combined_stderr.strip()
            or f"OpenCode exited with code {returncode}"
        )
        return RunResult(
            status="error",
            output=truncate_tail(combined_stdout, 2000),
            error=truncate_tail(detail, 1500),
            first_byte_seen=saw_first_byte,
            model=model,
            worker=self.name,
        )
