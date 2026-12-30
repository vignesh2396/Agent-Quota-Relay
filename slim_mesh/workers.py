"""Pluggable worker adapters for coding-agent CLIs."""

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
from typing import Any, Literal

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


def _extract_error_message(raw_err: Any, fallback: str) -> str:
    if isinstance(raw_err, dict):
        err_data = raw_err.get("data") if isinstance(raw_err.get("data"), dict) else {}
        return str(
            err_data.get("message")
            or raw_err.get("message")
            or raw_err.get("error")
            or json.dumps(raw_err)
        )
    if isinstance(raw_err, str) and raw_err.strip():
        return raw_err.strip()
    return fallback


def _unwrap_windows_opencode_shim(shim_path: Path) -> Path | None:
    """Resolve an npm `opencode.cmd`/`.bat` shim directly to `opencode.exe`."""
    shim_dir = shim_path.parent
    standard = shim_dir / "node_modules" / "@opencode" / "cli" / "bin" / "opencode.exe"
    if standard.is_file():
        return standard
    try:
        content = shim_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for match in re.finditer(r'"([^"]*opencode\.exe)"', content, flags=re.IGNORECASE):
        raw_target = match.group(1)
        expanded = re.sub(
            r"%~?dp0%?",
            lambda _m: str(shim_dir) + os.sep,
            raw_target,
            flags=re.IGNORECASE,
        )
        target = Path(os.path.normpath(expanded))
        if target.is_file():
            return target
    return None


def discover_opencode_binary(configured: str = "opencode") -> str | None:
    """Resolve OpenCode CLI, bypassing Windows `.cmd`/`.bat` shims when possible.

    Unwrapping to `opencode.exe` avoids `cmd.exe`'s 8,191-char command-line limit
    and metacharacter/newline mangling on long or multi-line prompts.
    """
    raw = (configured or "opencode").strip() or "opencode"
    candidate = Path(raw).expanduser()
    has_sep = os.sep in raw or (os.altsep is not None and os.altsep in raw)
    if has_sep or candidate.is_file():
        if not candidate.is_file():
            return None
        if os.name == "nt" and candidate.suffix.lower() in (".cmd", ".bat"):
            unwrapped = _unwrap_windows_opencode_shim(candidate)
            if unwrapped is not None:
                return str(unwrapped)
        return str(candidate)

    found = shutil.which(raw)
    if found:
        found_path = Path(found)
        if os.name == "nt" and found_path.suffix.lower() in (".cmd", ".bat"):
            unwrapped = _unwrap_windows_opencode_shim(found_path)
            if unwrapped is not None:
                return str(unwrapped)
        return found

    if os.name == "nt" and raw.lower() in (
        "opencode",
        "opencode.exe",
        "opencode.cmd",
    ):
        app_data = os.getenv("APPDATA", "").strip()
        if app_data:
            fallback = (
                Path(app_data)
                / "npm"
                / "node_modules"
                / "@opencode"
                / "cli"
                / "bin"
                / "opencode.exe"
            )
            if fallback.is_file():
                return str(fallback)
    return None


def discover_antigravity_binary(configured: str = "agy") -> str | None:
    """Resolve the Antigravity CLI executable (`agy` / `agy.exe`)."""
    raw = (configured or "agy").strip()
    if not raw:
        raw = "agy"
    candidate = Path(raw).expanduser()
    has_sep = os.sep in raw or (os.altsep is not None and os.altsep in raw)
    if has_sep or candidate.is_file():
        return str(candidate) if candidate.is_file() else None
    found = shutil.which(raw)
    if found:
        return found
    if os.name == "nt" and raw.lower() in ("agy", "agy.exe"):
        fallback = Path.home() / ".gemini" / "bin" / "agy.exe"
        if fallback.is_file():
            return str(fallback)
    return None


def summarize_antigravity_line(line: str) -> tuple[str, bool]:
    """Parse one NDJSON stdout line from `agy -p --output-format stream-json`.

    Matches Antigravity CLI v1.6.x schema: `event` in
    `{"init", "step_update", "result", "error"}`.
    Returns `(display_text, is_error_event)`.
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

    event = str(payload.get("event") or payload.get("type") or "").lower()
    if event == "init":
        return "", False
    if event == "error":
        return _extract_error_message(
            payload.get("error") or payload.get("message"), stripped
        ), True
    if event == "step_update":
        su = payload.get("step_update")
        if not isinstance(su, dict):
            return "", False
        if su.get("error"):
            return _extract_error_message(su.get("error"), stripped), True
        step_type = str(su.get("step_type") or "").strip()
        state = str(su.get("state") or "").strip()
        if step_type == "agent_response":
            return str(su.get("text_delta") or "").strip(), False
        if step_type in ("", "user_input", "system_message"):
            return "", False
        tool_name = str(su.get("tool_name") or su.get("tool") or "").strip()
        label = tool_name or step_type
        is_err = state.upper() in ("ERROR", "FAILED")
        return (f"[{label}] {state}" if state else f"[{label}]"), is_err
    if event == "result":
        res = payload.get("result")
        if not isinstance(res, dict):
            return "", False
        status = str(res.get("status") or "").strip().upper()
        if status and status != "SUCCESS":
            err = res.get("error") or res.get("message") or res.get("response")
            return _extract_error_message(
                err, f"Antigravity result status: {status}"
            ), True
        return f"[result] {status or 'SUCCESS'}", False
    if "message" in payload:
        return str(payload["message"]).strip(), False
    return "", False


def extract_antigravity_response(stdout_lines: list[str]) -> str:
    """Return final response text from `agy --output-format stream-json` stdout."""
    result_text: str | None = None
    deltas: list[str] = []
    for raw_line in stdout_lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        event = str(payload.get("event") or "").lower()
        if event == "result" and isinstance(payload.get("result"), dict):
            resp = payload["result"].get("response")
            if isinstance(resp, str) and resp.strip():
                result_text = resp.strip()
        elif event == "step_update" and isinstance(payload.get("step_update"), dict):
            su = payload["step_update"]
            if str(su.get("step_type") or "") == "agent_response":
                delta = su.get("text_delta")
                if isinstance(delta, str) and delta:
                    deltas.append(delta)
    if result_text is not None:
        return result_text
    if deltas:
        return "".join(deltas).strip()
    return "\n".join(stdout_lines)


def _run_streaming_cli(
    *,
    worker_name: str,
    label: str,
    cmd: list[str],
    model: str,
    worktree_path: Path,
    timeout_seconds: int,
    idle_timeout_seconds: int | None,
    line_summarizer: Callable[[str], tuple[str, bool]],
    output_formatter: Callable[[list[str]], str] | None = None,
    on_log: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> RunResult:
    """Run a streaming JSONL coding CLI with cancel, idle-timeout, and quota abort."""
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
                summary, is_err = line_summarizer(line)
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
            error=truncate_tail(f"Failed to launch {label}: {exc}", 1000),
            model=model,
            worker=worker_name,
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
        min(idle_timeout_seconds, timeout_seconds)
        if idle_timeout_seconds is not None and idle_timeout_seconds > 0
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
            timeout_msg = f"{label} timed out after {timeout_seconds}s"
            break
        with state_lock:
            idle_for = now - last_output_at
        if idle_limit is not None and idle_for >= idle_limit:
            _kill_process_tree(proc)
            timed_out = True
            timeout_msg = f"{label} stalled (no output for {idle_limit}s)"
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

    raw_output = (
        output_formatter(stdout_lines)
        if output_formatter is not None
        else "\n".join(stdout_lines)
    )
    combined_stdout = "\n".join(stdout_lines)
    combined_stderr = "\n".join(stderr_lines)
    combined_err_signals = "\n".join([*err_snapshot, *early_snapshot, combined_stderr])
    combined_all = f"{combined_err_signals}\n{combined_stdout}"

    if was_cancelled:
        return RunResult(
            status="error",
            output=truncate_tail(raw_output, 2000),
            error="Cancelled by request",
            cancelled=True,
            first_byte_seen=saw_first_byte,
            model=model,
            worker=worker_name,
        )

    if timed_out:
        return RunResult(
            status="error",
            output=truncate_tail(raw_output, 3000),
            error=timeout_msg,
            timed_out=True,
            first_byte_seen=saw_first_byte,
            model=model,
            worker=worker_name,
        )

    if early_quota:
        return RunResult(
            status="quota_exceeded",
            output=truncate_tail(raw_output, 2000),
            error=truncate_tail(
                combined_err_signals.strip() or "Quota exceeded mid-run",
                1000,
            ),
            retry_after_seconds=parse_retry_after(combined_err_signals),
            first_byte_seen=saw_first_byte,
            model=model,
            worker=worker_name,
        )

    if returncode == 0 and not err_snapshot:
        return RunResult(
            status="ok",
            output=truncate_tail(raw_output, 4000),
            first_byte_seen=saw_first_byte,
            model=model,
            worker=worker_name,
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
            output=truncate_tail(raw_output, 2000),
            error=truncate_tail(
                combined_err_signals.strip() or f"Exit {returncode}: quota exceeded",
                1000,
            ),
            retry_after_seconds=parse_retry_after(hint_text),
            first_byte_seen=saw_first_byte,
            model=model,
            worker=worker_name,
        )

    detail = (
        "\n".join(err_snapshot).strip()
        or combined_stderr.strip()
        or f"{label} exited with code {returncode}"
    )
    return RunResult(
        status="error",
        output=truncate_tail(raw_output, 2000),
        error=truncate_tail(detail, 1500),
        first_byte_seen=saw_first_byte,
        model=model,
        worker=worker_name,
    )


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
        return discover_opencode_binary(self.binary)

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
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
            lines = (proc.stdout or proc.stderr or "").strip().splitlines()
            version = lines[0] if lines else "unknown"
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
        return _run_streaming_cli(
            worker_name=self.name,
            label="OpenCode",
            cmd=cmd,
            model=model,
            worktree_path=worktree_path,
            timeout_seconds=timeout_seconds,
            idle_timeout_seconds=self.idle_timeout_seconds,
            line_summarizer=summarize_opencode_line,
            on_log=on_log,
            cancel_event=cancel_event,
        )


_SANDBOX_SAFETY_PREAMBLE = (
    "[Safety boundaries]\n"
    "Work strictly inside this worktree. Never run `git push`, `gh`, "
    "`npm publish`, `cargo publish`, deploy, send external messages, or read "
    "secrets/credentials outside the repository.\n\n"
)


class AntigravityAdapter(WorkerAdapter):
    """Runs Antigravity CLI (`agy`) headlessly with `--output-format stream-json`."""

    name = "antigravity"

    def __init__(
        self,
        binary: str = "agy",
        idle_timeout_seconds: int | None = None,
        sandbox: bool = False,
    ) -> None:
        self.binary = binary
        self.idle_timeout_seconds = idle_timeout_seconds
        self.sandbox = sandbox

    @property
    def capabilities(self) -> WorkerCapabilities:
        return WorkerCapabilities(
            supports_cancel=True,
            supports_pre_first_byte_failover=True,
            supports_resume=False,
        )

    def resolve_binary(self) -> str | None:
        return discover_antigravity_binary(self.binary)

    def is_available(self) -> tuple[bool, str]:
        exe = self.resolve_binary()
        if not exe:
            return (
                False,
                (
                    f"'{self.binary}' not found in PATH or ~/.gemini/bin/agy.exe. "
                    "Install Antigravity CLI or set `antigravity.binary` in slim_mesh.yaml."
                ),
            )
        try:
            proc = subprocess.run(
                [exe, "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
            lines = (proc.stdout or proc.stderr or "").strip().splitlines()
            version = lines[0] if lines else "unknown"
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
                error=(
                    f"Antigravity CLI '{self.binary}' not found in PATH or "
                    "~/.gemini/bin/agy.exe."
                ),
                model=model,
                worker=self.name,
            )

        effective_prompt = (
            f"{_SANDBOX_SAFETY_PREAMBLE}{prompt}" if self.sandbox else prompt
        )
        mode_flags = (
            ["--mode", "accept-edits", "--sandbox", "--disable-slash-commands"]
            if self.sandbox
            else ["--dangerously-skip-permissions"]
        )
        cmd = [
            exe,
            "-p",
            effective_prompt,
            "--model",
            model,
            "--output-format",
            "stream-json",
            *mode_flags,
            "--no-server",
        ]
        return _run_streaming_cli(
            worker_name=self.name,
            label="Antigravity",
            cmd=cmd,
            model=model,
            worktree_path=worktree_path,
            timeout_seconds=timeout_seconds,
            idle_timeout_seconds=self.idle_timeout_seconds,
            line_summarizer=summarize_antigravity_line,
            output_formatter=extract_antigravity_response,
            on_log=on_log,
            cancel_event=cancel_event,
        )


def discover_cli_binary(configured: str) -> str | None:
    """Resolve a CLI by configured path or executable name."""
    raw = (configured or "").strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    has_sep = os.sep in raw or (os.altsep is not None and os.altsep in raw)
    if has_sep or candidate.is_file():
        return str(candidate) if candidate.is_file() else None
    return shutil.which(raw)


def _probe_cli_version(binary: str, args: list[str], label: str) -> tuple[bool, str]:
    exe = discover_cli_binary(binary)
    if not exe:
        return False, f"'{binary}' not found on PATH."
    try:
        proc = subprocess.run(
            [exe, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        lines = (proc.stdout or proc.stderr or "").strip().splitlines()
        version = lines[0] if lines else "unknown"
        if proc.returncode == 0:
            return True, f"{exe} ({version})"
        return False, f"{exe} returned exit {proc.returncode}: {version}"
    except Exception as exc:
        return False, f"Failed to probe {label}: {exc}"


def summarize_plain_cli_line(line: str) -> tuple[str, bool]:
    """Keep non-structured CLI output available for logs and result text."""
    return line.strip(), False


def summarize_codex_line(line: str) -> tuple[str, bool]:
    """Summarize one JSONL event from `codex exec --json`."""
    stripped = line.strip()
    if not stripped:
        return "", False
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return stripped, False
    if not isinstance(payload, dict):
        return "", False

    event = str(payload.get("type") or "").lower()
    if event in ("error", "turn.failed"):
        return _extract_error_message(
            payload.get("error") or payload.get("message"),
            stripped,
        ), True
    if event == "item.completed":
        item = payload.get("item")
        if not isinstance(item, dict):
            return "", False
        item_type = str(item.get("type") or "").lower()
        if item_type == "agent_message":
            return str(item.get("text") or "").strip(), False
        if item_type == "command_execution":
            command = str(item.get("command") or "").strip()
            return (f"[command] {command}" if command else "[command]"), False
    if event == "turn.completed":
        return "[turn] completed", False
    return "", False


def extract_codex_response(stdout_lines: list[str]) -> str:
    """Extract completed assistant messages from Codex JSONL output."""
    messages: list[str] = []
    for line in stdout_lines:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or payload.get("type") != "item.completed":
            continue
        item = payload.get("item")
        if (
            isinstance(item, dict)
            and item.get("type") == "agent_message"
            and isinstance(item.get("text"), str)
            and item["text"].strip()
        ):
            messages.append(item["text"].strip())
    return "\n".join(messages) if messages else "\n".join(stdout_lines)


class GitHubCopilotAdapter(WorkerAdapter):
    """Runs GitHub Copilot CLI headlessly in the task worktree."""

    name = "github_copilot"

    def __init__(
        self,
        binary: str = "copilot",
        idle_timeout_seconds: int | None = None,
    ) -> None:
        self.binary = binary
        self.idle_timeout_seconds = idle_timeout_seconds

    @property
    def capabilities(self) -> WorkerCapabilities:
        return WorkerCapabilities(supports_cancel=True)

    def resolve_binary(self) -> str | None:
        return discover_cli_binary(self.binary)

    def is_available(self) -> tuple[bool, str]:
        return _probe_cli_version(self.binary, ["version"], "GitHub Copilot CLI")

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
                model=model,
                worker=self.name,
            )
        exe = self.resolve_binary()
        if not exe:
            return RunResult(
                status="error",
                error=f"GitHub Copilot CLI '{self.binary}' not found on PATH.",
                model=model,
                worker=self.name,
            )

        cmd = [exe, "--model", model]
        if model == "fusion":
            cmd.extend(["--fusion-tier", "standard"])
        cmd.extend(
            [
                "--allow-all-tools",
                "-p",
                f"{_SANDBOX_SAFETY_PREAMBLE}{prompt}",
            ]
        )
        return _run_streaming_cli(
            worker_name=self.name,
            label="GitHub Copilot",
            cmd=cmd,
            model=model,
            worktree_path=worktree_path,
            timeout_seconds=timeout_seconds,
            idle_timeout_seconds=self.idle_timeout_seconds,
            line_summarizer=summarize_plain_cli_line,
            on_log=on_log,
            cancel_event=cancel_event,
        )


class CodexAdapter(WorkerAdapter):
    """Runs OpenAI Codex CLI with workspace-write sandboxing."""

    name = "codex"

    def __init__(
        self,
        binary: str = "codex",
        idle_timeout_seconds: int | None = None,
    ) -> None:
        self.binary = binary
        self.idle_timeout_seconds = idle_timeout_seconds

    @property
    def capabilities(self) -> WorkerCapabilities:
        return WorkerCapabilities(supports_cancel=True)

    def resolve_binary(self) -> str | None:
        return discover_cli_binary(self.binary)

    def is_available(self) -> tuple[bool, str]:
        return _probe_cli_version(self.binary, ["--version"], "Codex CLI")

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
                model=model,
                worker=self.name,
            )
        exe = self.resolve_binary()
        if not exe:
            return RunResult(
                status="error",
                error=f"Codex CLI '{self.binary}' not found on PATH.",
                model=model,
                worker=self.name,
            )

        cmd = [
            exe,
            "exec",
            "--model",
            model,
            "--sandbox",
            "workspace-write",
            "--ask-for-approval",
            "never",
            "--json",
            f"{_SANDBOX_SAFETY_PREAMBLE}{prompt}",
        ]
        return _run_streaming_cli(
            worker_name=self.name,
            label="Codex",
            cmd=cmd,
            model=model,
            worktree_path=worktree_path,
            timeout_seconds=timeout_seconds,
            idle_timeout_seconds=self.idle_timeout_seconds,
            line_summarizer=summarize_codex_line,
            output_formatter=extract_codex_response,
            on_log=on_log,
            cancel_event=cancel_event,
        )
