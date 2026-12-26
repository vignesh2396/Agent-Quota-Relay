"""Secret redaction and lightweight command safety checks."""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._\-+/=]+\b", flags=re.IGNORECASE)
_KV_SECRET_RE = re.compile(
    r"\b(apikey|api_key|token|secret|password|passwd|pwd)\s*([:=])\s*['\"]?[^\s'\"]+['\"]?",
    flags=re.IGNORECASE,
)
_KNOWN_KEY_RE = re.compile(
    r"\b(?:"
    r"sk-[A-Za-z0-9_-]{16,}"
    r"|AIza[0-9A-Za-z_-]{20,}"
    r"|ghp_[A-Za-z0-9]{12,}"
    r"|github_pat_[A-Za-z0-9_]{16,}"
    r"|glpat-[A-Za-z0-9_-]{12,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r")\b"
)
_URL_WITH_QUERY_RE = re.compile(
    r"\b((?:https?|wss?)://[^\s'\"<>?#]+)\?([^\s'\"<>#)]+)",
    flags=re.IGNORECASE,
)
_AUTH_QUERY_PARAM_RE = re.compile(
    r"(?:^|&)(?:token|access_token|id_token|refresh_token|auth|authorization|"
    r"key|api[_-]?key|secret|client_secret|password|passwd|pwd|sig|signature|"
    r"x-amz-signature|x-amz-credential|x-amz-security-token|x-goog-signature|"
    r"code|credential|bearer|session|jwt)=",
    flags=re.IGNORECASE,
)


def _redact_url_query(match: re.Match[str]) -> str:
    base, query = match.group(1), match.group(2)
    if _AUTH_QUERY_PARAM_RE.search(query):
        return f"{base}?[REDACTED]"
    return match.group(0)


# Hermes-inspired hardline blocklist for unattended execution gates.
_DANGEROUS_COMMAND_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\brm\s+-[a-z]*r[a-z]*f?\s+(?:/|~|\$home|\*)", re.IGNORECASE),
        "recursive delete targeting root, home, or wildcard",
    ),
    (
        re.compile(r"\brm\s+-[a-z]*f[a-z]*r\s+(?:/|~|\$home|\*)", re.IGNORECASE),
        "recursive delete targeting root, home, or wildcard",
    ),
    (
        re.compile(r"\b(?:del|erase)\s+/[fqs\s]*[a-z]:\\", re.IGNORECASE),
        "recursive Windows delete targeting drive root",
    ),
    (
        re.compile(r"\b(?:rmdir|rd)\s+/[sq\s]*[a-z]:\\", re.IGNORECASE),
        "recursive Windows rmdir targeting drive root",
    ),
    (
        re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE),
        "disk format command",
    ),
    (
        re.compile(r"\bmkfs(?:\.[a-z0-9]+)?\b", re.IGNORECASE),
        "filesystem creation command",
    ),
    (
        re.compile(r"\bdd\s+if=", re.IGNORECASE),
        "raw disk write via dd",
    ),
    (
        re.compile(
            r"\bgit\s+push\b.*(?:--force(?:-with-lease)?|\s-f\b)", re.IGNORECASE
        ),
        "force git push",
    ),
    (
        re.compile(r"\bshutdown\b", re.IGNORECASE),
        "system shutdown command",
    ),
    (
        re.compile(r"\breg\s+delete\b", re.IGNORECASE),
        "Windows registry delete command",
    ),
    (
        re.compile(r":\(\)\s*\{\s*:\|:&\s*\};:"),
        "shell fork bomb",
    ),
)


def redact_text(text: str) -> str:
    """Scrub URL auth queries, emails, Bearer tokens, API keys, and secret assignments."""
    if not text:
        return ""
    cleaned = _URL_WITH_QUERY_RE.sub(_redact_url_query, text)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = _KNOWN_KEY_RE.sub("[REDACTED_KEY]", cleaned)
    return cleaned


def truncate_tail(text: str, max_chars: int = 4000) -> str:
    """Redact and keep the trailing max_chars characters of command output."""
    cleaned = redact_text(text or "")
    if len(cleaned) <= max_chars:
        return cleaned
    return f"...[truncated]\n{cleaned[-max_chars:]}"


def check_dangerous_command(cmd: str) -> str | None:
    """Return a rejection reason if cmd matches a catastrophic pattern, else None."""
    stripped = (cmd or "").strip()
    if not stripped:
        return None
    for pattern, reason in _DANGEROUS_COMMAND_PATTERNS:
        if pattern.search(stripped):
            return reason
    return None


def _fmt_log_ts(ts: float) -> str:
    try:
        return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OSError, OverflowError, ValueError):
        return f"{ts:.3f}"


def _sanitize_single_line(text: str) -> str:
    return redact_text(str(text)).replace("\r", " ").replace("\n", " ").strip()


def _chmod_private(path: Path, mode: int) -> None:
    if os.name == "nt":
        return
    try:
        os.chmod(path, mode)
    except OSError:
        pass


class RotatingRedactedLogger:
    """Bounded, single-backup, secret-redacted diagnostic file logger.

    Never raises into callers: on filesystem errors it logs one warning to
    stderr and disables further file writes.
    """

    def __init__(
        self,
        log_path: Path | str,
        *,
        max_bytes: int = 2 * 1024 * 1024,
        burst_limit: int = 50,
        burst_window_seconds: float = 1.0,
        clock: Callable[[], float] = time.time,
        stderr: TextIO | None = None,
    ) -> None:
        self.log_path = Path(log_path)
        self.backup_path = self.log_path.with_name(f"{self.log_path.name}.1")
        self.max_bytes = max(128, int(max_bytes))
        self.burst_limit = int(burst_limit)
        self.burst_window_seconds = max(0.0, float(burst_window_seconds))
        self._clock = clock
        self._stderr = stderr
        self._lock = threading.Lock()
        self._window_start: float | None = None
        self._window_count = 0
        self._dropped_pending = 0
        self._dropped_total = 0
        self._disabled = False
        self._warned = False

    @property
    def disabled(self) -> bool:
        with self._lock:
            return self._disabled

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped_total

    def _disable(self, exc: Exception) -> None:
        self._disabled = True
        if self._warned:
            return
        self._warned = True
        stream = self._stderr if self._stderr is not None else sys.stderr
        try:
            stream.write(
                f"slim_mesh: disabling diagnostic log {self.log_path}: {exc}\n"
            )
            stream.flush()
        except Exception:
            pass

    def _encode_bounded(self, line: str) -> bytes:
        encoded = (line + "\n").encode("utf-8", errors="replace")
        if len(encoded) <= self.max_bytes:
            return encoded
        suffix = b"...[truncated]\n"
        budget = max(1, self.max_bytes - len(suffix))
        clipped = encoded[:budget].decode("utf-8", errors="ignore").encode("utf-8")
        return clipped + suffix

    def _write_bytes(self, data: bytes) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        _chmod_private(self.log_path.parent, 0o700)
        if self.log_path.exists():
            current_size = self.log_path.stat().st_size
            if current_size > 0 and current_size + len(data) > self.max_bytes:
                os.replace(self.log_path, self.backup_path)
                _chmod_private(self.backup_path, 0o600)
        if os.name == "nt":
            with self.log_path.open("ab") as fh:
                fh.write(data)
        else:
            fd = os.open(
                str(self.log_path),
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o600,
            )
            try:
                os.write(fd, data)
            finally:
                os.close(fd)
            _chmod_private(self.log_path, 0o600)

    def _format_line(
        self, ts: float, level: str, event: str, message: str, fields: dict[str, Any]
    ) -> str:
        parts = [
            _fmt_log_ts(ts),
            f"[{_sanitize_single_line(level).upper() or 'INFO'}]",
            _sanitize_single_line(event),
        ]
        if message:
            parts.append(_sanitize_single_line(message))
        for key, value in fields.items():
            clean_key = _sanitize_single_line(key)
            clean_val = _sanitize_single_line(value)
            parts.append(f"{clean_key}={clean_val}")
        return " ".join(parts)

    def log(
        self,
        event: str,
        message: str = "",
        *,
        level: str = "info",
        **fields: Any,
    ) -> bool:
        """Redact and append one diagnostic line, returning False if dropped or disabled."""
        now = float(self._clock())
        with self._lock:
            if self._disabled:
                return False

            recovery_line: bytes | None = None
            if self.burst_limit > 0:
                if (
                    self._window_start is None
                    or (now - self._window_start) >= self.burst_window_seconds
                ):
                    if self._dropped_pending > 0:
                        summary = self._format_line(
                            now,
                            "warn",
                            "logger.burst_recovered",
                            "",
                            {"dropped": self._dropped_pending},
                        )
                        recovery_line = self._encode_bounded(summary)
                        self._dropped_pending = 0
                    self._window_start = now
                    self._window_count = 0
                if self._window_count >= self.burst_limit:
                    self._dropped_pending += 1
                    self._dropped_total += 1
                    return False
                self._window_count += 1

            line = self._format_line(now, level, event, message, fields)
            payload = self._encode_bounded(line)
            try:
                if recovery_line is not None:
                    self._write_bytes(recovery_line)
                self._write_bytes(payload)
            except Exception as exc:
                self._disable(exc)
                return False
            return True
