"""Tests for expanded secret redaction and RotatingRedactedLogger."""

from __future__ import annotations

import io
import os
from pathlib import Path

from slim_mesh.safety import RotatingRedactedLogger, redact_text
from tests.conftest import FakeClock


def test_redact_text_scrubs_tokens_and_url_auth_queries() -> None:
    raw = (
        "gh=ghp_1234567890abcdef123456 "
        "pat=github_pat_1234567890_abcdefghijklmnop "
        "gl=glpat-abcdef1234567890 "
        "sl1=xoxb-1234567890-abcdef "
        "sl2=xoxp-1234567890-abcdef "
        "sl3=xoxa-1234567890-abcdef "
        "sl4=xoxr-1234567890-abcdef "
        "sl5=xoxs-1234567890-abcdef "
        "bearer=Bearer tok.abc.def "
        "oai=sk-1234567890abcdef1234 "
        "u1=https://example.com/api?foo=1&token=supersecret "
        "u2=http://localhost:8080/hook?api_key=mykey123 "
        "u3=wss://relay.example.com/ws?access_token=wssecret&v=1 "
        "u4=ws://127.0.0.1:9000/stream?sig=abc123 "
        "safe=https://example.com/docs?page=2&lang=en"
    )
    cleaned = redact_text(raw)
    for leak in (
        "ghp_1234567890abcdef123456",
        "github_pat_1234567890_abcdefghijklmnop",
        "glpat-abcdef1234567890",
        "xoxb-1234567890-abcdef",
        "xoxp-1234567890-abcdef",
        "xoxa-1234567890-abcdef",
        "xoxr-1234567890-abcdef",
        "xoxs-1234567890-abcdef",
        "tok.abc.def",
        "sk-1234567890abcdef1234",
        "supersecret",
        "mykey123",
        "wssecret",
        "abc123",
    ):
        assert leak not in cleaned
    assert "https://example.com/api?[REDACTED]" in cleaned
    assert "http://localhost:8080/hook?[REDACTED]" in cleaned
    assert "wss://relay.example.com/ws?[REDACTED]" in cleaned
    assert "ws://127.0.0.1:9000/stream?[REDACTED]" in cleaned
    assert "https://example.com/docs?page=2&lang=en" in cleaned


def test_rotating_redacted_logger_scrubs_and_rotates_single_backup(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    log_path = tmp_path / "logs" / "slim_mesh.log"
    logger = RotatingRedactedLogger(
        log_path,
        max_bytes=220,
        burst_limit=100,
        clock=clock,
    )

    for i in range(10):
        ok = logger.log(
            "task.dispatch",
            f"msg-{i} Bearer secret.{i} ghp_1234567890abcdef1234\nline2",
            url=f"wss://host.test/ws?token=tok{i}",
        )
        assert ok is True

    backup_path = tmp_path / "logs" / "slim_mesh.log.1"
    assert log_path.is_file()
    assert backup_path.is_file()
    assert not (tmp_path / "logs" / "slim_mesh.log.2").exists()
    assert log_path.stat().st_size <= 220
    assert backup_path.stat().st_size <= 220

    combined = log_path.read_text(encoding="utf-8") + backup_path.read_text(
        encoding="utf-8"
    )
    assert "ghp_1234567890abcdef1234" not in combined
    assert "secret." not in combined
    assert "tok" not in combined
    assert "wss://host.test/ws?[REDACTED]" in combined
    assert all("\r" not in line for line in combined.splitlines())

    if os.name != "nt":
        assert (log_path.stat().st_mode & 0o777) == 0o600
        assert (backup_path.stat().st_mode & 0o777) == 0o600


def test_rotating_redacted_logger_burst_drop_and_recovery(tmp_path: Path) -> None:
    clock = FakeClock()
    log_path = tmp_path / "burst.log"
    logger = RotatingRedactedLogger(
        log_path,
        max_bytes=4096,
        burst_limit=2,
        burst_window_seconds=1.0,
        clock=clock,
    )

    assert logger.log("ev", "one") is True
    assert logger.log("ev", "two") is True
    assert logger.log("ev", "three") is False
    assert logger.log("ev", "four") is False
    assert logger.dropped_count == 2

    clock.advance(1.5)
    assert logger.log("ev", "five") is True
    text = log_path.read_text(encoding="utf-8")
    assert "logger.burst_recovered dropped=2" in text
    assert "five" in text
    assert "three" not in text
    assert "four" not in text


def test_rotating_redacted_logger_failure_safe_disables_after_one_warning(
    tmp_path: Path, monkeypatch
) -> None:
    stderr_buf = io.StringIO()
    log_path = tmp_path / "fail.log"
    logger = RotatingRedactedLogger(log_path, clock=FakeClock(), stderr=stderr_buf)

    def _boom(_self, _data: bytes) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(RotatingRedactedLogger, "_write_bytes", _boom)

    assert logger.log("ev", "first") is False
    assert logger.disabled is True
    assert logger.log("ev", "second") is False
    warnings = [ln for ln in stderr_buf.getvalue().splitlines() if ln.strip()]
    assert len(warnings) == 1
    assert "disabling diagnostic log" in warnings[0]
