"""Secret redaction and lightweight command safety checks."""

from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._\-+/=]+\b", flags=re.IGNORECASE)
_KV_SECRET_RE = re.compile(
    r"\b(apikey|api_key|token|secret|password|passwd|pwd)\s*([:=])\s*['\"]?[^\s'\"]+['\"]?",
    flags=re.IGNORECASE,
)
_KNOWN_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,})\b")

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
    """Scrub emails, Bearer tokens, API keys, and secret assignments from text."""
    if not text:
        return ""
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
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
