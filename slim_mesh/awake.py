"""Optional Windows keep-awake guard for unattended overnight queue runs."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Iterator
from contextlib import contextmanager

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _set_execution_state(flags: int) -> bool:
    if sys.platform != "win32":
        return False
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        result = kernel32.SetThreadExecutionState(flags)
        return bool(result)
    except Exception:
        return False


@contextmanager
def keep_awake(enabled: bool = True) -> Iterator[bool]:
    """Prevent system idle sleep on Windows for the duration of the block."""
    if not enabled or sys.platform != "win32":
        yield False
        return
    acquired = _set_execution_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        yield acquired
    finally:
        if acquired:
            _set_execution_state(ES_CONTINUOUS)
