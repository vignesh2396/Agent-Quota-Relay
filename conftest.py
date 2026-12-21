"""Repository-root pytest isolation.

Delegates to ``_pytest_isolation`` so tests under ``tests/`` inherit the same
filesystem / network / subprocess guards.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from _pytest_isolation import (  # noqa: F401
    NetworkAccessBlockedError,
    RepositoryWriteBlockedError,
    SubprocessBlockedError,
    allow_subprocess,
    allow_test_server,
    block_external_network,
    block_repository_writes,
    block_unexpected_subprocess,
    isolate_runtime_state,
    preload_runtime_state_modules,
    workspace_config_path,
)
