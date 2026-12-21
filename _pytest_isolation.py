"""Repository-wide pytest isolation guards (R0.4 Step 5G).

These guards are test-only. Production runtime code is not modified.

Goals
-----
1. Tests must never mutate repository runtime state (lessons, audit logs,
   session context, caches, databases, journals, generated artefacts).
2. Tests must never reach a real network endpoint, including loopback.
3. Tests must never launch unexpected subprocesses, shell commands, Git push,
   or daemons.

Tests that genuinely need a local test server or a subprocess must opt in via
the ``allow_test_server`` / ``allow_subprocess`` fixtures.
"""

from __future__ import annotations

import atexit
import builtins
import importlib
import io
import os
import shlex
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest

REPO_ROOT = Path(__file__).resolve().parent
CORE_DIR = REPO_ROOT / "multi-agent-ai-system"
ARCHITECT_DIR = REPO_ROOT / "architect"

# ---------------------------------------------------------------------------
# Hardening baseline
# ---------------------------------------------------------------------------

# Never let imports write bytecode caches into the repository during tests.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

for _path in (REPO_ROOT, CORE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# Session-scoped scratch root used for import-time runtime paths (for example
# monitor_server's module-level CollabBus).  Per-test fixtures narrow this
# further to pytest's tmp_path.
SESSION_ROOT = Path(tempfile.mkdtemp(prefix="mesh-test-session-"))
SESSION_HOME = SESSION_ROOT / "core"
SESSION_REPO = SESSION_ROOT / "repo"
SESSION_HOME.mkdir(parents=True, exist_ok=True)
SESSION_REPO.mkdir(parents=True, exist_ok=True)

_REPO_WORKSPACE_CONFIG = CORE_DIR / "workspace_config.yaml"
if _REPO_WORKSPACE_CONFIG.is_file():
    # Tests must read an explicit path, never resolve a possibly-missing
    # MULTI_AGENT_HOME/workspace_config.yaml.
    WORKSPACE_CONFIG_SOURCE = SESSION_HOME / "workspace_config.yaml"
    shutil.copy2(_REPO_WORKSPACE_CONFIG, WORKSPACE_CONFIG_SOURCE)
else:  # pragma: no cover - repository is expected to contain this file
    WORKSPACE_CONFIG_SOURCE = _REPO_WORKSPACE_CONFIG

_ENV_OVERRIDES = {
    "MULTI_AGENT_HOME": str(SESSION_HOME),
    "MULTI_AGENT_REPO": str(SESSION_REPO),
    "COLLAB_BACKEND": "sqlite",
    "PYTHONDONTWRITEBYTECODE": "1",
    "ANONYMIZED_TELEMETRY": "False",
}
_TRACKED_ENV = tuple(_ENV_OVERRIDES) + (
    "MESH_DB_PATH",
    "COLLAB_POSTGRES_DSN",
    "COLLAB_POSTGRES_URL",
)
_ORIGINAL_ENV = {key: os.environ.get(key) for key in _TRACKED_ENV}

for _key, _value in _ENV_OVERRIDES.items():
    os.environ[_key] = _value
for _key in ("COLLAB_POSTGRES_DSN", "COLLAB_POSTGRES_URL"):
    os.environ.pop(_key, None)


def _restore_environment() -> None:
    for key, value in _ORIGINAL_ENV.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@atexit.register
def _cleanup_session_root() -> None:
    _restore_environment()
    shutil.rmtree(SESSION_ROOT, ignore_errors=True)


# ---------------------------------------------------------------------------
# Network default-deny
# ---------------------------------------------------------------------------


class NetworkAccessBlockedError(RuntimeError):
    """Raised when a test attempts unauthorized real network access."""


def _normalise_host(host: Any) -> str:
    if isinstance(host, bytes):
        host = host.decode("ascii", "ignore")
    text = str(host).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    text = text.removesuffix(".")
    return text.lower()


def _normalise_port(port: Any, scheme: str = "") -> int | None:
    if port is None:
        return {"http": 80, "https": 443}.get(scheme.lower())
    try:
        return int(port)
    except (TypeError, ValueError):
        return None


class _NetworkPolicy:
    def __init__(self) -> None:
        self.endpoints: set[tuple[str, int]] = set()
        # Sockets bound/listened by this process (e.g. asyncio's Windows
        # self-pipe socketpair, or a test's own loopback listener). Connecting
        # to one of these can never reach a live external service.
        self.listeners: set[tuple[str, int]] = set()
        self.listener_ports: set[int] = set()

    def record_listener(self, host: Any, port: Any) -> None:
        normalised_port = _normalise_port(port)
        if normalised_port is None:
            return
        self.listeners.add((_normalise_host(host), normalised_port))
        self.listener_ports.add(normalised_port)

    def allows_listener(self, host: Any, port: Any) -> bool:
        normalised_host = _normalise_host(host)
        normalised_port = _normalise_port(port)
        if normalised_port is None:
            return False
        if (normalised_host, normalised_port) in self.listeners:
            return True
        is_loopback = normalised_host in {
            "localhost",
            "::1",
        } or normalised_host.startswith("127.")
        return is_loopback and normalised_port in self.listener_ports

    def allow(self, host: Any, port: Any) -> None:
        normalised_host = _normalise_host(host)
        normalised_port = _normalise_port(port)
        if not normalised_host or normalised_port is None:
            raise ValueError(f"Invalid test-server endpoint: {host!r}:{port!r}")
        self.endpoints.add((normalised_host, normalised_port))

    def allows(self, host: Any, port: Any, scheme: str = "") -> bool:
        normalised_host = _normalise_host(host)
        normalised_port = _normalise_port(port, scheme)
        if not normalised_host or normalised_port is None:
            return False
        return (normalised_host, normalised_port) in self.endpoints

    def allows_host(self, host: Any) -> bool:
        normalised_host = _normalise_host(host)
        return any(normalised_host == allowed for allowed, _ in self.endpoints)


_ACTIVE_NETWORK_POLICY: _NetworkPolicy | None = None

_ORIGINAL_SOCKET_CONNECT = socket.socket.connect
_ORIGINAL_SOCKET_BIND = socket.socket.bind
_ORIGINAL_SOCKET_LISTEN = socket.socket.listen
_ORIGINAL_SOCKET_CONNECT_EX = socket.socket.connect_ex
_ORIGINAL_SOCKET_SENDTO = socket.socket.sendto
_ORIGINAL_GETADDRINFO = socket.getaddrinfo
_ORIGINAL_GETHOSTBYNAME = socket.gethostbyname
_ORIGINAL_GETHOSTBYNAME_EX = socket.gethostbyname_ex
_ORIGINAL_HTTP_CONNECT = socket.socket.connect  # alias for readability
_ORIGINAL_HTTPLIB_CONNECT = None
_ORIGINAL_HTTPSLIB_CONNECT = None
_ORIGINAL_REQUESTS_REQUEST = None
_ORIGINAL_HTTPX_SEND = None
_ORIGINAL_ASYNC_HTTPX_SEND = None


def _network_policy() -> _NetworkPolicy:
    if _ACTIVE_NETWORK_POLICY is None:
        # Fail closed if a guard is invoked outside the fixture window.
        return _NetworkPolicy()
    return _ACTIVE_NETWORK_POLICY


def _blocked_endpoint(
    host: Any, port: Any, operation: str
) -> NetworkAccessBlockedError:
    return NetworkAccessBlockedError(
        f"Blocked unauthorized network access ({operation}) to "
        f"{_normalise_host(host)}:{port}. Use allow_test_server(host, port) "
        "for an explicitly isolated test server."
    )


def _check_socket_address(address: Any, operation: str) -> None:
    if isinstance(address, tuple) and address:
        host = address[0]
        port = address[1] if len(address) > 1 else None
        policy = _network_policy()
        if not policy.allows(host, port) and not policy.allows_listener(host, port):
            raise _blocked_endpoint(host, port, operation)


def _record_listening_socket(sock: socket.socket) -> None:
    try:
        bound = sock.getsockname()
    except OSError:
        return
    if isinstance(bound, tuple) and len(bound) >= 2:
        _network_policy().record_listener(bound[0], bound[1])


def _guarded_socket_bind(self: socket.socket, address: Any) -> Any:
    result = _ORIGINAL_SOCKET_BIND(self, address)
    _record_listening_socket(self)
    return result


def _guarded_socket_listen(self: socket.socket, backlog: Any = None) -> Any:
    _record_listening_socket(self)
    if backlog is None:
        return _ORIGINAL_SOCKET_LISTEN(self)
    return _ORIGINAL_SOCKET_LISTEN(self, backlog)


def _guarded_socket_connect(self: socket.socket, address: Any) -> Any:
    if getattr(self, "family", None) == getattr(socket, "AF_UNIX", object()):
        return _ORIGINAL_SOCKET_CONNECT(self, address)
    _check_socket_address(address, "socket.connect")
    return _ORIGINAL_SOCKET_CONNECT(self, address)


def _guarded_socket_connect_ex(self: socket.socket, address: Any) -> Any:
    if getattr(self, "family", None) == getattr(socket, "AF_UNIX", object()):
        return _ORIGINAL_SOCKET_CONNECT_EX(self, address)
    _check_socket_address(address, "socket.connect_ex")
    return _ORIGINAL_SOCKET_CONNECT_EX(self, address)


def _guarded_socket_sendto(self: socket.socket, data: Any, *args: Any) -> Any:
    address = args[-1] if args else None
    if isinstance(address, tuple) and address:
        _check_socket_address(address, "socket.sendto")
    return _ORIGINAL_SOCKET_SENDTO(self, data, *args)


def _guarded_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
    if host not in (
        None,
        "",
        b"",
        "0.0.0.0",
        "::",
        b"0.0.0.0",
        b"::",
    ) and not _network_policy().allows_host(host):
        raise _blocked_endpoint(host, port, "socket.getaddrinfo")
    return _ORIGINAL_GETADDRINFO(host, port, *args, **kwargs)


def _guarded_gethostbyname(host: Any) -> Any:
    if not _network_policy().allows_host(host):
        raise _blocked_endpoint(host, None, "socket.gethostbyname")
    return _ORIGINAL_GETHOSTBYNAME(host)


def _guarded_gethostbyname_ex(host: Any) -> Any:
    if not _network_policy().allows_host(host):
        raise _blocked_endpoint(host, None, "socket.gethostbyname_ex")
    return _ORIGINAL_GETHOSTBYNAME_EX(host)


def _guarded_requests_request(
    self: Any, method: str, url: Any, *args: Any, **kwargs: Any
) -> Any:
    parsed = urlparse(str(url))
    if not _network_policy().allows(parsed.hostname or "", parsed.port, parsed.scheme):
        raise _blocked_endpoint(parsed.hostname or "", parsed.port, "requests")
    return _ORIGINAL_REQUESTS_REQUEST(self, method, url, *args, **kwargs)


def _is_in_process_http_transport(client: Any) -> bool:
    transport = getattr(client, "_transport", None)
    if transport is None:
        return False
    module = type(transport).__module__ or ""
    name = type(transport).__name__
    return module.startswith(
        ("starlette.testclient", "httpx._transports.asgi", "httpx._transports.mock")
    ) or name in {"ASGITransport", "_TestClientTransport", "MockTransport"}


def _guarded_httpx_send(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
    if _is_in_process_http_transport(self):
        return _ORIGINAL_HTTPX_SEND(self, request, *args, **kwargs)
    url = request.url
    if not _network_policy().allows(url.host, url.port, url.scheme):
        raise _blocked_endpoint(url.host, url.port, "httpx")
    return _ORIGINAL_HTTPX_SEND(self, request, *args, **kwargs)


async def _guarded_async_httpx_send(
    self: Any, request: Any, *args: Any, **kwargs: Any
) -> Any:
    if _is_in_process_http_transport(self):
        return await _ORIGINAL_ASYNC_HTTPX_SEND(self, request, *args, **kwargs)
    url = request.url
    if not _network_policy().allows(url.host, url.port, url.scheme):
        raise _blocked_endpoint(url.host, url.port, "httpx.AsyncClient")
    return await _ORIGINAL_ASYNC_HTTPX_SEND(self, request, *args, **kwargs)


def _guarded_http_connect(self: Any) -> Any:
    if not _network_policy().allows(self.host, self.port):
        raise _blocked_endpoint(self.host, self.port, "http.client")
    return _ORIGINAL_HTTPLIB_CONNECT(self)


def _guarded_https_connect(self: Any) -> Any:
    if not _network_policy().allows(self.host, self.port):
        raise _blocked_endpoint(self.host, self.port, "https.client")
    return _ORIGINAL_HTTPSLIB_CONNECT(self)


@pytest.fixture(autouse=True)
def block_external_network(monkeypatch: pytest.MonkeyPatch) -> Iterable[_NetworkPolicy]:
    """Deny every real network connection unless explicitly allowlisted."""
    global _ACTIVE_NETWORK_POLICY
    global _ORIGINAL_HTTPLIB_CONNECT, _ORIGINAL_HTTPSLIB_CONNECT
    global _ORIGINAL_REQUESTS_REQUEST, _ORIGINAL_HTTPX_SEND, _ORIGINAL_ASYNC_HTTPX_SEND

    policy = _NetworkPolicy()
    _ACTIVE_NETWORK_POLICY = policy

    monkeypatch.setattr(socket.socket, "connect", _guarded_socket_connect)
    monkeypatch.setattr(socket.socket, "bind", _guarded_socket_bind)
    monkeypatch.setattr(socket.socket, "listen", _guarded_socket_listen)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_socket_connect_ex)
    monkeypatch.setattr(socket.socket, "sendto", _guarded_socket_sendto)
    monkeypatch.setattr(socket, "getaddrinfo", _guarded_getaddrinfo)
    monkeypatch.setattr(socket, "gethostbyname", _guarded_gethostbyname)
    monkeypatch.setattr(socket, "gethostbyname_ex", _guarded_gethostbyname_ex)

    try:
        import requests

        if _ORIGINAL_REQUESTS_REQUEST is None:
            _ORIGINAL_REQUESTS_REQUEST = requests.Session.request
        monkeypatch.setattr(requests.Session, "request", _guarded_requests_request)
    except ImportError:  # pragma: no cover - optional dependency
        pass

    try:
        import httpx

        if _ORIGINAL_HTTPX_SEND is None:
            _ORIGINAL_HTTPX_SEND = httpx.Client.send
        if _ORIGINAL_ASYNC_HTTPX_SEND is None:
            _ORIGINAL_ASYNC_HTTPX_SEND = httpx.AsyncClient.send
        monkeypatch.setattr(httpx.Client, "send", _guarded_httpx_send)
        monkeypatch.setattr(httpx.AsyncClient, "send", _guarded_async_httpx_send)
    except ImportError:  # pragma: no cover - optional dependency
        pass

    import http.client

    if _ORIGINAL_HTTPLIB_CONNECT is None:
        _ORIGINAL_HTTPLIB_CONNECT = http.client.HTTPConnection.connect
        _ORIGINAL_HTTPSLIB_CONNECT = http.client.HTTPSConnection.connect
    monkeypatch.setattr(http.client.HTTPConnection, "connect", _guarded_http_connect)
    monkeypatch.setattr(http.client.HTTPSConnection, "connect", _guarded_https_connect)

    yield policy
    _ACTIVE_NETWORK_POLICY = None


@pytest.fixture
def allow_test_server(block_external_network: _NetworkPolicy):
    """Allow one explicitly isolated test-server endpoint for this test."""

    def _allow(host: str, port: int) -> tuple[str, int]:
        block_external_network.allow(host, port)
        return (host, int(port))

    return _allow


# ---------------------------------------------------------------------------
# Subprocess / shell / Git push / daemon default-deny
# ---------------------------------------------------------------------------


class SubprocessBlockedError(RuntimeError):
    """Raised when a test attempts an unauthorized subprocess launch."""


def _argv_tokens(
    args: Any,
    executable: Any = None,
    shell: bool = False,
) -> list[str] | None:
    if shell:
        return None
    if isinstance(args, (str, bytes, os.PathLike)):
        text = os.fsdecode(args)
        try:
            tokens = shlex.split(text, posix=False)
        except ValueError:
            tokens = [text]
    else:
        try:
            tokens = [os.fsdecode(item) for item in args]
        except TypeError:
            tokens = [str(args)]
    if executable:
        if tokens:
            tokens[0] = os.fsdecode(executable)
        else:
            tokens = [os.fsdecode(executable)]
    cleaned = [token.strip("\"'") for token in tokens if str(token).strip()]
    return cleaned


def _normalised(tokens: Sequence[str]) -> list[str]:
    return [os.path.normcase(token).lower() for token in tokens]


def _dangerous_reason(tokens: Sequence[str] | None) -> str | None:
    if not tokens:
        return None
    normalised = _normalised(tokens)
    basenames = [os.path.basename(token) for token in normalised]

    if any(name in {"git", "git.exe"} for name in basenames) and any(
        token == "push" for token in normalised
    ):
        return "git push is not allowed during tests"

    daemon_scripts = {
        "monitor_server.py",
        "architect_daemon.py",
        "architect_mcp_server.py",
        "mcp_server.py",
        "daemon.py",
    }
    if any(name in daemon_scripts for name in basenames):
        return "daemon startup is not allowed during tests"

    daemon_executables = {
        "uvicorn",
        "uvicorn.exe",
        "gunicorn",
        "gunicorn.exe",
        "hypercorn",
        "daphne",
    }
    if any(name in daemon_executables for name in basenames):
        return "daemon/server startup is not allowed during tests"

    if (
        len(basenames) >= 2
        and basenames[0] in {"ollama", "ollama.exe"}
        and normalised[1] == "serve"
    ):
        return "daemon startup is not allowed during tests"

    return None


class _SubprocessPolicy:
    def __init__(self) -> None:
        self.approvals: list[list[str]] = []

    def allow(self, argv: Any, executable: Any = None) -> None:
        tokens = _argv_tokens(argv, executable)
        if tokens is None:
            raise ValueError("shell=True commands cannot be approved in tests")
        reason = _dangerous_reason(tokens)
        if reason:
            raise SubprocessBlockedError(reason)
        self.approvals.append(tokens)

    def allows(self, argv: Any, executable: Any = None, shell: bool = False) -> bool:
        tokens = _argv_tokens(argv, executable, shell=shell)
        if tokens is None:
            return False
        return any(_is_prefix(tokens, approved) for approved in self.approvals)


def _is_prefix(tokens: Sequence[str], approved: Sequence[str]) -> bool:
    if len(tokens) < len(approved):
        return False
    return all(
        os.path.normcase(left) == os.path.normcase(right)
        for left, right in zip(tokens, approved)
    )


_ACTIVE_SUBPROCESS_POLICY: _SubprocessPolicy | None = None
_ORIGINAL_POPEN_INIT = subprocess.Popen.__init__


def _guarded_popen_init(
    self: subprocess.Popen,
    args: Any,
    bufsize: int = -1,
    executable: Any = None,
    *popen_args: Any,
    **kwargs: Any,
) -> None:
    shell = bool(kwargs.get("shell", False))
    tokens = _argv_tokens(args, executable, shell=shell)
    reason = _dangerous_reason(tokens)
    if reason:
        raise SubprocessBlockedError(reason)
    policy = _ACTIVE_SUBPROCESS_POLICY
    if policy is None or not policy.allows(args, executable, shell=shell):
        command = tokens if tokens is not None else repr(args)
        raise SubprocessBlockedError(
            f"Unauthorized subprocess launch blocked: {command}. "
            "Use allow_subprocess([...]) for an explicitly approved command."
        )
    return _ORIGINAL_POPEN_INIT(self, args, bufsize, executable, *popen_args, **kwargs)


def _blocked_os_system(command: Any) -> int:
    raise SubprocessBlockedError("os.system() is blocked during tests")


def _blocked_os_popen(command: Any, *args: Any, **kwargs: Any) -> Any:
    raise SubprocessBlockedError("os.popen() is blocked during tests")


def _blocked_os_spawn(*args: Any, **kwargs: Any) -> Any:
    raise SubprocessBlockedError("os.spawn*/os.startfile() is blocked during tests")


@pytest.fixture(autouse=True)
def block_unexpected_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterable[_SubprocessPolicy]:
    """Deny subprocess launches unless the current test opts in explicitly."""
    global _ACTIVE_SUBPROCESS_POLICY
    policy = _SubprocessPolicy()
    _ACTIVE_SUBPROCESS_POLICY = policy

    monkeypatch.setattr(subprocess.Popen, "__init__", _guarded_popen_init)
    monkeypatch.setattr(os, "system", _blocked_os_system)
    monkeypatch.setattr(os, "popen", _blocked_os_popen)
    for name in (
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "startfile",
        "posix_spawn",
        "posix_spawnp",
    ):
        if hasattr(os, name):
            monkeypatch.setattr(os, name, _blocked_os_spawn)

    yield policy
    _ACTIVE_SUBPROCESS_POLICY = None


@pytest.fixture
def allow_subprocess(block_unexpected_subprocess: _SubprocessPolicy):
    """Approve one exact command prefix for the current test."""

    def _allow(argv: Any, executable: Any = None) -> None:
        block_unexpected_subprocess.allow(argv, executable)

    return _allow


# ---------------------------------------------------------------------------
# Repository write guard
# ---------------------------------------------------------------------------


class RepositoryWriteBlockedError(RuntimeError):
    """Raised when a test attempts to write inside the repository."""


_ACTIVE_REPO_WRITE_GUARD = False
_ORIGINAL_BUILTIN_OPEN = builtins.open
_ORIGINAL_IO_OPEN = io.open
_ORIGINAL_OS_OPEN = os.open
_ORIGINAL_OS_REPLACE = os.replace
_ORIGINAL_OS_RENAME = os.rename
_ORIGINAL_OS_REMOVE = os.remove
_ORIGINAL_OS_UNLINK = os.unlink
_ORIGINAL_OS_RMDIR = os.rmdir
_ORIGINAL_OS_MKDIR = os.mkdir
_ORIGINAL_SQLITE_CONNECT = sqlite3.connect

_DEVNULL_NAMES = {
    os.devnull,
    "nul",
    "/dev/null",
    "\\\\.\\nul",
}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def _is_within_repo(path: Any) -> bool:
    if isinstance(path, int):
        return False
    try:
        text = os.fsdecode(os.fspath(path))
    except (TypeError, ValueError):
        return False
    if text.lower() in {name.lower() for name in _DEVNULL_NAMES}:
        return False
    try:
        resolved = Path(text).resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return False
    try:
        resolved.relative_to(REPO_ROOT.resolve())
        return True
    except ValueError:
        return False


def _guard_repo_write(path: Any, operation: str) -> None:
    if _ACTIVE_REPO_WRITE_GUARD and _is_within_repo(path):
        raise RepositoryWriteBlockedError(
            f"Blocked repository write ({operation}) to {path!s}. "
            "Tests must use pytest tmp_path or the session test home."
        )


def _is_write_mode(mode: Any) -> bool:
    return any(flag in str(mode) for flag in ("w", "a", "x", "+"))


def _guarded_builtin_open(file: Any, mode: Any = "r", *args: Any, **kwargs: Any) -> Any:
    if _is_write_mode(mode):
        _guard_repo_write(file, "open")
    return _ORIGINAL_BUILTIN_OPEN(file, mode, *args, **kwargs)


def _guarded_io_open(file: Any, mode: Any = "r", *args: Any, **kwargs: Any) -> Any:
    if _is_write_mode(mode):
        _guard_repo_write(file, "io.open")
    return _ORIGINAL_IO_OPEN(file, mode, *args, **kwargs)


def _guarded_os_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> Any:
    if flags & _WRITE_FLAGS:
        _guard_repo_write(path, "os.open")
    return _ORIGINAL_OS_OPEN(path, flags, *args, **kwargs)


def _guarded_os_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
    _guard_repo_write(src, "os.replace(src)")
    _guard_repo_write(dst, "os.replace(dst)")
    return _ORIGINAL_OS_REPLACE(src, dst, *args, **kwargs)


def _guarded_os_rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
    _guard_repo_write(src, "os.rename(src)")
    _guard_repo_write(dst, "os.rename(dst)")
    return _ORIGINAL_OS_RENAME(src, dst, *args, **kwargs)


def _guarded_os_remove(path: Any, *args: Any, **kwargs: Any) -> Any:
    _guard_repo_write(path, "os.remove")
    return _ORIGINAL_OS_REMOVE(path, *args, **kwargs)


def _guarded_os_unlink(path: Any, *args: Any, **kwargs: Any) -> Any:
    _guard_repo_write(path, "os.unlink")
    return _ORIGINAL_OS_UNLINK(path, *args, **kwargs)


def _guarded_os_rmdir(path: Any, *args: Any, **kwargs: Any) -> Any:
    _guard_repo_write(path, "os.rmdir")
    return _ORIGINAL_OS_RMDIR(path, *args, **kwargs)


def _guarded_os_mkdir(path: Any, *args: Any, **kwargs: Any) -> Any:
    _guard_repo_write(path, "os.mkdir")
    return _ORIGINAL_OS_MKDIR(path, *args, **kwargs)


def _guarded_sqlite_connect(database: Any, *args: Any, **kwargs: Any) -> Any:
    if isinstance(database, (str, bytes, os.PathLike)):
        text = os.fsdecode(database)
        lowered = text.lower()
        if text != ":memory:" and not (
            lowered.startswith("file::memory:")
            or "mode=memory" in lowered
            or "mode=ro" in lowered
        ):
            _guard_repo_write(database, "sqlite3.connect")
    return _ORIGINAL_SQLITE_CONNECT(database, *args, **kwargs)


@pytest.fixture(autouse=True)
def block_repository_writes(monkeypatch: pytest.MonkeyPatch) -> Iterable[None]:
    """Fail closed on any Python-level write into the repository."""
    global _ACTIVE_REPO_WRITE_GUARD
    _ACTIVE_REPO_WRITE_GUARD = True

    monkeypatch.setattr(builtins, "open", _guarded_builtin_open)
    monkeypatch.setattr(io, "open", _guarded_io_open)
    monkeypatch.setattr(os, "open", _guarded_os_open)
    monkeypatch.setattr(os, "replace", _guarded_os_replace)
    monkeypatch.setattr(os, "rename", _guarded_os_rename)
    monkeypatch.setattr(os, "remove", _guarded_os_remove)
    monkeypatch.setattr(os, "unlink", _guarded_os_unlink)
    monkeypatch.setattr(os, "rmdir", _guarded_os_rmdir)
    monkeypatch.setattr(os, "mkdir", _guarded_os_mkdir)
    monkeypatch.setattr(sqlite3, "connect", _guarded_sqlite_connect)

    yield
    _ACTIVE_REPO_WRITE_GUARD = False


# ---------------------------------------------------------------------------
# Runtime-state redirection
# ---------------------------------------------------------------------------


def _safe_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


@pytest.fixture(scope="session", autouse=True)
def preload_runtime_state_modules() -> Iterable[None]:
    """Import stateful modules before per-test path redirection.

    Import-time constants such as governance.AUDIT_LOG_PATH are computed once;
    loading them here lets the per-test fixture patch the module globals that
    the writers read at call time.
    """
    for module_name in (
        "config_loader",
        "journal_updater",
        "self_healer",
        "memory_store",
        "rate_limit_governor",
        "context_doc_manager",
        "topology_watcher",
        "async_hybrid_orchestrator",
        "agent_frameworks_runner",
        "chroma_memory",
        "architect.governance",
        "architect.learning_engine",
        "architect.storage_manager",
        "architect.session_context",
        "architect.workspace_manager",
        "architect.workspace_context",
        "architect.project_memory",
        "architect.control_tower",
    ):
        _safe_import(module_name)
    yield


_ARCHITECT_STATE_MODULES = (
    "architect.control_tower",
    "architect.copilot_policy",
    "architect.corpus",
    "architect.discovery",
    "architect.failure_analyzer",
    "architect.governance",
    "architect.health_monitor",
    "architect.learning_engine",
    "architect.project_creator",
    "architect.project_knowledge",
    "architect.project_memory",
    "architect.registry",
    "architect.router_analytics",
    "architect.mesh_router_analytics",
    "architect.session_context",
    "architect.workspace_context",
    "architect.workspace_manager",
)

_CORE_STATE_MODULES = (
    "agent_frameworks_runner",
    "async_hybrid_orchestrator",
    "chroma_memory",
    "collab_bus",
    "config_loader",
    "context_doc_manager",
    "journal_updater",
    "mcp_bridge",
    "memory_store",
    "monitor_server",
    "rate_limit_governor",
    "self_healer",
    "system_evaluator",
    "topology_watcher",
)


def _patch_attr(
    monkeypatch: pytest.MonkeyPatch, module_name: str, attr: str, value: Any
) -> None:
    module = sys.modules.get(module_name)
    if module is not None and hasattr(module, attr):
        monkeypatch.setattr(module, attr, value)


@pytest.fixture(autouse=True)
def isolate_runtime_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    block_external_network: _NetworkPolicy,
    block_unexpected_subprocess: _SubprocessPolicy,
    block_repository_writes: None,
) -> Iterable[Path]:
    """Redirect runtime state, audit logs, caches and session files to tmp_path."""
    test_core = tmp_path / "core"
    test_arch = tmp_path / "architect"
    test_repo = tmp_path / "repo"
    for directory in (test_core, test_arch, test_repo):
        directory.mkdir(parents=True, exist_ok=True)

    # Keep an explicit workspace config in the per-test home as well, so a
    # module reload cannot resolve a missing MULTI_AGENT_HOME/workspace_config.
    if WORKSPACE_CONFIG_SOURCE.is_file():
        shutil.copy2(WORKSPACE_CONFIG_SOURCE, test_core / "workspace_config.yaml")

    # Static read-only registries are inputs, not runtime state: copy them so
    # modules redirected to test_core resolve the real model/provider data.
    for _registry_name in (
        "model_limits_registry.json",
        "model_costs_registry.json",
        "providers_registry.json",
    ):
        _registry_source = CORE_DIR / _registry_name
        if _registry_source.is_file():
            shutil.copy2(_registry_source, test_core / _registry_name)

    for key, value in {
        "MULTI_AGENT_HOME": str(test_core),
        "MULTI_AGENT_REPO": str(test_repo),
        "MESH_DB_PATH": str(test_core / "collab_mesh.db"),
        "COLLAB_BACKEND": "sqlite",
        # git_autopush's registry otherwise resolves under ~/.gemini/config.
        "AUTOPUSH_REGISTRY": str(test_core / "autopush_workspaces.json"),
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("COLLAB_POSTGRES_DSN", raising=False)
    monkeypatch.delenv("COLLAB_POSTGRES_URL", raising=False)

    # config_loader: explicit yaml path, never a missing temp MULTI_AGENT_HOME.
    config_loader = sys.modules.get("config_loader") or _safe_import("config_loader")
    if config_loader is not None:
        monkeypatch.setattr(config_loader, "BASE_DIR", test_core)
        monkeypatch.setattr(
            config_loader, "CRED_PATH", test_core / "credentials_registry.json"
        )
        monkeypatch.setattr(config_loader, "ENV_PATH", test_core / ".env")
        monkeypatch.setattr(
            config_loader,
            "WORKSPACE_CONFIG_PATH",
            test_core / "workspace_config.yaml"
            if (test_core / "workspace_config.yaml").is_file()
            else WORKSPACE_CONFIG_SOURCE,
        )
        monkeypatch.setattr(config_loader, "_workspace_config_cache", None)

    for module_name in _ARCHITECT_STATE_MODULES:
        _patch_attr(monkeypatch, module_name, "ARCHITECT_DIR", test_arch)
        _patch_attr(monkeypatch, module_name, "CORE_DIR", test_core)
        _patch_attr(monkeypatch, module_name, "REPO_ROOT", test_repo)

    for module_name in _CORE_STATE_MODULES:
        _patch_attr(monkeypatch, module_name, "BASE_DIR", test_core)

    # Per-writer path constants (module globals are read at call time).
    _patch_attr(
        monkeypatch,
        "architect.learning_engine",
        "__file__",
        test_arch / "learning_engine.py",
    )
    _patch_attr(
        monkeypatch,
        "architect.learning_engine",
        "ACCUMULATED_LESSONS_PATH",
        test_arch / "accumulated_lessons.json",
    )
    _patch_attr(
        monkeypatch,
        "architect.routing_policy",
        "COSTS_REGISTRY_PATH",
        test_core / "model_costs_registry.json",
    )
    _patch_attr(
        monkeypatch,
        "architect.storage_manager",
        "DB_PATH",
        test_core / "craft_tasks.db",
    )
    _patch_attr(
        monkeypatch,
        "architect.storage_manager",
        "CHROMA_PATH",
        test_core / "chroma_memory",
    )
    _patch_attr(
        monkeypatch,
        "architect.governance",
        "AUDIT_LOG_PATH",
        test_arch / "governance_audit.jsonl",
    )
    _patch_attr(
        monkeypatch,
        "architect.governance",
        "AUDIT_LOG_PREV",
        test_arch / "governance_audit.jsonl.prev",
    )
    _patch_attr(
        monkeypatch,
        "architect.session_context",
        "SESSION_CONTEXT_PATH",
        test_arch / "session_context.json",
    )
    _patch_attr(
        monkeypatch,
        "architect.session_context",
        "MEMORY_PATH",
        test_arch / "project_memory.json",
    )
    _patch_attr(
        monkeypatch,
        "architect.project_memory",
        "MEMORY_PATH",
        test_arch / "project_memory.json",
    )
    _patch_attr(
        monkeypatch,
        "architect.workspace_manager",
        "STATE_FILE",
        test_arch / "workspace_state.json",
    )
    _patch_attr(
        monkeypatch,
        "architect.project_creator",
        "CREATION_LOG_PATH",
        test_arch / "project_creation_log.json",
    )
    _patch_attr(
        monkeypatch, "journal_updater", "JOURNAL_PATH", test_repo / "DEV_JOURNAL.md"
    )
    _patch_attr(
        monkeypatch,
        "memory_store",
        "_DEFAULT_LESSONS_PATH",
        test_arch / "accumulated_lessons.json",
    )
    _patch_attr(
        monkeypatch, "monitor_server", "PID_PATH", test_core / "monitor_server.pid"
    )
    _patch_attr(
        monkeypatch,
        "agent_frameworks_runner",
        "RUNNER_PID_PATH",
        test_core / "agent_runner.pid",
    )
    _patch_attr(
        monkeypatch,
        "async_hybrid_orchestrator",
        "_CREDENTIALS_REGISTRY_PATH",
        test_core / "credentials_registry.json",
    )
    _patch_attr(
        monkeypatch,
        "rate_limit_governor",
        "LIMITS_PATH",
        test_core / "model_limits_registry.json",
    )
    _patch_attr(
        monkeypatch,
        "topology_watcher",
        "LIMITS_PATH",
        test_core / "model_limits_registry.json",
    )
    # collab_bus resolves its default DB path from these import-time constants
    # on some code paths; the env-based path is covered by MULTI_AGENT_HOME.
    _patch_attr(monkeypatch, "collab_bus", "DEFAULT_HOME", test_core)
    _patch_attr(
        monkeypatch, "collab_bus", "DEFAULT_DB_PATH", test_core / "collab_mesh.db"
    )
    _patch_attr(
        monkeypatch,
        "git_autopush",
        "DEFAULT_REGISTRY_PATH",
        test_core / "autopush_workspaces.json",
    )

    yield tmp_path


@pytest.fixture
def workspace_config_path() -> Path:
    """Explicit path to the workspace_config.yaml used by tests."""
    return WORKSPACE_CONFIG_SOURCE
