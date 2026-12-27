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

import builtins
import io
import os
import shlex
import socket
import sqlite3
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest

REPO_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Hardening baseline
# ---------------------------------------------------------------------------

# Never let imports write bytecode caches into the repository during tests.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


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
