"""Shared fixtures for Slim Mesh tests."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from slim_mesh.config import (
    MeshConfig,
    ModelSpec,
    OpenCodeConfig,
    SchedulerConfig,
    ServerConfig,
)
from slim_mesh.db import MeshDB
from slim_mesh.workers import RunResult, WorkerAdapter


class FakeClock:
    """Deterministic clock for cooldown and auto-resume testing."""

    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class FakeCall:
    prompt: str
    model: str
    worktree_path: Path


class FakeWorkerAdapter(WorkerAdapter):
    """Scripted WorkerAdapter that optionally writes files inside the worktree."""

    name = "opencode"

    def __init__(
        self,
        responses: list[RunResult] | None = None,
        on_run: Callable[[FakeCall], RunResult] | None = None,
        available: tuple[bool, str] = (True, "fake-opencode 2.0.0"),
    ) -> None:
        self._responses = list(responses or [])
        self._on_run = on_run
        self._available = available
        self.calls: list[FakeCall] = []

    def is_available(self) -> tuple[bool, str]:
        return self._available

    def run_task(
        self,
        prompt: str,
        model: str,
        worktree_path: Path,
        timeout_seconds: int,
        on_log: Callable[[str], None] | None = None,
    ) -> RunResult:
        call = FakeCall(prompt=prompt, model=model, worktree_path=worktree_path)
        self.calls.append(call)
        if on_log:
            on_log(f"fake running {model}")
        if self._on_run is not None:
            return self._on_run(call)
        if self._responses:
            return self._responses.pop(0)
        return RunResult(status="ok", output="done", model=model, worker=self.name)


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def mesh_config(tmp_path: Path) -> MeshConfig:
    return MeshConfig(
        db_path=tmp_path / "slim_mesh.db",
        server=ServerConfig(host="127.0.0.1", port=8765),
        scheduler=SchedulerConfig(
            poll_seconds=0.1,
            max_retries=2,
            task_timeout_seconds=30,
            test_timeout_seconds=30,
            cooldown_base_seconds=300,
            cooldown_max_seconds=3600,
        ),
        opencode=OpenCodeConfig(
            binary="opencode",
            models=(
                ModelSpec(id="opencode/model-a", free=True),
                ModelSpec(id="opencode/model-b", free=True),
            ),
        ),
    )


@pytest.fixture
def mesh_db(mesh_config: MeshConfig, fake_clock: FakeClock) -> MeshDB:
    return MeshDB(mesh_config.db_path, clock=fake_clock)


@pytest.fixture
def git_repo(tmp_path: Path, allow_subprocess) -> Path:
    """Create a tiny isolated git repository under tmp_path."""
    allow_subprocess(["git"])
    repo = tmp_path / "sample_repo"
    repo.mkdir()

    def _git(*args: str) -> None:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.returncode == 0

    _git("init", "-b", "main")
    _git("config", "user.name", "Test User")
    _git("config", "user.email", "test@example.com")
    (repo / "hello.txt").write_text("hello\n", encoding="utf-8")
    _git("add", "hello.txt")
    _git("commit", "-m", "initial commit")
    return repo
