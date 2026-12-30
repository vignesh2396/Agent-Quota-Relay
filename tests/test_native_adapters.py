"""Tests for GitHub Copilot and Codex worker adapters."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from slim_mesh.config import (
    AntigravityConfig,
    MeshConfig,
    load_config,
    worker_model_specs,
)
from slim_mesh.db import MeshDB
from slim_mesh.scheduler import MeshScheduler
from slim_mesh.workers import (
    CodexAdapter,
    GitHubCopilotAdapter,
    discover_cli_binary,
    summarize_codex_line,
)


def test_discover_cli_binary_supports_explicit_paths_and_path_lookup(
    tmp_path: Path, monkeypatch
) -> None:
    binary = tmp_path / "worker.exe"
    binary.write_bytes(b"")
    assert discover_cli_binary(str(binary)) == str(binary)
    assert discover_cli_binary(str(tmp_path / "missing.exe")) is None

    monkeypatch.setattr("slim_mesh.workers.shutil.which", lambda name: f"{name}.exe")
    assert discover_cli_binary("copilot") == "copilot.exe"


def test_native_worker_models_load_and_can_be_disabled(tmp_path: Path) -> None:
    config_path = tmp_path / "slim_mesh.yaml"
    config_path.write_text(
        "db_path: ./mesh.db\n"
        "opencode:\n"
        "  models:\n"
        "    - id: opencode/test\n"
        "      free: true\n"
        "antigravity:\n"
        "  enabled: false\n"
        "github_copilot:\n"
        "  models:\n"
        "    - id: fusion\n"
        "      free: false\n"
        "codex:\n"
        "  models:\n"
        "    - id: gpt-6.2-sol\n"
        "      free: false\n",
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert worker_model_specs(config) == [
        ("opencode", "opencode/test", True),
        ("github_copilot", "fusion", False),
        ("codex", "gpt-6.2-sol", False),
    ]

    config_path.write_text(
        config_path.read_text(encoding="utf-8") + "  enabled: false\n",
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert worker_model_specs(config, ["github_copilot", "codex"]) == [
        ("github_copilot", "fusion", False),
    ]


def test_scheduler_registers_installed_native_workers(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        GitHubCopilotAdapter, "resolve_binary", lambda _self: "copilot.exe"
    )
    monkeypatch.setattr(CodexAdapter, "resolve_binary", lambda _self: "codex.exe")
    config = MeshConfig(
        db_path=tmp_path / "mesh.db",
        antigravity=AntigravityConfig(enabled=False),
    )
    scheduler = MeshScheduler(MeshDB(config.db_path), config)

    assert [adapter.name for adapter in scheduler.adapters] == [
        "opencode",
        "github_copilot",
        "codex",
    ]


def test_github_copilot_adapter_invokes_headless_model(
    tmp_path: Path, monkeypatch, allow_subprocess
) -> None:
    allow_subprocess([sys.executable])
    script = tmp_path / "fake_copilot.py"
    script.write_text("print('copilot answer')\n", encoding="utf-8")

    class _FakeCopilotAdapter(GitHubCopilotAdapter):
        def resolve_binary(self) -> str | None:
            return sys.executable

    original_popen = subprocess.Popen
    seen_commands: list[list[str]] = []

    def _patched_popen(command, **kwargs):
        seen_commands.append(list(command))
        return original_popen([command[0], str(script), *command[1:]], **kwargs)

    monkeypatch.setattr("slim_mesh.workers.subprocess.Popen", _patched_popen)
    result = _FakeCopilotAdapter().run_task(
        "make a safe change",
        "fusion",
        tmp_path,
        timeout_seconds=10,
    )

    assert result.status == "ok"
    assert result.output == "copilot answer"
    assert result.worker == "github_copilot"
    command = seen_commands[0]
    assert "--model" in command and "fusion" in command
    assert "--fusion-tier" in command and "standard" in command
    assert "--allow-all-tools" in command
    assert command[-1].endswith("make a safe change")
    assert "Never run `git push`" in command[-1]


def test_codex_adapter_parses_json_events_and_sandbox_flags(
    tmp_path: Path, monkeypatch, allow_subprocess
) -> None:
    allow_subprocess([sys.executable])
    script = tmp_path / "fake_codex.py"
    script.write_text(
        "import json\n"
        "print(json.dumps({'type': 'item.completed', 'item': "
        "{'type': 'agent_message', 'text': 'codex answer'}}))\n",
        encoding="utf-8",
    )

    class _FakeCodexAdapter(CodexAdapter):
        def resolve_binary(self) -> str | None:
            return sys.executable

    original_popen = subprocess.Popen
    seen_commands: list[list[str]] = []

    def _patched_popen(command, **kwargs):
        seen_commands.append(list(command))
        return original_popen([command[0], str(script), *command[1:]], **kwargs)

    monkeypatch.setattr("slim_mesh.workers.subprocess.Popen", _patched_popen)
    result = _FakeCodexAdapter().run_task(
        "make a safe change",
        "gpt-6.2-sol",
        tmp_path,
        timeout_seconds=10,
    )

    assert result.status == "ok"
    assert result.output == "codex answer"
    assert result.worker == "codex"
    command = seen_commands[0]
    assert command[1] == "exec"
    assert "--model" in command and "gpt-6.2-sol" in command
    assert "--sandbox" in command and "workspace-write" in command
    assert "--ask-for-approval" in command and "never" in command
    assert "--json" in command
    assert "Never run `git push`" in command[-1]

    failed_event = json.dumps(
        {"type": "turn.failed", "error": {"message": "429 quota exceeded"}}
    )
    assert summarize_codex_line(failed_event) == ("429 quota exceeded", True)
