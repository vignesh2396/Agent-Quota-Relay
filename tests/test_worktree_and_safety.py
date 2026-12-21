"""Tests for isolated git worktrees, test gate, secret redaction, and safety checks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from slim_mesh.safety import check_dangerous_command, redact_text
from slim_mesh.worktree import (
    commit_worktree_changes,
    create_task_worktree,
    discard_task_worktree,
    get_task_diff,
    merge_task_branch,
    run_test_gate,
)


def test_redact_text_scrubs_secrets() -> None:
    raw = (
        "user=dev@example.com Authorization: Bearer abc.def.ghi "
        "api_key=supersecret123 sk-1234567890abcdef1234"
    )
    cleaned = redact_text(raw)
    assert "dev@example.com" not in cleaned
    assert "abc.def.ghi" not in cleaned
    assert "supersecret123" not in cleaned
    assert "sk-1234567890abcdef1234" not in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "Bearer [REDACTED]" in cleaned


def test_check_dangerous_command_blocks_catastrophic_commands() -> None:
    assert check_dangerous_command("pytest -q") is None
    assert check_dangerous_command("rm -rf /") is not None
    assert check_dangerous_command("git push --force origin main") is not None
    assert check_dangerous_command("shutdown /s /t 0") is not None
    assert check_dangerous_command("format C:") is not None


def test_worktree_commit_diff_merge_and_dirty_guard(
    git_repo: Path, allow_subprocess
) -> None:
    allow_subprocess([sys.executable])
    wt = create_task_worktree(git_repo, "t_abc", base_branch="main")
    assert wt.branch_name == "mesh/t_abc"
    assert wt.worktree_path.exists()

    (wt.worktree_path / "hello.txt").write_text("hello world\n", encoding="utf-8")
    assert (git_repo / "hello.txt").read_text(encoding="utf-8") == "hello\n"

    gate = run_test_gate(wt.worktree_path, f'"{sys.executable}" -c "assert 1 == 1"')
    assert gate.passed is True

    bad_gate = run_test_gate(wt.worktree_path, "git push --force origin main")
    assert bad_gate.passed is False and "Blocked unsafe test_cmd" in bad_gate.output

    commit = commit_worktree_changes(wt.worktree_path, "t_abc", "Update hello", "main")
    assert commit.has_changes is True
    assert "hello.txt" in commit.diff_stat

    diff = get_task_diff(git_repo, wt.branch_name, "main", wt.worktree_path)
    assert "+hello world" in diff

    # Refuse merge if main repo has uncommitted tracked changes.
    (git_repo / "hello.txt").write_text("dirty\n", encoding="utf-8")
    blocked = merge_task_branch(git_repo, wt.branch_name, wt.worktree_path, "main")
    assert blocked.merged is False

    subprocess.run(
        ["git", "checkout", "--", "hello.txt"], cwd=str(git_repo), check=True
    )
    merged = merge_task_branch(git_repo, wt.branch_name, wt.worktree_path, "main")
    assert merged.merged is True
    assert (git_repo / "hello.txt").read_text(encoding="utf-8") == "hello world\n"
    assert not wt.worktree_path.exists()


def test_discard_worktree_removes_branch_and_dir(git_repo: Path) -> None:
    wt = create_task_worktree(git_repo, "t_drop", base_branch="main")
    (wt.worktree_path / "temp.txt").write_text("x\n", encoding="utf-8")
    commit_worktree_changes(wt.worktree_path, "t_drop", "Temp", "main")
    discard_task_worktree(git_repo, wt.branch_name, wt.worktree_path)
    assert not wt.worktree_path.exists()
    refs = subprocess.run(
        ["git", "branch", "--list", "mesh/t_drop"],
        cwd=str(git_repo),
        capture_output=True,
        text=True,
        check=True,
    )
    assert refs.stdout.strip() == ""
