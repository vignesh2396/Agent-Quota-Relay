"""Tests for isolated git worktrees, test gate, secret redaction, and safety checks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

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
    assert not (git_repo / ".mesh_worktrees").exists()


def test_discard_worktree_removes_branch_and_dir(git_repo: Path) -> None:
    wt = create_task_worktree(git_repo, "t_drop", base_branch="main")
    (wt.worktree_path / "temp.txt").write_text("x\n", encoding="utf-8")
    commit_worktree_changes(wt.worktree_path, "t_drop", "Temp", "main")
    discard_task_worktree(git_repo, wt.branch_name, wt.worktree_path)
    assert not wt.worktree_path.exists()
    assert not (git_repo / ".mesh_worktrees").exists()
    refs = subprocess.run(
        ["git", "branch", "--list", "mesh/t_drop"],
        cwd=str(git_repo),
        capture_output=True,
        text=True,
        check=True,
    )
    assert refs.stdout.strip() == ""


def _exclude_lines(exclude_path: Path) -> list[str]:
    content = exclude_path.read_text(encoding="utf-8", errors="replace")
    return [line.strip() for line in content.splitlines()]


def test_task_worktree_root_added_to_git_exclude_idempotently(git_repo: Path) -> None:
    exclude_path = git_repo / ".git" / "info" / "exclude"
    exclude_path.write_text("# header without newline", encoding="utf-8")
    gitignore = git_repo / ".gitignore"
    assert not gitignore.exists()

    create_task_worktree(git_repo, "t_exclude", base_branch="main")
    assert exclude_path.is_file()
    lines = _exclude_lines(exclude_path)
    assert lines[0] == "# header without newline"
    assert lines.count(".mesh_worktrees/") == 1
    assert not gitignore.exists()

    # Main repo stays completely clean (no untracked .mesh_worktrees/).
    st = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(git_repo),
        capture_output=True,
        text=True,
        check=True,
    )
    assert st.stdout.strip() == ""

    # Idempotent across subsequent tasks.
    create_task_worktree(git_repo, "t_exclude2", base_branch="main")
    assert _exclude_lines(exclude_path).count(".mesh_worktrees/") == 1

    # Alternate exclude spellings must not trigger duplicate entries.
    for existing_pattern in ("/.mesh_worktrees/", ".mesh_worktrees"):
        exclude_path.write_text(f"{existing_pattern}\n", encoding="utf-8")
        create_task_worktree(git_repo, "t_exclude3", base_branch="main")
        assert _exclude_lines(exclude_path) == [existing_pattern]


def test_discard_keeps_parent_with_sibling_then_removes_when_empty(
    git_repo: Path,
) -> None:
    wt1 = create_task_worktree(git_repo, "t_one", base_branch="main")
    wt2 = create_task_worktree(git_repo, "t_two", base_branch="main")
    wt_root = git_repo / ".mesh_worktrees"
    assert wt_root.is_dir()

    discard_task_worktree(git_repo, wt1.branch_name, wt1.worktree_path)
    assert not wt1.worktree_path.exists()
    assert wt2.worktree_path.is_dir()
    assert wt_root.is_dir()

    discard_task_worktree(git_repo, wt2.branch_name, wt2.worktree_path)
    assert not wt2.worktree_path.exists()
    assert not wt_root.exists()


def test_failed_task_worktree_creation_removes_empty_parent(git_repo: Path) -> None:
    with pytest.raises(RuntimeError):
        create_task_worktree(git_repo, "t_fail", base_branch="no-such-branch-xyz")
    assert not (git_repo / ".mesh_worktrees").exists()


def test_create_worktree_in_linked_git_worktree(git_repo: Path, tmp_path: Path) -> None:
    linked = tmp_path / "linked_repo"
    subprocess.run(
        ["git", "worktree", "add", "-b", "linked-branch", str(linked), "main"],
        cwd=str(git_repo),
        capture_output=True,
        text=True,
        check=True,
    )
    # In a linked worktree `.git` is a file, not a directory.
    assert (linked / ".git").is_file()

    wt = create_task_worktree(linked, "t_linked", base_branch="linked-branch")
    common_exclude = git_repo / ".git" / "info" / "exclude"
    assert ".mesh_worktrees/" in _exclude_lines(common_exclude)

    discard_task_worktree(linked, wt.branch_name, wt.worktree_path)
    assert not (linked / ".mesh_worktrees").exists()


def test_discard_worktree_fallback_removes_empty_parent(tmp_path: Path) -> None:
    non_repo = tmp_path / "deleted_repo"
    wt_root = non_repo / ".mesh_worktrees"
    wt_path = wt_root / "t_gone"
    wt_path.mkdir(parents=True)
    discard_task_worktree(non_repo, "mesh/t_gone", wt_path)
    assert not wt_path.exists()
    assert not wt_root.exists()


def test_merge_branches_into_worktree_clean_and_conflict(git_repo: Path) -> None:
    from slim_mesh.worktree import merge_branches_into_worktree

    wt1 = create_task_worktree(git_repo, "t_s1", base_branch="main")
    (wt1.worktree_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    commit_worktree_changes(wt1.worktree_path, "t_s1", "Add a", "main")

    wt2 = create_task_worktree(git_repo, "t_s2", base_branch="main")
    (wt2.worktree_path / "b.txt").write_text("beta\n", encoding="utf-8")
    commit_worktree_changes(wt2.worktree_path, "t_s2", "Add b", "main")

    wtc = create_task_worktree(git_repo, "t_comb", base_branch="main")
    ok, conflicts, _msg = merge_branches_into_worktree(
        wtc.worktree_path, [wt1.branch_name, wt2.branch_name]
    )
    assert ok is True and conflicts == []
    assert (wtc.worktree_path / "a.txt").read_text(encoding="utf-8") == "alpha\n"
    assert (wtc.worktree_path / "b.txt").read_text(encoding="utf-8") == "beta\n"

    # Conflicting branch aborts cleanly and reports the branch name.
    wt3 = create_task_worktree(git_repo, "t_s3", base_branch="main")
    (wt3.worktree_path / "a.txt").write_text("conflict\n", encoding="utf-8")
    commit_worktree_changes(wt3.worktree_path, "t_s3", "Conflict a", "main")

    ok2, conflicts2, _msg2 = merge_branches_into_worktree(
        wtc.worktree_path, [wt3.branch_name]
    )
    assert ok2 is False and conflicts2 == [wt3.branch_name]
    assert (wtc.worktree_path / "a.txt").read_text(encoding="utf-8") == "alpha\n"


def test_merge_task_branch_linked_worktree_error_hints(
    git_repo: Path, tmp_path: Path
) -> None:
    rsi_branch = "rsi/20261226-192206-e374"
    rsi_wt = tmp_path / "rsi_prop_wt"
    subprocess.run(
        ["git", "worktree", "add", "-b", rsi_branch, str(rsi_wt), "main"],
        cwd=str(git_repo),
        capture_output=True,
        text=True,
        check=True,
    )
    wt_rsi = create_task_worktree(git_repo, "t_rsi_hint", base_branch=rsi_branch)
    (wt_rsi.worktree_path / "r.txt").write_text("rsi change\n", encoding="utf-8")
    commit_worktree_changes(
        wt_rsi.worktree_path, "t_rsi_hint", "RSI change", rsi_branch
    )
    res_rsi = merge_task_branch(
        git_repo, wt_rsi.branch_name, wt_rsi.worktree_path, rsi_branch
    )
    assert res_rsi.merged is False
    assert f"Failed to checkout {rsi_branch}:" in res_rsi.message
    assert "Sync AQR →" in res_rsi.message
    assert "rsi propose sync-agent 20261226-192206-e374" in res_rsi.message

    other_branch = "feature/linked"
    other_wt = tmp_path / "other_wt"
    subprocess.run(
        ["git", "worktree", "add", "-b", other_branch, str(other_wt), "main"],
        cwd=str(git_repo),
        capture_output=True,
        text=True,
        check=True,
    )
    wt_other = create_task_worktree(git_repo, "t_other_hint", base_branch=other_branch)
    (wt_other.worktree_path / "o.txt").write_text("other change\n", encoding="utf-8")
    commit_worktree_changes(
        wt_other.worktree_path, "t_other_hint", "Other change", other_branch
    )
    res_other = merge_task_branch(
        git_repo, wt_other.branch_name, wt_other.worktree_path, other_branch
    )
    assert res_other.merged is False
    assert f"Failed to checkout {other_branch}:" in res_other.message
    assert "already checked out in another worktree" in res_other.message
    assert "Sync AQR" not in res_other.message
