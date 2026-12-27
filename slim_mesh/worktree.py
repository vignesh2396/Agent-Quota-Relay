"""Isolated git worktree lifecycle, test gate, diff viewer, merge & discard."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

from slim_mesh.safety import check_dangerous_command, truncate_tail


@dataclass(frozen=True)
class WorktreeInfo:
    repo_root: Path
    base_branch: str
    branch_name: str
    worktree_path: Path


@dataclass(frozen=True)
class TestGateResult:
    passed: bool
    returncode: int
    output: str


@dataclass(frozen=True)
class CommitResult:
    has_changes: bool
    diff_stat: str
    commit_sha: str


@dataclass(frozen=True)
class MergeResult:
    merged: bool
    message: str


_REPO_LOCKS_GUARD = threading.Lock()
_REPO_LOCKS: dict[Path, threading.RLock] = {}


def _get_repo_lock(repo_root: Path) -> threading.RLock:
    key = repo_root.resolve()
    with _REPO_LOCKS_GUARD:
        lock = _REPO_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _REPO_LOCKS[key] = lock
        return lock


def _run_git(
    args: list[str], cwd: Path, timeout: int = 30
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


_WORKTREE_DIR_NAME = ".mesh_worktrees"
_EXCLUDE_ENTRY = f"{_WORKTREE_DIR_NAME}/"
_NOTES_DIR_NAME = ".slim_mesh"
_NOTES_EXCLUDE_ENTRY = f"{_NOTES_DIR_NAME}/"
_EXCLUDED_WORKTREE_PATTERNS = frozenset(
    {
        _WORKTREE_DIR_NAME,
        f"{_WORKTREE_DIR_NAME}/",
        f"/{_WORKTREE_DIR_NAME}",
        f"/{_WORKTREE_DIR_NAME}/",
    }
)


def _resolve_info_exclude_path(repo_root: Path) -> Path | None:
    proc = _run_git(
        ["rev-parse", "--git-path", "info/exclude"], cwd=repo_root, timeout=10
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    raw = Path(proc.stdout.strip())
    return raw if raw.is_absolute() else (repo_root / raw).resolve()


def ensure_local_exclude(
    repo_root: Path,
    pattern: str = _EXCLUDE_ENTRY,
) -> bool:
    """Idempotently add `.mesh_worktrees/` to the repo's local git info/exclude."""
    exclude_path = _resolve_info_exclude_path(repo_root)
    if exclude_path is None:
        return False
    try:
        exclude_path.parent.mkdir(parents=True, exist_ok=True)
        existing = (
            exclude_path.read_text(encoding="utf-8", errors="replace")
            if exclude_path.exists()
            else ""
        )
        if any(
            line.strip() in _EXCLUDED_WORKTREE_PATTERNS
            for line in existing.splitlines()
        ):
            return False
        prefix = "" if (not existing or existing.endswith("\n")) else "\n"
        with exclude_path.open("a", encoding="utf-8") as fh:
            fh.write(f"{prefix}{pattern}\n")
        return True
    except OSError:
        return False


def _remove_empty_worktree_root(wt_root: Path) -> bool:
    """Remove `.mesh_worktrees/` only if it exists and is completely empty."""
    if wt_root.name != _WORKTREE_DIR_NAME or not wt_root.is_dir():
        return False
    try:
        wt_root.rmdir()
        return True
    except OSError:
        return False


def get_repo_snapshot(repo_path: Path | str) -> tuple[str, str]:
    """Return `(head_sha, tracked_status_porcelain)` for containment checks."""
    repo_root = Path(repo_path)
    head_proc = _run_git(["rev-parse", "HEAD"], cwd=repo_root, timeout=10)
    if head_proc.returncode != 0:
        return "", ""
    status_proc = _run_git(
        ["status", "--porcelain", "--untracked-files=no"],
        cwd=repo_root,
        timeout=10,
    )
    status_out = status_proc.stdout.strip() if status_proc.returncode == 0 else ""
    return head_proc.stdout.strip(), status_out


def get_worktree_progress(worktree_path: Path | str) -> tuple[str, str]:
    """Return `(status_short, diff_stat)` inside a task worktree for handoff."""
    wt = Path(worktree_path)
    if not wt.is_dir():
        return "", ""
    status_proc = _run_git(["status", "--short"], cwd=wt, timeout=10)
    status_txt = status_proc.stdout.strip() if status_proc.returncode == 0 else ""
    diff_proc = _run_git(["diff", "--stat"], cwd=wt, timeout=10)
    diff_txt = diff_proc.stdout.strip() if diff_proc.returncode == 0 else ""
    return truncate_tail(status_txt, 800), truncate_tail(diff_txt, 800)


def resolve_repo_root(repo_path: Path | str) -> Path:
    candidate = Path(repo_path).expanduser().resolve()
    if not candidate.exists():
        raise FileNotFoundError(f"Repository path does not exist: {candidate}")
    proc = _run_git(["rev-parse", "--show-toplevel"], cwd=candidate, timeout=10)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise ValueError(f"Not a git repository: {candidate}")
    return Path(proc.stdout.strip()).resolve()


def resolve_base_branch(repo_root: Path, requested: str = "") -> str:
    if requested.strip():
        return requested.strip()
    proc = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root, timeout=10)
    branch = proc.stdout.strip()
    if proc.returncode == 0 and branch and branch != "HEAD":
        return branch
    return "HEAD"


def _branch_exists(repo_root: Path, branch_name: str) -> bool:
    proc = _run_git(
        ["show-ref", "--verify", "--quiet", f"refs/heads/{branch_name}"],
        cwd=repo_root,
        timeout=10,
    )
    return proc.returncode == 0


def create_task_worktree(
    repo_path: Path | str,
    task_id: str,
    base_branch: str = "",
) -> WorktreeInfo:
    """Create (or reuse) an isolated worktree on branch mesh/<task_id>."""
    repo_root = resolve_repo_root(repo_path)
    with _get_repo_lock(repo_root):
        resolved_base = resolve_base_branch(repo_root, base_branch)
        branch_name = f"mesh/{task_id}"
        ensure_local_exclude(repo_root)
        wt_root = repo_root / _WORKTREE_DIR_NAME
        wt_path = wt_root / task_id
        wt_root.mkdir(parents=True, exist_ok=True)

        # Reuse existing worktree on retry/resume so partial edits survive.
        if wt_path.exists() and (wt_path / ".git").exists():
            return WorktreeInfo(
                repo_root=repo_root,
                base_branch=resolved_base,
                branch_name=branch_name,
                worktree_path=wt_path,
            )

        if wt_path.exists():
            shutil.rmtree(wt_path, ignore_errors=True)
            _run_git(["worktree", "prune"], cwd=repo_root, timeout=15)

        if _branch_exists(repo_root, branch_name):
            proc = _run_git(
                ["worktree", "add", str(wt_path), branch_name],
                cwd=repo_root,
                timeout=20,
            )
        else:
            proc = _run_git(
                ["worktree", "add", "-b", branch_name, str(wt_path), resolved_base],
                cwd=repo_root,
                timeout=20,
            )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            if wt_path.exists():
                shutil.rmtree(wt_path, ignore_errors=True)
            _run_git(["worktree", "prune"], cwd=repo_root, timeout=15)
            _remove_empty_worktree_root(wt_root)
            raise RuntimeError(f"Failed to create git worktree for {task_id}: {detail}")

        return WorktreeInfo(
            repo_root=repo_root,
            base_branch=resolved_base,
            branch_name=branch_name,
            worktree_path=wt_path,
        )


def run_test_gate(
    worktree_path: Path | str,
    test_cmd: str,
    timeout_seconds: int = 120,
) -> TestGateResult:
    """Execute a verification test command safely inside the task worktree."""
    cmd = (test_cmd or "").strip()
    if not cmd:
        return TestGateResult(passed=True, returncode=0, output="No test command set.")
    danger = check_dangerous_command(cmd)
    if danger:
        return TestGateResult(
            passed=False,
            returncode=-2,
            output=f"Blocked unsafe test_cmd: {danger}",
        )
    try:
        argv = shlex.split(cmd, posix=(os.name != "nt"))
        if os.name == "nt":
            argv = [
                tok[1:-1]
                if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "\"'"
                else tok
                for tok in argv
            ]
        if not argv:
            return TestGateResult(
                passed=True, returncode=0, output="No test command set."
            )
        proc = subprocess.run(
            argv,
            shell=False,
            cwd=str(worktree_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
        combined = "\n".join(
            part for part in (proc.stdout.strip(), proc.stderr.strip()) if part
        )
        return TestGateResult(
            passed=proc.returncode == 0,
            returncode=proc.returncode,
            output=truncate_tail(combined, 4000),
        )
    except subprocess.TimeoutExpired:
        return TestGateResult(
            passed=False,
            returncode=-1,
            output=f"Test gate timed out after {timeout_seconds}s",
        )
    except Exception as exc:
        return TestGateResult(
            passed=False,
            returncode=-1,
            output=truncate_tail(f"Test gate error: {exc}", 2000),
        )


def _git_commit_identity_args(worktree_path: Path) -> list[str]:
    name_proc = _run_git(["config", "user.name"], cwd=worktree_path, timeout=5)
    email_proc = _run_git(["config", "user.email"], cwd=worktree_path, timeout=5)
    args: list[str] = []
    if name_proc.returncode != 0 or not name_proc.stdout.strip():
        args.extend(["-c", "user.name=Slim Mesh"])
    if email_proc.returncode != 0 or not email_proc.stdout.strip():
        args.extend(["-c", "user.email=slim-mesh@localhost"])
    return args


def write_worktree_notes(worktree_path: Path | str, content: str) -> Path:
    """Persist structured handoff NOTES.md inside an excluded `.slim_mesh/` dir."""
    wt = Path(worktree_path)
    ensure_local_exclude(wt, pattern=_NOTES_EXCLUDE_ENTRY)
    notes_dir = wt / _NOTES_DIR_NAME
    notes_dir.mkdir(parents=True, exist_ok=True)
    notes_path = notes_dir / "NOTES.md"
    notes_path.write_text(content.strip() + "\n", encoding="utf-8")
    return notes_path


def read_worktree_notes(worktree_path: Path | str) -> str:
    """Return existing `.slim_mesh/NOTES.md` handoff notes, or empty string."""
    notes_path = Path(worktree_path) / _NOTES_DIR_NAME / "NOTES.md"
    if not notes_path.is_file():
        return ""
    try:
        return notes_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def checkpoint_worktree_changes(
    worktree_path: Path | str,
    task_id: str,
    reason: str = "periodic checkpoint",
) -> CommitResult:
    """Save WIP edits with hooks and fsmonitor disabled so nothing is lost."""
    wt = Path(worktree_path)
    status = _run_git(
        ["-c", "core.fsmonitor=false", "status", "--porcelain"], cwd=wt, timeout=15
    )
    if status.returncode != 0 or not status.stdout.strip():
        return CommitResult(has_changes=False, diff_stat="", commit_sha="")

    add_proc = _run_git(["-c", "core.fsmonitor=false", "add", "-A"], cwd=wt, timeout=20)
    if add_proc.returncode != 0:
        detail = (add_proc.stderr or add_proc.stdout).strip()
        raise RuntimeError(f"git add checkpoint failed: {detail}")

    reason_lines = reason.strip().splitlines()
    short_reason = (reason_lines[0] if reason_lines else "checkpoint")[:64]
    identity = _git_commit_identity_args(wt)
    commit_proc = _run_git(
        [
            "-c",
            "core.fsmonitor=false",
            *identity,
            "commit",
            "--no-verify",
            "-m",
            f"slim-mesh(wip:{task_id}): {short_reason}",
        ],
        cwd=wt,
        timeout=20,
    )
    if commit_proc.returncode != 0:
        detail = (commit_proc.stderr or commit_proc.stdout).strip()
        raise RuntimeError(f"git checkpoint commit failed: {detail}")

    head_proc = _run_git(["rev-parse", "--short", "HEAD"], cwd=wt, timeout=10)
    commit_sha = head_proc.stdout.strip() if head_proc.returncode == 0 else ""
    stat_proc = _run_git(["show", "--stat", "--format=", "HEAD"], cwd=wt, timeout=15)
    diff_stat = stat_proc.stdout.strip() if stat_proc.returncode == 0 else ""
    return CommitResult(
        has_changes=True,
        diff_stat=diff_stat,
        commit_sha=commit_sha,
    )


def commit_worktree_changes(
    worktree_path: Path | str,
    task_id: str,
    title: str,
    base_branch: str = "",
) -> CommitResult:
    """Stage and commit any edits inside the task worktree on its branch."""
    wt = Path(worktree_path)
    status = _run_git(["status", "--porcelain"], cwd=wt, timeout=15)
    if status.returncode != 0:
        detail = (status.stderr or status.stdout).strip()
        raise RuntimeError(f"git status failed in worktree: {detail}")

    if status.stdout.strip():
        add_proc = _run_git(["add", "-A"], cwd=wt, timeout=20)
        if add_proc.returncode != 0:
            raise RuntimeError(f"git add failed: {add_proc.stderr.strip()}")
        title_lines = title.strip().splitlines()
        short_title = (title_lines[0] if title_lines else "task")[:72]
        identity = _git_commit_identity_args(wt)
        commit_proc = _run_git(
            [*identity, "commit", "-m", f"slim-mesh({task_id}): {short_title}"],
            cwd=wt,
            timeout=20,
        )
        if commit_proc.returncode != 0:
            detail = (commit_proc.stderr or commit_proc.stdout).strip()
            raise RuntimeError(f"git commit failed: {detail}")

    diff_ref = base_branch.strip() if base_branch.strip() else "HEAD~1"
    diff_stat_proc = _run_git(
        ["diff", "--stat", f"{diff_ref}...HEAD"], cwd=wt, timeout=15
    )
    diff_stat = diff_stat_proc.stdout.strip() if diff_stat_proc.returncode == 0 else ""

    head_proc = _run_git(["rev-parse", "--short", "HEAD"], cwd=wt, timeout=10)
    commit_sha = head_proc.stdout.strip() if head_proc.returncode == 0 else ""

    # Compare against base_branch directly when available so retries stay accurate.
    has_changes = bool(diff_stat)
    if not has_changes and base_branch.strip() and base_branch.strip() != "HEAD":
        ahead_proc = _run_git(
            ["rev-list", "--count", f"{base_branch.strip()}..HEAD"],
            cwd=wt,
            timeout=10,
        )
        if ahead_proc.returncode == 0:
            try:
                has_changes = int(ahead_proc.stdout.strip()) > 0
            except ValueError:
                has_changes = False

    return CommitResult(
        has_changes=has_changes,
        diff_stat=diff_stat,
        commit_sha=commit_sha,
    )


def get_task_diff(
    repo_path: Path | str,
    branch_name: str,
    base_branch: str = "",
    worktree_path: Path | str | None = None,
) -> str:
    """Return unified git diff for a task branch (committed + unstaged fallback)."""
    repo_root = resolve_repo_root(repo_path)
    target_base = base_branch.strip() or resolve_base_branch(repo_root)
    if branch_name and _branch_exists(repo_root, branch_name):
        proc = _run_git(
            ["diff", f"{target_base}...{branch_name}"],
            cwd=repo_root,
            timeout=20,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout
    if worktree_path:
        wt = Path(worktree_path)
        if wt.exists():
            proc = _run_git(["diff", "HEAD"], cwd=wt, timeout=20)
            if proc.returncode == 0:
                return proc.stdout
    return ""


def discard_task_worktree(
    repo_path: Path | str,
    branch_name: str = "",
    worktree_path: Path | str | None = None,
) -> None:
    """Force-remove a task worktree and delete its branch without touching main."""
    try:
        repo_root = resolve_repo_root(repo_path)
    except Exception:
        if worktree_path and Path(worktree_path).exists():
            wt = Path(worktree_path)
            shutil.rmtree(wt, ignore_errors=True)
            _remove_empty_worktree_root(wt.parent)
        return

    with _get_repo_lock(repo_root):
        if worktree_path:
            wt = Path(worktree_path)
            _run_git(
                ["worktree", "remove", "--force", str(wt)], cwd=repo_root, timeout=20
            )
            if wt.exists():
                shutil.rmtree(wt, ignore_errors=True)

        _run_git(["worktree", "prune"], cwd=repo_root, timeout=15)
        if branch_name and _branch_exists(repo_root, branch_name):
            _run_git(["branch", "-D", branch_name], cwd=repo_root, timeout=15)
        _remove_empty_worktree_root(repo_root / _WORKTREE_DIR_NAME)


def merge_branches_into_worktree(
    worktree_path: Path | str,
    branch_names: list[str],
) -> tuple[bool, list[str], str]:
    """Merge multiple subtask branches into a combine worktree cleanly.

    Returns `(all_clean, conflict_branches, summary_message)`.
    Conflicting merges are aborted so a worker model can resolve them later.
    """
    wt = Path(worktree_path)
    identity = _git_commit_identity_args(wt)
    merged: list[str] = []
    conflicts: list[str] = []
    notes: list[str] = []

    for branch in branch_names:
        name = branch.strip()
        if not name or not _branch_exists(wt, name):
            continue
        ahead = _run_git(["rev-list", "--count", f"HEAD..{name}"], cwd=wt, timeout=10)
        if ahead.returncode == 0 and ahead.stdout.strip() == "0":
            continue
        proc = _run_git(
            [*identity, "merge", "--no-ff", name, "-m", f"Merge subtask {name}"],
            cwd=wt,
            timeout=30,
        )
        if proc.returncode == 0:
            merged.append(name)
        else:
            _run_git(["merge", "--abort"], cwd=wt, timeout=15)
            conflicts.append(name)
            detail = (proc.stderr or proc.stdout).strip().splitlines()
            short_err = detail[0] if detail else "merge conflict"
            notes.append(f"{name}: {short_err}")

    if conflicts:
        parts = []
        if merged:
            parts.append(f"merged={merged}")
        parts.append(f"conflicts={'; '.join(notes)}")
        return False, conflicts, "; ".join(parts)
    if merged:
        return True, [], f"Merged subtask branches: {', '.join(merged)}"
    return True, [], "No subtask branch commits required merging."


def _format_checkout_error(target_base: str, detail: str) -> str:
    """Format a checkout failure with actionable guidance for linked worktrees."""
    base_msg = f"Failed to checkout {target_base}: {detail}"
    lower = detail.lower()
    if (
        "already used by worktree" not in lower
        and "already checked out at" not in lower
    ):
        return base_msg
    if target_base.startswith("rsi/"):
        proposal_id = target_base.removeprefix("rsi/").strip()
        if proposal_id and "/" not in proposal_id:
            return (
                f"{base_msg}. This branch is already checked out in another worktree; "
                f'for RSI proposals, use "Sync AQR →" in the RSI dashboard '
                f"(or run `rsi propose sync-agent {proposal_id}`) instead of merging here."
            )
    return (
        f"{base_msg}. This branch is already checked out in another worktree; "
        "switch that worktree off the branch or merge from inside it."
    )


def merge_task_branch(
    repo_path: Path | str,
    branch_name: str,
    worktree_path: Path | str | None = None,
    base_branch: str = "",
) -> MergeResult:
    """Merge mesh/<task_id> into base_branch cleanly and remove its worktree."""
    repo_root = resolve_repo_root(repo_path)
    with _get_repo_lock(repo_root):
        if not branch_name or not _branch_exists(repo_root, branch_name):
            return MergeResult(merged=False, message=f"Branch not found: {branch_name}")

        dirty = _run_git(
            ["status", "--porcelain", "--untracked-files=no"],
            cwd=repo_root,
            timeout=10,
        )
        if dirty.returncode == 0 and dirty.stdout.strip():
            return MergeResult(
                merged=False,
                message="Main repo has uncommitted tracked changes; commit or stash first.",
            )

        target_base = base_branch.strip()
        if target_base and target_base != "HEAD":
            co = _run_git(["checkout", target_base], cwd=repo_root, timeout=15)
            if co.returncode != 0:
                detail = (co.stderr or co.stdout).strip()
                return MergeResult(
                    merged=False,
                    message=_format_checkout_error(target_base, detail),
                )

        identity = _git_commit_identity_args(repo_root)
        merge_proc = _run_git(
            [
                *identity,
                "merge",
                "--no-ff",
                branch_name,
                "-m",
                f"Merge {branch_name}",
            ],
            cwd=repo_root,
            timeout=30,
        )
        if merge_proc.returncode != 0:
            _run_git(["merge", "--abort"], cwd=repo_root, timeout=15)
            detail = (merge_proc.stderr or merge_proc.stdout).strip()
            return MergeResult(
                merged=False, message=f"Merge failed (aborted cleanly): {detail}"
            )

        discard_task_worktree(
            repo_root, branch_name=branch_name, worktree_path=worktree_path
        )
        return MergeResult(
            merged=True,
            message=f"Merged {branch_name} into {target_base or 'HEAD'} and cleaned worktree.",
        )
