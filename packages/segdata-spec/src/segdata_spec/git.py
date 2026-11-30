"""Git state of the ETL repository at stage and publish time, and the refusal rules."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

from segdata_spec.errors import PublishRefused


@dataclass(frozen=True)
class GitState:
    """The state of the ETL repository at publish time."""

    sha: str
    dirty: bool
    pushed: bool


def _git(repo_dir: Path, *args: str) -> str:
    result = subprocess.run(  # noqa: S603
        ["git", "-C", str(repo_dir), *args],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def on_remote(repo_dir: Path, sha: str) -> bool:
    """Whether some remote-tracking branch contains ``sha``; False when git cannot tell.

    The attached ``=`` form keeps ``sha`` from ever being parsed as an option.
    """
    result = subprocess.run(  # noqa: S603
        ["git", "-C", str(repo_dir), "branch", "-r", f"--contains={sha}"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def probe_git(repo_dir: Path) -> GitState:
    """Read HEAD, tracked-file dirtiness and whether a remote branch contains HEAD."""
    sha = _git(repo_dir, "rev-parse", "HEAD")
    dirty = bool(_git(repo_dir, "status", "--porcelain", "--untracked-files=no"))
    pushed = on_remote(repo_dir, sha)
    return GitState(sha=sha, dirty=dirty, pushed=pushed)


def uv_lock_sha256(repo_dir: Path) -> str | None:
    """Return the hex sha256 of ``uv.lock`` in ``repo_dir``, or None when it is absent."""
    lock = repo_dir / "uv.lock"
    if not lock.is_file():
        return None
    return hashlib.sha256(lock.read_bytes()).hexdigest()


def refuse_unpublished(git: GitState) -> None:
    """Refuse a tree that is dirty or whose HEAD no remote branch contains.

    Raises:
        PublishRefused: The tree has uncommitted tracked changes or HEAD is on no remote branch.
    """
    if git.dirty:
        raise PublishRefused("working tree has uncommitted changes to tracked files")
    if not git.pushed:
        raise PublishRefused(f"HEAD {git.sha} is not contained in any remote branch")


def _refuse_unpublishable(git: GitState, repo_dir: Path) -> str:
    """Return the sha256 of ``repo_dir``'s ``uv.lock`` for a publishable tree.

    Raises:
        PublishRefused: The tree has uncommitted tracked changes, HEAD is on no remote branch, or
            ``repo_dir`` has no ``uv.lock``.
    """
    refuse_unpublished(git)
    lock = uv_lock_sha256(repo_dir)
    if lock is None:
        raise PublishRefused(f"no uv.lock in {repo_dir}")
    return lock


def find_repo_root(start: Path) -> Path:
    """Return the nearest directory at or above ``start`` holding both ``.git`` and ``uv.lock``.

    Raises:
        FileNotFoundError: No such directory exists.
    """
    for directory in (start, *start.parents):
        if (directory / ".git").exists() and (directory / "uv.lock").is_file():
            return directory
    raise FileNotFoundError(f"no git root holding uv.lock at or above {start}")


@dataclass(frozen=True)
class Publishable:
    """A repo whose tree was checked clean, pushed and locked; holding one is the proof."""

    git: GitState
    uv_lock_sha256: str


def publishable_repo(start: Path) -> Publishable:
    """Find the repo root above ``start``, probe its git state and refuse an unpublishable tree.

    Raises:
        FileNotFoundError: No repo root holding ``uv.lock`` is found.
        PublishRefused: The git tree is dirty or unpushed, or ``uv.lock`` is missing.
    """
    root = find_repo_root(start)
    git = probe_git(root)
    return Publishable(git=git, uv_lock_sha256=_refuse_unpublishable(git, root))
