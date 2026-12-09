import hashlib
import subprocess
from pathlib import Path

import pytest

from segdata_spec.errors import DirtyTree, PublishRefused
from segdata_spec.git import (
    Publishable,
    clean_git_state,
    is_tracked,
    on_remote,
    probe_git,
    probe_repo,
    publishable_repo,
)


def _run(cwd: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603
        ["git", "-c", "commit.gpgsign=false", *args],  # noqa: S607
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def _head(repo: Path) -> str:
    result = subprocess.run(  # noqa: S603
        ["git", "rev-parse", "HEAD"],  # noqa: S607
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _repo_with_remote(tmp_path: Path) -> tuple[Path, str]:
    """A repo whose ``origin/main`` holds the returned sha."""
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    work.mkdir()
    _run(tmp_path, "init", "--bare", "-b", "main", str(origin))
    _run(work, "init", "-b", "main")
    _run(work, "config", "user.name", "t")
    _run(work, "config", "user.email", "t@example.com")
    _run(work, "remote", "add", "origin", str(origin))
    (work / "f.txt").write_text("one")
    _run(work, "add", "f.txt")
    _run(work, "commit", "-m", "one")
    _run(work, "push", "-u", "origin", "main")
    return work, _head(work)


def test_on_remote_is_true_for_a_sha_on_a_remote_branch(tmp_path):
    work, pushed = _repo_with_remote(tmp_path)
    assert on_remote(work, pushed) is True


def test_on_remote_is_false_for_a_sha_only_on_a_local_branch(tmp_path):
    work, _ = _repo_with_remote(tmp_path)
    (work / "g.txt").write_text("two")
    _run(work, "add", "g.txt")
    _run(work, "commit", "-m", "two")
    assert on_remote(work, _head(work)) is False


def test_on_remote_is_false_for_a_sha_the_repository_does_not_know(tmp_path):
    work, _ = _repo_with_remote(tmp_path)
    assert on_remote(work, "0123456789abcdef0123456789abcdef01234567") is False


def test_on_remote_is_false_outside_a_git_checkout(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert on_remote(plain, "0123456789abcdef0123456789abcdef01234567") is False


def test_probe_git_reports_dirty_and_pushed(tmp_path):
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    work.mkdir()
    _run(tmp_path, "init", "--bare", "-b", "main", str(origin))
    _run(work, "init", "-b", "main")
    _run(work, "config", "user.name", "t")
    _run(work, "config", "user.email", "t@example.com")
    _run(work, "remote", "add", "origin", str(origin))
    tracked = work / "f.txt"
    tracked.write_text("one")
    _run(work, "add", "f.txt")
    _run(work, "commit", "-m", "one")
    _run(work, "push", "-u", "origin", "main")

    state = probe_git(work)
    assert (state.dirty, state.pushed) == (False, True)
    assert len(state.sha) == 40

    (work / "untracked.txt").write_text("x")
    assert probe_git(work).dirty is False

    tracked.write_text("two")
    assert probe_git(work).dirty is True

    _run(work, "commit", "-am", "two")
    local = probe_git(work)
    assert (local.dirty, local.pushed) == (False, False)


def _repo_with_lock(tmp_path: Path) -> tuple[Path, str]:
    """A pushed repo holding a committed ``uv.lock``; returns it and the lock's sha256."""
    work, _ = _repo_with_remote(tmp_path)
    (work / "uv.lock").write_bytes(b"lock-bytes")
    _run(work, "add", "uv.lock")
    _run(work, "commit", "-m", "lock")
    _run(work, "push")
    return work, hashlib.sha256(b"lock-bytes").hexdigest()


def test_publishable_repo_returns_git_state_and_lock_hash_for_a_clean_pushed_repo(tmp_path):
    work, lock = _repo_with_lock(tmp_path)
    nested = work / "pkg" / "src"
    nested.mkdir(parents=True)

    repo = publishable_repo(nested)

    assert isinstance(repo, Publishable)
    assert (repo.git.dirty, repo.git.pushed) == (False, True)
    assert repo.git.sha == _head(work)
    assert repo.uv_lock_sha256 == lock


def _make_dirty(work: Path) -> None:
    (work / "f.txt").write_text("changed")


def _make_unpushed(work: Path) -> None:
    (work / "g.txt").write_text("two")
    _run(work, "add", "g.txt")
    _run(work, "commit", "-m", "two")


@pytest.mark.parametrize(
    ("spoil", "keyword"),
    [
        (_make_dirty, "uncommitted"),
        (_make_unpushed, "not contained in any remote branch"),
    ],
    ids=["dirty", "unpushed"],
)
def test_publishable_repo_refuses_an_unpublishable_tree(tmp_path, spoil, keyword):
    work, _ = _repo_with_lock(tmp_path)
    spoil(work)

    with pytest.raises(PublishRefused, match=keyword):
        publishable_repo(work)


def test_publishable_repo_refuses_a_missing_uv_lock(tmp_path, monkeypatch):
    work, _ = _repo_with_remote(tmp_path)
    (work / "uv.lock").write_bytes(b"lock-bytes")
    # find_repo_root requires the lock, so a lock deleted after the root is found models the gap.
    monkeypatch.setattr("segdata_spec.git.find_repo_root", lambda _start: work)
    (work / "uv.lock").unlink()

    with pytest.raises(PublishRefused, match="no uv.lock"):
        publishable_repo(work)


def test_publishable_repo_raises_when_no_root_holds_git_and_uv_lock(tmp_path):
    with pytest.raises(FileNotFoundError, match="uv.lock"):
        publishable_repo(tmp_path)


def test_clean_git_state_returns_head_for_a_clean_unpushed_repo_without_a_lock_check(tmp_path):
    work, _ = _repo_with_lock(tmp_path)
    _make_unpushed(work)
    nested = work / "pkg"
    nested.mkdir()

    state = clean_git_state(nested)

    assert state.sha == _head(work)
    assert state.pushed is False


def test_clean_git_state_refuses_a_modified_tracked_file(tmp_path):
    work, _ = _repo_with_lock(tmp_path)
    _make_dirty(work)

    with pytest.raises(DirtyTree, match="uncommitted"):
        clean_git_state(work)


def test_clean_git_state_accepts_a_tracked_input(tmp_path):
    work, _ = _repo_with_lock(tmp_path)

    state = clean_git_state(work, inputs=[work / "f.txt"])

    assert state.sha == _head(work)


@pytest.mark.parametrize("where", ["untracked_in_repo", "outside_repo"])
def test_clean_git_state_refuses_an_input_that_is_not_a_tracked_file_of_the_repo(tmp_path, where):
    work, _ = _repo_with_lock(tmp_path)
    path = (work if where == "untracked_in_repo" else tmp_path) / "cfg.yaml"
    path.write_text("x")

    with pytest.raises(DirtyTree, match="cfg.yaml"):
        clean_git_state(work, inputs=[path])


def test_is_tracked_follows_a_committed_symlink_as_a_repo_file_not_its_target(tmp_path):
    work, _ = _repo_with_lock(tmp_path)
    target = tmp_path / "elsewhere.yaml"
    target.write_text("x")
    (work / "cfg.yaml").symlink_to(target)
    _run(work, "add", "cfg.yaml")
    _run(work, "commit", "-m", "link")

    assert is_tracked(work, work / "cfg.yaml") is True


@pytest.mark.parametrize(
    ("tracked_names", "queried", "expected"),
    [
        (["a[b].csv"], "a[b].csv", True),
        (["ab.csv"], "a[b].csv", False),
        (["ab.csv"], "*.csv", False),
    ],
    ids=["tracked-bracket-name", "bracket-name-not-matching-glob-sibling", "star-not-a-glob"],
)
def test_is_tracked_reads_glob_characters_literally(tmp_path, tracked_names, queried, expected):
    work, _ = _repo_with_lock(tmp_path)
    for name in tracked_names:
        (work / name).write_text("x")
        _run(work, "add", "--", name)
    _run(work, "commit", "-m", "files")
    (work / queried).write_text("y")

    assert is_tracked(work, work / queried) is expected


@pytest.mark.parametrize(
    "error",
    [subprocess.TimeoutExpired(cmd="git", timeout=10), OSError("no git")],
    ids=["timeout", "oserror"],
)
def test_is_tracked_is_false_when_git_cannot_answer(tmp_path, monkeypatch, error):
    work, _ = _repo_with_lock(tmp_path)

    def _raise(*_args, **_kwargs):
        raise error

    monkeypatch.setattr("segdata_spec.git.subprocess.run", _raise)

    assert is_tracked(work, work / "f.txt") is False


def test_probe_repo_returns_a_dirty_unpushed_state_without_refusing(tmp_path):
    work, lock = _repo_with_lock(tmp_path)
    (work / "f.txt").write_text("changed")
    nested = work / "pkg"
    nested.mkdir()

    state = probe_repo(nested)

    assert state.git.dirty is True
    assert state.git.sha == _head(work)
    assert state.uv_lock_sha256 == lock
