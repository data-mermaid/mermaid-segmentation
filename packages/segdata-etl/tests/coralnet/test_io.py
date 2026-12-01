"""Tests for the I/O helpers: parquet writes, the ibis CSV reader and version tags."""

from __future__ import annotations

import re
import subprocess

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from s3_fake import FakeS3

from segdata_etl.datasets.coralnet.io import (
    _git_short_sha,
    compute_version_tag,
    read_csv_via_ibis,
    write_parquet_deterministic,
)

_PAIR_SCHEMA = pa.schema([pa.field("k", pa.int32()), pa.field("v", pa.string())])


def test_write_parquet_deterministic_stores_rows_in_primary_key_order(tmp_path):
    out = tmp_path / "nested" / "dir" / "pairs.parquet"
    df = pd.DataFrame({"v": ["a", "b", "c", "d"], "k": [2, 1, 2, 1]})

    write_parquet_deterministic(df, out, _PAIR_SCHEMA, ("k",))

    # Ties keep their input order (a before c, b before d).
    assert pq.read_table(out).to_pylist() == [
        {"k": 1, "v": "b"},
        {"k": 1, "v": "d"},
        {"k": 2, "v": "a"},
        {"k": 2, "v": "c"},
    ]


class _StubTable:
    def __init__(self, df: pd.DataFrame):
        self._df = df

    def execute(self) -> pd.DataFrame:
        return self._df


class _StubCon:
    """Stands in for the ibis connection: returns a table from ``read_csv``."""

    def __init__(self, result: pd.DataFrame):
        self._result = result
        self.calls: list[tuple[str, dict]] = []

    def read_csv(self, uri: str, **kwargs):
        self.calls.append((uri, kwargs))
        return _StubTable(self._result)


def test_read_csv_via_ibis_returns_none_for_a_missing_object_without_reading():
    con = _StubCon(pd.DataFrame())

    assert read_csv_via_ibis(con, FakeS3(), "bkt", "p/s1/annotations.csv") is None
    assert con.calls == []


def _git(repo, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def git_repo(tmp_path, monkeypatch):
    """A one-commit git repo, entered as the working directory."""
    for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(var, raising=False)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "first", "--no-gpg-sign")
    monkeypatch.chdir(repo)
    return repo


@pytest.fixture
def outside_git(tmp_path, monkeypatch):
    """A directory no git repository contains, entered as the working directory."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    monkeypatch.delenv("GIT_DIR", raising=False)
    work = tmp_path / "plain"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def test_git_short_sha_returns_the_head_prefix(git_repo):
    sha = _git_short_sha()

    assert re.fullmatch(r"[0-9a-f]{7,}", sha)
    assert _git(git_repo, "rev-parse", "HEAD").startswith(sha)


def test_git_short_sha_is_none_outside_a_repository(outside_git):
    assert _git_short_sha() is None


def test_compute_version_tag_is_the_date_and_the_head_sha(git_repo):
    tag = compute_version_tag()

    date, sha = tag.split("_")
    assert re.fullmatch(r"\d{8}", date)
    assert _git(git_repo, "rev-parse", "HEAD").startswith(sha)


def test_compute_version_tag_ends_in_nogit_outside_a_repository(outside_git):
    assert re.fullmatch(r"\d{8}_nogit", compute_version_tag())
