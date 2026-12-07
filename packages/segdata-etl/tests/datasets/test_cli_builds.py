"""``segdata pool ingest <external>`` through ``cli.main``, so each subcommand reaches its own ingest."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from s3_fake import FakeS3

from segdata_etl import cli
from segdata_spec import DATASET_BUCKET

from . import (
    test_benthos_yuval,
    test_catlin_seaview,
    test_moorea_labeled_corals,
    test_pacific_labeled_corals,
)
from .conftest import TAXONOMY_VERSION, make_repo, publish_fixture_taxonomy

_INGESTS: dict[str, Callable[[FakeS3], object]] = {
    "catlin_seaview": test_catlin_seaview._ingested,
    "moorea_labeled_corals": test_moorea_labeled_corals._ingested,
    "pacific_labeled_corals": test_pacific_labeled_corals._ingested,
    "benthos_yuval": test_benthos_yuval._ingested,
}


def _argv(dataset: str, tmp_path: Path, taxonomy_sha: str) -> list[str]:
    argv = ["pool", "ingest", dataset, "--stage-dir", str(tmp_path / "stage")]
    argv += ["--cache-dir", str(tmp_path / "cache"), "--workers", "2"]
    return argv + [
        "--taxonomy-version",
        TAXONOMY_VERSION,
        "--taxonomy-manifest-sha256",
        taxonomy_sha,
    ]


@pytest.mark.parametrize("dataset", list(_INGESTS))
def test_pool_ingest_subcommand_stages_parts_of_its_own_dataset(
    dataset: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = make_repo(tmp_path, monkeypatch)
    s3 = FakeS3()
    _INGESTS[dataset](s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    monkeypatch.setattr(cli, "make_s3_client", lambda **_kw: s3)

    assert cli.main(_argv(dataset, tmp_path, taxonomy_sha)) == 0

    pool = tmp_path / "stage" / DATASET_BUCKET / "pool"
    assert [p.name for p in pool.iterdir()] == [dataset]
    assert (pool / dataset / "_labels").is_dir()


@contextmanager
def bare_root_logger() -> Iterator[None]:
    """Detach pytest's root handlers so ``main``'s ``basicConfig`` takes effect, then restore them."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    root.handlers.clear()
    try:
        yield
    finally:
        for added in root.handlers[:]:
            root.removeHandler(added)
        root.handlers.extend(handlers)
        root.setLevel(level)


def test_pool_ingest_leaves_stdout_empty_and_logs_to_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = make_repo(tmp_path, monkeypatch)
    s3 = FakeS3()
    test_moorea_labeled_corals._ingested(s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    monkeypatch.setattr(cli, "make_s3_client", lambda **_kw: s3)

    with bare_root_logger():
        assert cli.main(_argv("moorea_labeled_corals", tmp_path, taxonomy_sha)) == 0

    captured = capsys.readouterr()
    assert captured.out == ""
    assert " INFO " in captured.err
