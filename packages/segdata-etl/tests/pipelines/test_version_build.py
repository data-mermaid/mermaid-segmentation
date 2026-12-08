"""Tests for ``kedro run --pipelines=version_build``: a dataset version resolved from pool parts."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from kedro_run import run_pipeline, unwrapped
from pool.test_seed import DATASET, publish_pool, repo  # noqa: F401
from pool.test_selection import config
from pool.test_stage import FAMILY, REPO, SOURCE, labels_table
from s3_fake import FakeS3

from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import SchemaValidationError
from segdata_spec.stage import stage_registry


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> FakeS3:
    client = FakeS3()
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: client)
    return client


def _publish_registry(s3: FakeS3, tmp_path: Path) -> str:
    """Stage and publish a label registry and no part; return its ingest_id."""
    stage = tmp_path / "stage"
    registry, _ = stage_registry(
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        labels=labels_table(),
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        created_at=datetime.now(UTC),
        repo=REPO,
    )
    publish_pool(s3, stage)
    return registry.ingest_id


def _run(tmp_path: Path) -> BaseException:
    """Run version_build on ``sel.yaml``; return the error it raised, unwrapped."""
    params = {
        "selection": "sel.yaml",
        "stage_dir": str(tmp_path / "new"),
        "cache_dir": str(tmp_path / "cache"),
    }
    with pytest.raises(Exception) as caught:
        run_pipeline("version_build", params)
    return unwrapped(caught.value)


def test_a_selection_resolving_no_part_is_refused_before_the_registry_is_fetched(
    repo: Path,  # noqa: F811
    s3: FakeS3,
    tmp_path: Path,
) -> None:
    _publish_registry(s3, tmp_path)
    (repo / "sel.yaml").write_text(
        yaml.safe_dump(config(dataset=DATASET, policy="latest", labels_ingest=None))
    )

    error = _run(tmp_path)

    assert isinstance(error, SchemaValidationError)
    assert "resolves no pool part" in str(error)
    registry_files = [
        key
        for _, _, key, _ in s3.ops("get")
        if key.startswith(f"pool/{FAMILY}/_labels/") and not key.endswith("/ingest.json")
    ]
    assert registry_files == []
    assert not (tmp_path / "new").exists()


def test_a_pinned_group_the_exclusions_file_rejects_is_refused(
    repo: Path,  # noqa: F811
    s3: FakeS3,
    tmp_path: Path,
) -> None:
    labels_ingest = _publish_registry(s3, tmp_path)
    (repo / "excl.csv").write_text("source_id,kind,reason\n2,rejected,why\n")
    (repo / "sel.yaml").write_text(
        yaml.safe_dump(
            config(
                dataset=DATASET,
                pinned={"s2": "20261206-0000000"},
                labels_ingest=labels_ingest,
                exclusions="excl.csv",
            )
        )
    )

    error = _run(tmp_path)

    assert isinstance(error, ValueError)
    assert "pinned groups ['s2'] are excluded by excl.csv" in str(error)
    assert not (tmp_path / "new").exists()
