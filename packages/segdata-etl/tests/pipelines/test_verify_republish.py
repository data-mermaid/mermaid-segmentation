"""``kedro run --pipelines=verify_republish``: two staged versions compared, the verdicts printed."""

from __future__ import annotations

from pathlib import Path

import pytest
from kedro_run import run_pipeline
from pool.test_seed import NEW, OLD, images_table, points_table, stage_source
from pool.test_verify import SORTED_IMAGES, SORTED_POINTS
from s3_fake import FakeS3

from segdata_etl.pipelines.verify_republish.nodes import TablesDiffer
from segdata_spec.manifest import Pin


@pytest.fixture(autouse=True)
def _empty_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda: FakeS3())


def _params(tmp_path: Path, old: Pin, new: Pin) -> dict[str, str]:
    return {
        "dataset": old.name,
        "old_version": old.version,
        "old_manifest_sha256": old.manifest_sha256,
        "new_version": new.version,
        "new_manifest_sha256": new.manifest_sha256,
        "stage_dir": str(tmp_path / "stage"),
        "cache_dir": str(tmp_path / "cache"),
    }


def test_a_differing_table_prints_its_verdict_then_fails(tmp_path, capsys):
    stage = tmp_path / "stage"
    old = stage_source(stage, OLD, images_table(SORTED_IMAGES), points_table(SORTED_POINTS))
    changed = [("a", 3, 6, 1), ("a", 5, 5, 1), ("b", 1, 1, 1)]
    new = stage_source(stage, NEW, images_table(SORTED_IMAGES), points_table(changed))

    with pytest.raises(TablesDiffer, match="points.parquet"):
        run_pipeline("verify_republish", _params(tmp_path, old, new))

    assert "points.parquet: differs (only_old=1 only_new=1)" in capsys.readouterr().out.splitlines()
