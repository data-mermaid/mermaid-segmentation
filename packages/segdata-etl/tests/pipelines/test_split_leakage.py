"""``kedro run --pipelines=split_leakage``: a split file checked against a pinned coralnet version."""

from __future__ import annotations

from pathlib import Path

import pytest
from kedro_run import run_pipeline, unwrapped
from s3_fake import FakeS3
from splits.conftest import FixtureCache, images_table
from splits.test_leakage import IMAGE_ROWS

from segdata_etl.pipelines.split_leakage.nodes import LeakageFound

CSVS = {"leakage_per_source.csv", "leakage_pairs.csv", "leakage_split_groups.csv"}


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FixtureCache:
    """A cache holding every table, behind an empty bucket."""
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda: FakeS3())
    return FixtureCache(cache_dir=tmp_path / "cache", repo_dir=tmp_path)


def _params(cache: FixtureCache, split_file: Path, out_dir: Path) -> dict[str, str]:
    pin = cache.dataset("coralnet", "20261120-aaaaaaa", images=images_table(IMAGE_ROWS))
    return {
        "split_file": str(split_file),
        "coralnet_version": pin.version,
        "coralnet_manifest_sha256": pin.manifest_sha256,
        "cache_dir": str(cache.cache_dir),
        "out_dir": str(out_dir),
    }


def test_a_run_without_split_file_names_the_missing_param(cache, tmp_path):
    # Every other param is given: Kedro builds the datasets in no fixed order.
    params = _params(cache, tmp_path / "coralnet.csv", tmp_path / "out")
    del params["split_file"]

    with pytest.raises(Exception) as caught:  # noqa: PT011 - Kedro may wrap the dataset error
        run_pipeline("split_leakage", params)

    assert str(unwrapped(caught.value)) == (
        "SplitFileDataset needs `path`; set its runtime param with kedro run --params "
        "(see conf/base/catalog.yml)"
    )


def test_a_leaking_split_writes_the_report_csvs_then_fails(cache, tmp_path):
    split_file = tmp_path / "coralnet.csv"
    split_file.write_text("group,split\ns1,train\ns2,val\ns3,val\ns4,test\n")
    out_dir = tmp_path / "out"

    with pytest.raises(LeakageFound):
        run_pipeline("split_leakage", _params(cache, split_file, out_dir))

    assert {path.name for path in out_dir.iterdir()} == CSVS


def test_a_clean_split_writes_the_report_csvs_and_succeeds(cache, tmp_path):
    split_file = tmp_path / "coralnet.csv"
    split_file.write_text("group,split\ns1,train\ns2,train\ns3,train\ns4,test\n")
    out_dir = tmp_path / "out"

    run_pipeline("split_leakage", _params(cache, split_file, out_dir))

    assert {path.name for path in out_dir.iterdir()} == CSVS
