"""run_sync and format_summary over a fixture version served by an in-test fake S3 client."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mermaidseg.data import PointDataset
from mermaidseg.data.config import DataSection, SyncPlan, sync_plan
from mermaidseg.data.sync import (
    RESIZED_BYTES_FACTOR,
    estimate_cache_bytes,
    estimate_row_bytes,
    format_summary,
    run_sync,
    run_table_sync,
)
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import SplitCoverageError
from segdata_spec.manifest import Pin
from segdata_spec.read import open_tables, open_version
from segdata_spec.resize import ResizeSpec
from segdata_spec.sync import DatasetSyncResult, SyncResult
from tests.mermaidseg.data.conftest import (
    FakeS3,
    ImageSpec,
    publish_points,
    publish_taxonomy_version,
)

LABELS = {5: "five"}
_RESIZE_1024 = ResizeSpec(max_edge=1024)
IMAGES = [ImageSpec("i1", group="g1"), ImageSpec("i2", group="g2")]
POINTS = [("i1", 2, 3, 5), ("i2", 4, 4, 5)]


def _publish(tmp_path: Path) -> tuple[FakeS3, Pin]:
    return publish_points(tmp_path, images=IMAGES, labels=LABELS, points=POINTS)


def _plan(
    pin: Pin, taxonomy: Pin, groups: set[str] | None, resize: ResizeSpec | None = None
) -> SyncPlan:
    return SyncPlan(
        pins={"ds": pin},
        taxonomy=taxonomy,
        selection={"ds": groups},
        split_files={},
        resize={"ds": resize},
    )


def _image_files(cache_dir: Path) -> set[str]:
    return {p.name for p in (cache_dir / "img-bucket").rglob("*.jpg")}


def test_run_sync_fills_the_cache_so_a_reader_opens_it(tmp_path: Path) -> None:
    fake, pin = _publish(tmp_path / "pub")
    cache_dir = tmp_path / "synced"
    taxonomy = publish_taxonomy_version(fake, tmp_path / "pub", "20261120-1234567")
    run_sync(_plan(pin, taxonomy, None), cache_dir, fake)
    ds = PointDataset(open_version(cache_dir, DATASET_BUCKET, pin), split="val", global_offset=0)
    assert len(ds) == 2
    _, mask = ds[0]
    assert mask[2, 3] == 5


class _RecordingS3(FakeS3):
    """A FakeS3 that records each key it serves."""

    def __init__(self, source: FakeS3) -> None:
        super().__init__(dict(source.objects))
        self.fetched: list[str] = []

    def get_object(self, Bucket: str, Key: str, IfMatch: str | None = None) -> dict[str, Any]:
        self.fetched.append(Key)
        return super().get_object(Bucket, Key, IfMatch)


def test_run_table_sync_caches_the_tables_and_fetches_no_image(tmp_path: Path) -> None:
    fake, pin = _publish(tmp_path / "pub")
    taxonomy = publish_taxonomy_version(fake, tmp_path / "pub", "20261120-1234567")
    client = _RecordingS3(fake)
    cache_dir = tmp_path / "synced"
    result = run_table_sync(_plan(pin, taxonomy, None), cache_dir, client)
    assert len(open_tables(cache_dir, DATASET_BUCKET, pin).images) == 2
    assert _image_files(cache_dir) == set()
    assert not any(k.endswith(".jpg") for k in client.fetched)
    assert result.datasets["ds"].version == pin.version


def test_run_table_sync_fails_on_an_unlisted_group(tmp_path: Path) -> None:
    fake, pin = _publish(tmp_path / "pub")
    split_file = tmp_path / "splits.csv"
    split_file.write_text("group,split\ng1,train\n")
    taxonomy = publish_taxonomy_version(fake, tmp_path / "pub", "20261120-1234567")
    with pytest.raises(SplitCoverageError, match=r"\['g2'\]"):
        plan = replace(_plan(pin, taxonomy, None), split_files={"ds": split_file})
        run_table_sync(plan, tmp_path / "synced", fake)


def test_sync_plan_split_file_reaches_the_coverage_guard(tmp_path: Path) -> None:
    fake, pin = _publish(tmp_path / "pub")
    taxonomy = publish_taxonomy_version(fake, tmp_path / "pub", "20261120-1234567")
    (tmp_path / "splits.csv").write_text("group,split\ng1,train\n")
    data_cfg = {
        "taxonomy": {"version": taxonomy.version, "manifest_sha256": taxonomy.manifest_sha256},
        "datasets": {
            "ds": {
                "version": pin.version,
                "manifest_sha256": pin.manifest_sha256,
                "split_file": "splits.csv",
                "train": {"use": ["train"]},
            }
        },
    }
    plan = sync_plan(DataSection.model_validate(data_cfg), repo_root=tmp_path)
    cache_dir = tmp_path / "synced"
    with pytest.raises(SplitCoverageError, match=r"\['g2'\]"):
        run_sync(plan, cache_dir, fake)
    assert _image_files(cache_dir) == set()


def test_run_sync_forwards_the_selection(tmp_path: Path) -> None:
    fake, pin = _publish(tmp_path / "pub")
    cache_dir = tmp_path / "synced"
    taxonomy = publish_taxonomy_version(fake, tmp_path / "pub", "20261120-1234567")
    run_sync(_plan(pin, taxonomy, {"g1"}), cache_dir, fake)
    assert _image_files(cache_dir) == {"i1.jpg"}


def test_run_sync_forwards_the_taxonomy_pin(tmp_path: Path) -> None:
    fake, pin = _publish(tmp_path / "pub")
    taxonomy = publish_taxonomy_version(fake, tmp_path / "pub", "20261120-1234567")
    plan = SyncPlan(
        pins={"ds": pin},
        taxonomy=taxonomy,
        selection={"ds": set()},
        split_files={},
    )
    cache_dir = tmp_path / "synced"

    result = run_sync(plan, cache_dir, fake)

    assert result.taxonomy is not None
    assert result.taxonomy.version == "20261120-1234567"


def test_format_summary_lists_each_dataset_and_the_taxonomy() -> None:
    def dataset(version: str) -> DatasetSyncResult:
        resize = None if version.startswith("20260101") else _RESIZE_1024
        return DatasetSyncResult(version, "0" * 64, resize)

    skipping = DatasetSyncResult("20260104-abc1234", "0" * 64, _RESIZE_1024, frozenset({"y", "x"}))
    result = SyncResult(
        datasets={
            "a": dataset("20260101-abc1234"),
            "b": dataset("20260102-abc1234"),
            "c": skipping,
        },
        taxonomy=Pin(name="mermaid-benthic", version="20260103-abc1234", manifest_sha256="1" * 64),
    )
    assert format_summary(result).splitlines() == [
        "a: version 20260101-abc1234, resize original",
        "b: version 20260102-abc1234, resize 5a451a1295a8",
        "c: version 20260104-abc1234, resize 5a451a1295a8, skipped 2 undecodable: ['x', 'y']",
        "taxonomy: version 20260103-abc1234",
    ]


def test_run_sync_forwards_each_datasets_resize(tmp_path: Path) -> None:
    fake, pin = _publish(tmp_path / "pub")
    spec = ResizeSpec(max_edge=4)
    cache_dir = tmp_path / "synced"
    taxonomy = publish_taxonomy_version(fake, tmp_path / "pub", "20261120-1234567")
    result = run_sync(_plan(pin, taxonomy, None, resize=spec), cache_dir, fake)
    assert result.datasets["ds"].resize == spec
    ds = PointDataset(
        open_version(cache_dir, DATASET_BUCKET, pin, resize=spec), split="val", global_offset=0
    )
    image, _ = ds[0]
    assert image.shape == (4, 4, 3)


# ---------- estimate_cache_bytes ----------


def _synced_tables(tmp_path: Path) -> tuple[Path, Pin, Pin, dict[str, int]]:
    """Sync the fixture's tables; return the cache, both pins and each image's stored size."""
    fake, pin = _publish(tmp_path / "pub")
    taxonomy = publish_taxonomy_version(fake, tmp_path / "pub", "20261120-1234567")
    cache_dir = tmp_path / "synced"
    run_table_sync(_plan(pin, taxonomy, None), cache_dir, fake)
    images = open_tables(cache_dir, DATASET_BUCKET, pin).images.to_pylist()
    return cache_dir, pin, taxonomy, {row["image_id"]: row["size"] for row in images}


def test_estimate_counts_the_stored_bytes_of_the_selected_groups(tmp_path: Path) -> None:
    cache_dir, pin, taxonomy, sizes = _synced_tables(tmp_path)

    assert estimate_cache_bytes(_plan(pin, taxonomy, None), cache_dir) == sizes["i1"] + sizes["i2"]
    assert estimate_cache_bytes(_plan(pin, taxonomy, {"g1"}), cache_dir) == sizes["i1"]


def test_estimate_scales_a_resized_dataset_by_its_pixel_ratio_and_margin(tmp_path: Path) -> None:
    cache_dir, pin, taxonomy, sizes = _synced_tables(tmp_path)
    plan = _plan(pin, taxonomy, {"g1"}, resize=ResizeSpec(max_edge=4))  # 8x8 -> 4x4

    assert estimate_cache_bytes(plan, cache_dir) == int(sizes["i1"] * 0.25 * 1.10)


def test_estimate_does_not_shrink_an_image_already_within_the_resize(tmp_path: Path) -> None:
    cache_dir, pin, taxonomy, sizes = _synced_tables(tmp_path)
    plan = _plan(pin, taxonomy, {"g1"}, resize=_RESIZE_1024)

    assert estimate_cache_bytes(plan, cache_dir) == int(sizes["i1"] * RESIZED_BYTES_FACTOR)


def test_a_resized_rows_mask_scales_with_its_image() -> None:
    row = {"size": 1000, "mask_size": 200, "width": 100, "height": 100}

    assert estimate_row_bytes(row, ResizeSpec(max_edge=50)) == pytest.approx(1200 * 0.25 * 1.10)


def test_a_row_without_a_mask_counts_only_its_image() -> None:
    row = {"size": 1000, "mask_size": None, "width": 100, "height": 100}

    assert estimate_row_bytes(row, None) == 1000
