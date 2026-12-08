"""The ``verify_republish`` nodes: an old and a new version's staged table bytes compared table by table."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pytest
from s3_fake import FakeS3

from pool.test_seed import (
    NEW,
    OLD,
    dense_images_table,
    images_table,
    label_counts_table,
    points_table,
    stage_dense_source,
    stage_source,
)
from segdata_etl.pipelines.verify_republish.nodes import TablesDiffer, compare, refuse_differences
from segdata_etl.pool.seed import read_version
from segdata_etl.pool.verify import TABLES
from segdata_spec.manifest import Pin


def verify(tmp_path: Path, old: Pin, new: Pin) -> tuple[dict[str, str], list[str]]:
    """Compare the staged bytes of ``old`` and ``new``; return the verdicts and the printed lines."""
    stage, cache = tmp_path / "stage", tmp_path / "cache"
    _, old_tables = read_version(FakeS3(), stage, cache, old, TABLES)
    _, new_tables = read_version(FakeS3(), stage, cache, new, TABLES)
    verdicts, text = compare(old_tables, new_tables)
    return verdicts, text.splitlines()


SORTED_IMAGES = [("a", "s1"), ("b", "s2")]
SORTED_POINTS = [("a", 3, 4, 1), ("a", 5, 5, 1), ("b", 1, 1, 1)]


def test_versions_with_identical_tables_report_identical(tmp_path):
    stage = tmp_path / "stage"
    old = stage_source(stage, OLD, images_table(SORTED_IMAGES), points_table(SORTED_POINTS))
    new = stage_source(stage, NEW, images_table(SORTED_IMAGES), points_table(SORTED_POINTS))

    verdicts, lines = verify(tmp_path, old, new)

    refuse_differences(verdicts)
    assert lines == [
        "images.parquet: identical",
        "points.parquet: identical",
        "labels.parquet: identical",
        "stats/label_counts.parquet: identical",
    ]


def test_old_tables_in_another_row_order_report_logically_equal(tmp_path):
    stage = tmp_path / "stage"
    old = stage_source(
        stage,
        OLD,
        images_table([("b", "s2"), ("a", "s1")]),
        points_table([("b", 1, 1, 1), ("a", 5, 5, 1), ("a", 3, 4, 1)]),
    )
    new = stage_source(stage, NEW, images_table(SORTED_IMAGES), points_table(SORTED_POINTS))

    verdicts, lines = verify(tmp_path, old, new)

    refuse_differences(verdicts)
    assert lines == [
        "images.parquet: logically equal",
        "points.parquet: logically equal",
        "labels.parquet: identical",
        "stats/label_counts.parquet: identical",
    ]


def test_one_changed_point_reports_its_rows_on_each_side_and_raises(tmp_path):
    stage = tmp_path / "stage"
    old = stage_source(stage, OLD, images_table(SORTED_IMAGES), points_table(SORTED_POINTS))
    changed = [("a", 3, 6, 1), ("a", 5, 5, 1), ("b", 1, 1, 1)]
    new = stage_source(stage, NEW, images_table(SORTED_IMAGES), points_table(changed))

    verdicts, lines = verify(tmp_path, old, new)

    with pytest.raises(TablesDiffer):
        refuse_differences(verdicts)
    assert lines == [
        "images.parquet: identical",
        "points.parquet: differs (only_old=1 only_new=1)",
        "labels.parquet: identical",
        "stats/label_counts.parquet: identical",
    ]


def test_a_changed_image_column_counts_one_row_each_side_with_null_mask_columns_equal(
    tmp_path,
):
    stage = tmp_path / "stage"
    images = images_table(SORTED_IMAGES)
    old = stage_source(stage, OLD, images, points_table(SORTED_POINTS))
    wider = images.set_column(
        images.schema.get_field_index("width"), "width", pa.array([8, 9], pa.int32())
    )
    new = stage_source(stage, NEW, wider, points_table(SORTED_POINTS))

    verdicts, lines = verify(tmp_path, old, new)

    with pytest.raises(TablesDiffer):
        refuse_differences(verdicts)
    assert lines[0] == "images.parquet: differs (only_old=1 only_new=1)"


def test_a_duplicated_mismatched_row_counts_once(tmp_path):
    stage = tmp_path / "stage"
    doubled = [("a", 3, 4, 1), ("a", 3, 4, 1), ("b", 1, 1, 1)]
    old = stage_source(stage, OLD, images_table(SORTED_IMAGES), points_table(doubled))
    moved = [("a", 3, 5, 1), ("b", 1, 1, 1)]
    new = stage_source(stage, NEW, images_table(SORTED_IMAGES), points_table(moved))

    verdicts, lines = verify(tmp_path, old, new)

    with pytest.raises(TablesDiffer):
        refuse_differences(verdicts)
    assert lines == [
        "images.parquet: identical",
        "points.parquet: differs (only_old=1 only_new=1)",
        "labels.parquet: identical",
        "stats/label_counts.parquet: differs (only_old=1 only_new=1)",
    ]


def test_dense_versions_report_their_label_counts_and_no_points(tmp_path):
    stage = tmp_path / "stage"
    images = dense_images_table(SORTED_IMAGES)
    old = stage_dense_source(stage, OLD, images, label_counts_table([("a", 1, 3), ("b", 1, 1)]))
    new = stage_dense_source(stage, NEW, images, label_counts_table([("a", 1, 4), ("b", 1, 1)]))

    verdicts, lines = verify(tmp_path, old, new)

    with pytest.raises(TablesDiffer):
        refuse_differences(verdicts)
    assert lines == [
        "images.parquet: identical",
        "labels.parquet: identical",
        "stats/label_counts.parquet: differs (only_old=1 only_new=1)",
    ]
