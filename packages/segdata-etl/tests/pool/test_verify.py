"""Tests for ``segdata pool verify-republish``: an old and a new version compared table by table."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
from s3_fake import FakeS3

from pool.test_seed import (
    NEW,
    OLD,
    dense_images_table,
    images_table,
    label_counts_table,
    points_table,
    run_cli,
    stage_dense_source,
    stage_source,
)
from segdata_spec.manifest import Pin


def run_verify(tmp_path: Path, old: Pin, new: Pin) -> int:
    return run_cli(
        FakeS3(),
        [
            "pool",
            "verify-republish",
            "--dataset",
            old.name,
            "--old-version",
            old.version,
            "--old-manifest-sha256",
            old.manifest_sha256,
            "--new-version",
            new.version,
            "--new-manifest-sha256",
            new.manifest_sha256,
            "--stage-dir",
            str(tmp_path / "stage"),
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
    )


SORTED_IMAGES = [("a", "s1"), ("b", "s2")]
SORTED_POINTS = [("a", 3, 4, 1), ("a", 5, 5, 1), ("b", 1, 1, 1)]


def test_versions_with_identical_tables_report_identical(tmp_path, capsys):
    stage = tmp_path / "stage"
    old = stage_source(stage, OLD, images_table(SORTED_IMAGES), points_table(SORTED_POINTS))
    new = stage_source(stage, NEW, images_table(SORTED_IMAGES), points_table(SORTED_POINTS))

    assert run_verify(tmp_path, old, new) == 0

    assert capsys.readouterr().out.splitlines() == [
        "images.parquet: identical",
        "points.parquet: identical",
        "labels.parquet: identical",
        "stats/label_counts.parquet: identical",
    ]


def test_old_tables_in_another_row_order_report_logically_equal(tmp_path, capsys):
    stage = tmp_path / "stage"
    old = stage_source(
        stage,
        OLD,
        images_table([("b", "s2"), ("a", "s1")]),
        points_table([("b", 1, 1, 1), ("a", 5, 5, 1), ("a", 3, 4, 1)]),
    )
    new = stage_source(stage, NEW, images_table(SORTED_IMAGES), points_table(SORTED_POINTS))

    assert run_verify(tmp_path, old, new) == 0

    assert capsys.readouterr().out.splitlines() == [
        "images.parquet: logically equal",
        "points.parquet: logically equal",
        "labels.parquet: identical",
        "stats/label_counts.parquet: identical",
    ]


def test_one_changed_point_reports_its_rows_on_each_side_and_exits_one(tmp_path, capsys):
    stage = tmp_path / "stage"
    old = stage_source(stage, OLD, images_table(SORTED_IMAGES), points_table(SORTED_POINTS))
    changed = [("a", 3, 6, 1), ("a", 5, 5, 1), ("b", 1, 1, 1)]
    new = stage_source(stage, NEW, images_table(SORTED_IMAGES), points_table(changed))

    assert run_verify(tmp_path, old, new) == 1

    assert capsys.readouterr().out.splitlines() == [
        "images.parquet: identical",
        "points.parquet: differs (only_old=1 only_new=1)",
        "labels.parquet: identical",
        "stats/label_counts.parquet: identical",
    ]


def test_a_changed_image_column_counts_one_row_each_side_with_null_mask_columns_equal(
    tmp_path, capsys
):
    stage = tmp_path / "stage"
    images = images_table(SORTED_IMAGES)
    old = stage_source(stage, OLD, images, points_table(SORTED_POINTS))
    wider = images.set_column(
        images.schema.get_field_index("width"), "width", pa.array([8, 9], pa.int32())
    )
    new = stage_source(stage, NEW, wider, points_table(SORTED_POINTS))

    assert run_verify(tmp_path, old, new) == 1

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "images.parquet: differs (only_old=1 only_new=1)"


def test_a_duplicated_mismatched_row_counts_once(tmp_path, capsys):
    stage = tmp_path / "stage"
    doubled = [("a", 3, 4, 1), ("a", 3, 4, 1), ("b", 1, 1, 1)]
    old = stage_source(stage, OLD, images_table(SORTED_IMAGES), points_table(doubled))
    moved = [("a", 3, 5, 1), ("b", 1, 1, 1)]
    new = stage_source(stage, NEW, images_table(SORTED_IMAGES), points_table(moved))

    assert run_verify(tmp_path, old, new) == 1

    assert capsys.readouterr().out.splitlines() == [
        "images.parquet: identical",
        "points.parquet: differs (only_old=1 only_new=1)",
        "labels.parquet: identical",
        "stats/label_counts.parquet: differs (only_old=1 only_new=1)",
    ]


def test_dense_versions_report_their_label_counts_and_no_points(tmp_path, capsys):
    stage = tmp_path / "stage"
    images = dense_images_table(SORTED_IMAGES)
    old = stage_dense_source(stage, OLD, images, label_counts_table([("a", 1, 3), ("b", 1, 1)]))
    new = stage_dense_source(stage, NEW, images, label_counts_table([("a", 1, 4), ("b", 1, 1)]))

    assert run_verify(tmp_path, old, new) == 1

    assert capsys.readouterr().out.splitlines() == [
        "images.parquet: identical",
        "labels.parquet: identical",
        "stats/label_counts.parquet: differs (only_old=1 only_new=1)",
    ]
