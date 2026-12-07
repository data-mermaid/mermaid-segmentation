"""Tests for ``segdata_etl.common.points``: points outside their image are dropped."""

from __future__ import annotations

import pyarrow as pa
import pytest

from segdata_etl.common.points import drop_points_outside

# Image 7 of group g is 4 wide and 3 high; image 9 of group h is 2 by 2.
IMAGES = pa.table(
    {
        "image_id": ["7", "9"],
        "width": pa.array([4, 2], pa.int32()),
        "height": pa.array([3, 2], pa.int32()),
        "group": ["g", "h"],
    }
)


def _points(*rows: tuple[str, int, int, int]) -> pa.Table:
    return pa.table(
        {
            "image_id": [r[0] for r in rows],
            "row": [r[1] for r in rows],
            "col": [r[2] for r in rows],
            "label_id": [r[3] for r in rows],
            "annotator": ["default"] * len(rows),
        }
    )


def test_drop_points_outside_drops_each_edge_past_the_last_pixel_and_counts_them_by_group() -> None:
    points = _points(
        ("7", 2, 3, 1),
        ("9", 1, 1, 6),
        ("7", 3, 0, 2),
        ("7", 0, 4, 3),
        ("7", -1, 0, 4),
        ("7", 0, -1, 5),
    )
    kept, dropped, emptied = drop_points_outside(points, IMAGES)
    assert kept.column("label_id").to_pylist() == [1, 6]
    assert kept.schema == points.schema
    assert dropped == {"g": 4}
    assert emptied == frozenset()


def test_drop_points_outside_names_an_image_that_keeps_no_point() -> None:
    points = _points(("7", 0, 0, 1), ("9", 2, 0, 2), ("9", 0, 2, 3))

    kept, dropped, emptied = drop_points_outside(points, IMAGES)

    assert kept.column("image_id").to_pylist() == ["7"]
    assert dropped == {"h": 2}
    assert emptied == frozenset({"9"})


def test_drop_points_outside_refuses_a_point_whose_image_has_no_size() -> None:
    with pytest.raises(ValueError, match=r"no size.*'8'"):
        drop_points_outside(_points(("7", 0, 0, 1), ("8", 0, 0, 1)), IMAGES)
