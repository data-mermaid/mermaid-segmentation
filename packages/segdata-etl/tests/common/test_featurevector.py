"""Tests for the pyspacer ``.featurevector`` reader."""

from __future__ import annotations

import io

import numpy as np
import pytest

from segdata_etl.common.featurevector import (
    vector_verdict,
)


def featurevector_bytes(points: list[tuple[int, int]], dim: int = 2) -> bytes:
    """A pyspacer ``.featurevector``: an npz of ``meta``, ``rows``, ``cols`` and ``feat``."""
    buf = io.BytesIO()
    np.savez(
        buf,
        meta=np.array([1, 0, 0], dtype=np.int64),
        rows=np.array([p[0] for p in points], dtype=np.uint16),
        cols=np.array([p[1] for p in points], dtype=np.uint16),
        feat=np.zeros((len(points), dim), dtype=np.float64),
    )
    return buf.getvalue()


def npz_bytes(
    *,
    rows: np.ndarray | None = None,
    feat: np.ndarray | None = None,
) -> bytes:
    """A one-point ``.featurevector`` at (1, 3), width 2, with ``rows`` or ``feat`` replaced."""
    buf = io.BytesIO()
    np.savez(
        buf,
        meta=np.array([1, 0, 0], dtype=np.int64),
        rows=np.array([1], dtype=np.uint16) if rows is None else rows,
        cols=np.array([3], dtype=np.uint16),
        feat=np.zeros((1, 2), dtype=np.float64) if feat is None else feat,
    )
    return buf.getvalue()


@pytest.mark.parametrize(
    ("data", "points", "dim", "reason"),
    [
        (b'{"rows": [1], "cols": [3]}', [(1, 3)], 2, "unreadable"),
        (featurevector_bytes([(1, 3)], dim=4), [(1, 3)], 1280, "width 4, expected 1280"),
        (featurevector_bytes([(1, 3)]), [(1, 3), (2, 4)], 2, "lacks 1 of 2 point"),
        (npz_bytes(feat=np.zeros((2, 2))), [(1, 3)], 2, "feat has 2 rows for 1 point"),
        (npz_bytes(feat=np.zeros((1, 2), dtype=np.int64)), [(1, 3)], 2, "not float"),
        (npz_bytes(rows=np.array([1.0])), [(1, 3)], 2, "not integer"),
    ],
    ids=["json", "width", "gap", "row-count", "int-feat", "float-rows"],
)
def test_vector_problem_names_why_a_vector_is_refused(data, points, dim, reason):
    n_points, _, problem = vector_verdict(data, points, dim)

    assert problem is not None and reason in problem


def test_vector_problem_is_none_for_a_covering_vector_of_the_right_width():
    data = featurevector_bytes([(1, 3), (2, 4), (9, 9)])

    assert vector_verdict(data, [(1, 3), (2, 4), (1, 3)], 2) == (2, 0, None)
