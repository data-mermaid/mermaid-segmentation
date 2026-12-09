"""Points that fall outside their image."""

from __future__ import annotations

import logging

import pyarrow as pa
import pyarrow.compute as pc

logger = logging.getLogger(__name__)


def drop_points_outside(
    points: pa.Table, images: pa.Table
) -> tuple[pa.Table, dict[str, int], frozenset[str]]:
    """Drop points outside their image's size; return the kept points, drops by group, emptied ids.

    ``images`` holds ``image_id``, ``width``, ``height`` and ``group``. A point is inside when
    ``0 <= row < height`` and ``0 <= col < width``. Kept points stay in order. Only a group with a
    dropped point is counted, and the total is logged. Point rows are counted, so a long-form
    position with several annotator rows counts once per row. The emptied ids are the images
    that had a point and keep none; the caller drops them.

    Raises:
        ValueError: A point's image is not in ``images``, or has no size.
    """
    positioned = points.select(["image_id", "row", "col"]).append_column(
        "_position", pa.array(range(points.num_rows), pa.int64())
    )
    sizes = images.select(["image_id", "width", "height", "group"])
    joined = positioned.join(sizes, "image_id", join_type="left outer").sort_by("_position")
    row, col = joined.column("row"), joined.column("col")
    inside = pc.and_kleene(
        pc.and_kleene(pc.greater_equal(row, 0), pc.less(row, joined.column("height"))),
        pc.and_kleene(pc.greater_equal(col, 0), pc.less(col, joined.column("width"))),
    )
    unsized = joined.filter(pc.is_null(inside))
    if unsized.num_rows:
        ids = sorted(set(unsized.column("image_id").to_pylist()))[:5]
        raise ValueError(f"{unsized.num_rows} points whose image has no size: {ids}")
    kept = points.filter(inside)
    outside = joined.filter(pc.invert(inside)).column("group")
    by_group = {row["values"]: row["counts"] for row in pc.value_counts(outside).to_pylist()}
    if by_group:
        logger.info("dropped %d points outside their image", len(outside))
    had = set(points.column("image_id").to_pylist())
    emptied = frozenset(had - set(kept.column("image_id").to_pylist()))
    return kept, dict(sorted(by_group.items())), emptied
