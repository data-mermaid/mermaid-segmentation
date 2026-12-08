"""The pure nodes of the external pool ingest pipelines, on in-memory inputs only."""

from __future__ import annotations

import base64
import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from datasets.conftest import ingested_dataset, mask_png
from pool.test_seed import dense_images_table, label_counts_table, labels_of
from pool.test_stage import FAMILY, REPO, SOURCE, STORE, part_tables
from s3_fake import crc64nvme

from segdata_etl.catalog_datasets import PoolFamilyState, StagingRequest
from segdata_etl.common.copy_plan import ImageHeader, ImageOutcome, StagedFile
from segdata_etl.datasets.external import IngestedImage, IngestedProbe
from segdata_etl.pipelines.external_pool_ingest.nodes import (
    assign_keys,
    catlin_points_and_images,
    drop_unusable,
    mask_label_counts,
    moorea_points_and_images,
    plan_staging,
    stored_keys_to_check,
    with_mask_columns,
)
from segdata_etl.pool.index import pool_index
from segdata_etl.pool.ingest import GroupTables, split_by_group
from segdata_etl.pool.stage import FamilySnapshot, GroupSnapshot
from segdata_spec import DATASET_BUCKET
from segdata_spec.schema import IMAGES_SCHEMA, POINTS_SCHEMA
from segdata_spec.stage import stage_part

CRC_SAME = base64.b64encode(bytes.fromhex("0123456789abcdef")).decode()
CRC_NEW = base64.b64encode(bytes.fromhex("fedcba9876543210")).decode()
NO_POOL = FamilySnapshot(
    family=FAMILY, parts={}, registry=None, registry_ids=frozenset(), previous_labels=None
)


def _row(image_id: str, group: str, crc: str) -> dict[str, Any]:
    return {
        "image_id": image_id,
        "key": f"{group}/{image_id}.jpg",
        "etag": "e",
        "size": 10,
        "crc64nvme": crc,
        "media_type": "image/jpeg",
        "width": 4,
        "height": 3,
        "group": group,
        "mask_key": None,
        "mask_etag": None,
        "mask_size": None,
        "mask_crc64nvme": None,
        "source_fingerprint": "e",
        "source_name": f"{image_id}.jpg",
        "attrs": None,
    }


def _probe(rows: list[dict[str, Any]]) -> IngestedProbe:
    images = [IngestedImage(r["image_id"], r["group"], f"images/{r['key']}", "e") for r in rows]
    return IngestedProbe(
        images=images, rows={r["image_id"]: r for r in rows}, sniffed={}, unreadable=[]
    )


# Group A has a published part holding a1; group B has no part. The store also holds a2 and b1.
PROBE = _probe(
    [
        _row("b1", "B", CRC_NEW),
        _row("a1", "A", CRC_SAME),
        _row("b2", "B", CRC_NEW),
        _row("a2", "A", CRC_SAME),
    ]
)
STATE = PoolFamilyState(
    stems=frozenset({"A/a1", "A/a2", "B/b1"}),
    indexes={
        "A": pool_index(
            pa.Table.from_pylist([_row("a1", "A", CRC_SAME)], schema=IMAGES_SCHEMA),
            frozenset({"A/a1.jpg"}),
        )
    },
    snapshot=NO_POOL,
)


def test_only_stored_images_the_group_index_lacks_need_a_head() -> None:
    assert stored_keys_to_check(PROBE, STATE) == ["A/a2.jpg", "B/b1.jpg"]


def test_keys_follow_each_group_index_and_the_heads_in_probe_order() -> None:
    heads = {"A/a2.jpg": (10, CRC_SAME), "B/b1.jpg": (10, CRC_SAME)}

    rows, pooled = assign_keys(PROBE, STATE, heads)

    assert [row["key"] for row in rows] == ["B/b1~fedcba98.jpg", "A/a1.jpg", "B/b2.jpg", "A/a2.jpg"]
    assert pooled == frozenset({"A/a1.jpg", "A/a2.jpg"})


def _masked(image_id: str, mask_crc: str) -> dict[str, Any]:
    return {
        **_row(image_id, "A", CRC_SAME),
        "mask_key": f"A/{image_id}_mask.png",
        "mask_etag": "m",
        "mask_size": 5,
        "mask_crc64nvme": mask_crc,
    }


# Group A's published part holds a1 and its mask; the store also holds a2's mask, not a2.
MASKED_PROBE = _probe([_masked("a1", CRC_NEW), _masked("a2", CRC_SAME)])
MASKED_STATE = PoolFamilyState(
    stems=frozenset({"A/a1", "A/a1_mask", "A/a2_mask"}),
    indexes={
        "A": pool_index(
            pa.Table.from_pylist([_masked("a1", CRC_SAME)], schema=IMAGES_SCHEMA),
            frozenset({"A/a1.jpg", "A/a1_mask.png"}),
        )
    },
    snapshot=NO_POOL,
)


def test_a_stored_mask_the_group_index_lacks_needs_a_head() -> None:
    assert stored_keys_to_check(MASKED_PROBE, MASKED_STATE) == ["A/a2_mask.png"]


def test_masks_are_keyed_through_the_mask_columns_of_the_group_index() -> None:
    rows, pooled = assign_keys(MASKED_PROBE, MASKED_STATE, {"A/a2_mask.png": (5, CRC_SAME)})

    assert [(row["key"], row["mask_key"]) for row in rows] == [
        ("A/a1.jpg", "A/a1~fedcba98_mask.png"),
        ("A/a2.jpg", "A/a2_mask.png"),
    ]
    assert pooled == frozenset({"A/a1.jpg", "A/a2_mask.png"})


def _points(*rows: tuple[str, int, int, str]) -> pa.Table:
    return pa.Table.from_pylist(
        [{"image_id": i, "row": r, "col": c, "label_id": 1, "annotator": a} for i, r, c, a in rows],
        schema=POINTS_SCHEMA,
    )


def test_drops_are_counted_in_each_image_group() -> None:
    images = [
        IngestedImage(image_id, group, f"images/{group}/{image_id}.jpg", "e")
        for image_id, group in (("a1", "A"), ("a2", "A"), ("b1", "B"), ("b2", "B"))
    ]
    outcomes = [
        ImageOutcome("a1", _row("a1", "A", CRC_SAME)),
        ImageOutcome("a2", dropped="unreadable"),
        ImageOutcome("b1", _row("b1", "B", CRC_SAME)),
        ImageOutcome("b2", _row("b2", "B", CRC_SAME)),
    ]
    # Images are 4 wide and 3 high: row 3 and col 4 are outside. b2 keeps no point.
    points = _points(
        ("a1", 0, 0, "x"),
        ("a2", 0, 0, "x"),
        ("b1", 3, 0, "x"),
        ("b1", 3, 0, "y"),
        ("b1", 1, 1, "x"),
        ("b2", 0, 4, "x"),
    )

    kept, probe, dropped = drop_unusable(points, images, outcomes)

    assert dropped["B"]["points_out_of_bounds"] == 3
    assert dropped["B"]["all_points_out_of_bounds"] == 1
    assert [(p["image_id"], p["row"], p["col"]) for p in kept.to_pylist()] == [
        ("a1", 0, 0),
        ("b1", 1, 1),
    ]
    assert [image.image_id for image in probe.images] == ["a1", "b1"]
    assert sorted(probe.rows) == ["a1", "b1"]


# 4 x 4 pixels: label 0 on 5, label 1 on 7, label 3 on 4.
MASK = np.array([[0, 0, 0, 0], [0, 1, 1, 1], [1, 1, 1, 1], [3, 3, 3, 3]])
TILE = IngestedImage("S_0_0", "S", "images/S/0_0.png", "e", mask_key="labels/S/0_0.png")
TILE_PROBE = IngestedProbe(
    images=[TILE],
    rows={"S_0_0": _row("S_0_0", "S", CRC_SAME)},
    sniffed={TILE.key: ImageHeader("image/png", 4, 4)},
    unreadable=[],
)


def test_mask_label_counts_count_each_label_s_pixels_without_0() -> None:
    counts = mask_label_counts(TILE_PROBE, {"S_0_0": mask_png(MASK)}, {"S_0_0": {1, 3}}, [1, 3, 4])

    assert counts.to_pylist() == [
        {"image_id": "S_0_0", "label_id": 1, "n": 7},
        {"image_id": "S_0_0", "label_id": 3, "n": 4},
    ]


@pytest.mark.parametrize(
    ("mask", "listed", "message"),
    [
        (MASK, {1}, r"tile S_0_0: mask labels \[1, 3\] differ from .* \[1\]"),
        (np.full((4, 4), 2), {1}, r"tile S_0_0: .*\[2\]"),
    ],
    ids=["labels-differ-from-the-rows", "value-not-a-label"],
)
def test_mask_label_counts_refuse_a_bad_tile_naming_it(
    mask: np.ndarray, listed: set[int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        mask_label_counts(TILE_PROBE, {"S_0_0": mask_png(mask)}, {"S_0_0": listed}, [1, 3, 4])


def test_mask_columns_describe_the_mask_bytes_at_the_tile_s_mask_key() -> None:
    mask = b"mask bytes"

    probe = with_mask_columns(TILE_PROBE, {"S_0_0": mask})

    row = probe.rows["S_0_0"]
    assert (row["mask_key"], row["mask_etag"], row["mask_size"], row["mask_crc64nvme"]) == (
        "S/S_0_0_mask.png",
        hashlib.md5(mask).hexdigest(),  # noqa: S324
        10,
        crc64nvme(mask),
    )


def test_catlin_points_take_the_default_annotator_and_images_group_by_region() -> None:
    annotations = pd.DataFrame(
        [("ATL", "1001", 1, 2, "Acropora"), ("PAC_USA", "2001", 2, 1, "Water")],
        columns=["region", "image_id", "row", "col", "source_label_name"],
    )
    keys = ["images/ATL/1001.jpg", "images/PAC_USA/2001.jpg", "classes.json"]
    ingested = ingested_dataset(
        "catlin_seaview", annotations, {"unlabeled": 0, "Acropora": 5, "Water": 12}, keys
    )

    points, images = catlin_points_and_images(ingested, pa.table({"label_id": [5, 12]}))

    assert points.to_pylist() == [
        {"image_id": "1001", "row": 1, "col": 2, "label_id": 5, "annotator": "default"},
        {"image_id": "2001", "row": 2, "col": 1, "label_id": 12, "annotator": "default"},
    ]
    assert [(image.image_id, image.group) for image in images] == [
        ("1001", "ATL"),
        ("2001", "PAC_USA"),
    ]


def test_moorea_groups_by_year_and_labels_points_by_the_case_merged_name() -> None:
    # Years and ids arrive as integers; the image folders name them as strings.
    annotations = pd.DataFrame(
        [(2008, 11, 1, 2, "Acrop", "ACROP"), (2009, 12, 0, 0, "Sand", "sand")],
        columns=["year", "image_id", "row", "col", "source_label_name", "raw_label_name"],
    )
    keys = ["images/2008/11.png", "images/2009/12.jpg"]
    ingested = ingested_dataset(
        "moorea_labeled_corals", annotations, {"unlabeled": 0, "Acrop": 3, "Sand": 8}, keys
    )

    points, images = moorea_points_and_images(ingested, pa.table({"label_id": [3, 8]}))

    assert [(p["image_id"], p["label_id"]) for p in points.to_pylist()] == [("11", 3), ("12", 8)]
    assert [(image.image_id, image.group, image.key) for image in images] == [
        ("11", "2008", "images/2008/11.png"),
        ("12", "2009", "images/2009/12.jpg"),
    ]


NOW = datetime(2026, 12, 8, 9, tzinfo=UTC)


def _copy(key: str) -> dict[str, Any]:
    return {"src_bucket": "src", "src_key": f"raw/{key}", "dst_key": STORE.prefix + key}


def _upload(key: str) -> StagedFile:
    return StagedFile(key=STORE.prefix + key, size=4, crc64nvme="crc", content_type="image/png")


def _dense_groups(
    rows: list[tuple[str, str]],
    *,
    dropped: dict[str, dict[str, int]] | None = None,
    copies: list[dict[str, Any]] | None = None,
    uploads: list[StagedFile] | None = None,
) -> list[GroupTables]:
    return split_by_group(
        dense_images_table(rows),
        label_counts=label_counts_table([(image_id, 1, 1) for image_id, _ in rows]),
        dropped_by_group={} if dropped is None else dropped,
        copies=[] if copies is None else copies,
        uploads=[] if uploads is None else uploads,
    )


def _request(
    groups: list[GroupTables], release_dropped: dict[str, int] | None = None
) -> StagingRequest:
    return StagingRequest(
        mask_files={},
        family=FAMILY,
        kind="dense",
        groups=groups,
        labels=labels_of({1: "x"}),
        label_mapping=None,
        taxonomy=None,
        image_store=STORE,
        source=SOURCE,
        release_dropped=release_dropped,
        command="test",
        repo=REPO,
    )


def _state(snapshot: FamilySnapshot = NO_POOL) -> PoolFamilyState:
    return PoolFamilyState(stems=frozenset(), indexes={}, snapshot=snapshot)


def test_plan_staging_skips_and_reports_each_emptied_group() -> None:
    groups = _dense_groups([("a", "s1")], dropped={"s2": {"no_dimensions": 2}})

    plan = plan_staging(_request(groups), _state(), NOW).ingest

    assert [group.group for group, _ in plan.parts] == ["s1"]
    assert plan.emptied == {"s2": {"no_dimensions": 2}}


def test_plan_staging_refuses_a_group_differing_only_by_case_from_a_held_group(
    tmp_path: Path,
) -> None:
    held, ref = stage_part(
        tmp_path,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        group="ATL",
        kind="points",
        part_tables=part_tables("ATL", ["z"]),
        image_store=STORE,
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        created_at=NOW,
        repo=REPO,
    )
    snapshot = FamilySnapshot(
        family=FAMILY,
        parts={"ATL": GroupSnapshot(newest=(held, ref.sha256), taken=frozenset({held.ingest_id}))},
        registry=None,
        registry_ids=frozenset(),
        previous_labels=None,
    )

    with pytest.raises(ValueError, match=r"\('ATL', 'atl'\)"):
        plan_staging(_request(_dense_groups([("a", "atl")])), _state(snapshot), NOW)


def test_plan_staging_refuses_two_groups_differing_only_by_case() -> None:
    (one,) = _dense_groups([("a", "ATL")])
    other = GroupTables(group="atl", tables=one.tables, dropped={})

    with pytest.raises(ValueError, match=r"\['ATL', 'atl'\]"):
        plan_staging(_request([one, other]), _state(), NOW)


@pytest.mark.parametrize("release_dropped", [None, {}])
def test_plan_staging_without_release_drops_records_no_part_on_the_registry(
    release_dropped: dict[str, int] | None,
) -> None:
    plan = plan_staging(
        _request(_dense_groups([("a", "s1")]), release_dropped), _state(), NOW
    ).ingest

    assert (plan.registry.parts, plan.registry.dropped) == (None, None)


def test_plan_staging_with_release_drops_records_them_and_each_part_on_the_registry() -> None:
    groups = _dense_groups([("a", "s1"), ("b", "s2")])

    plan = plan_staging(_request(groups, {"corrupt": 2}), _state(), NOW).ingest

    assert plan.registry.parts == {part.group: part.ingest_id for _, part in plan.parts}
    assert sorted(plan.registry.parts) == ["s1", "s2"]
    assert plan.registry.dropped == {"corrupt": 2}


def test_plan_staging_gives_each_part_only_the_copies_and_uploads_of_its_own_keys() -> None:
    groups = _dense_groups(
        [("b", "s2"), ("a", "s1")],
        copies=[_copy("b.jpg"), _copy("a.jpg"), _copy("b_mask.png")],
        uploads=[_upload("a_mask.png")],
    )

    plan = plan_staging(_request(groups), _state(), NOW).ingest

    own = {
        group.group: (
            [copy["dst_key"] for copy in group.copies],
            [upload.key for upload in group.uploads],
        )
        for group, _ in plan.parts
    }
    assert own == {
        "s1": (["images/coralnet/a.jpg"], ["images/coralnet/a_mask.png"]),
        "s2": (["images/coralnet/b.jpg", "images/coralnet/b_mask.png"], []),
    }
    assert plan.uploads == frozenset({"images/coralnet/a_mask.png"})
