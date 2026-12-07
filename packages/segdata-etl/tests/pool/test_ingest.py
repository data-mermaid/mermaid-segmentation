"""Tests for ``segdata_etl.pool.ingest``: the group split and the staging every pool ingest shares."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from s3_fake import FakeS3

from pool.test_seed import (
    dense_images_table,
    images_table,
    label_counts_table,
    labels_of,
    points_table,
    publish_pool,
    staged_files,
)
from pool.test_stage import FAMILY, REPO, SOURCE, STORE
from segdata_etl.common.copy_plan import StagedFile
from segdata_etl.pool.ingest import StagedIngest, split_by_group, stage_ingest
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import SchemaValidationError
from segdata_spec.manifest import IngestRef
from segdata_spec.schema import IMAGES_TABLE, LABEL_COUNTS_TABLE, POINTS_TABLE


def test_split_by_group_keeps_row_order_within_each_group_for_every_table():
    images = images_table([("c", "s1"), ("b", "s2"), ("a", "s1")])
    points = points_table([("c", 5, 5, 1), ("b", 1, 1, 1), ("a", 3, 4, 1), ("c", 1, 1, 1)])
    counts = label_counts_table([("c", 2, 1), ("b", 1, 1), ("a", 1, 3), ("c", 1, 1)])

    parts = split_by_group(images, points, counts)

    assert {group: sorted(tables) for group, tables in parts.items()} == {
        "s1": [IMAGES_TABLE, POINTS_TABLE, LABEL_COUNTS_TABLE],
        "s2": [IMAGES_TABLE, POINTS_TABLE, LABEL_COUNTS_TABLE],
    }
    assert parts["s1"][IMAGES_TABLE].column("image_id").to_pylist() == ["c", "a"]
    assert parts["s1"][POINTS_TABLE].select(["image_id", "row"]).to_pylist() == [
        {"image_id": "c", "row": 5},
        {"image_id": "a", "row": 3},
        {"image_id": "c", "row": 1},
    ]
    assert parts["s1"][LABEL_COUNTS_TABLE].to_pylist() == [
        {"image_id": "c", "label_id": 2, "n": 1},
        {"image_id": "a", "label_id": 1, "n": 3},
        {"image_id": "c", "label_id": 1, "n": 1},
    ]
    assert parts["s2"][LABEL_COUNTS_TABLE].to_pylist() == [{"image_id": "b", "label_id": 1, "n": 1}]


def test_split_by_group_refuses_a_label_count_on_an_image_in_no_group():
    images = images_table([("a", "s1")])
    counts = label_counts_table([("a", 1, 1), ("ghost", 1, 2)])

    with pytest.raises(SchemaValidationError, match=r"\['ghost'\]"):
        split_by_group(images, label_counts=counts)


def _copy(key: str) -> dict[str, Any]:
    return {"src_bucket": "src", "src_key": f"raw/{key}", "dst_key": STORE.prefix + key}


def _upload(key: str) -> StagedFile:
    return StagedFile(key=STORE.prefix + key, size=4, crc64nvme="crc", content_type="image/png")


def _run(
    tmp_path: Path,
    images: pa.Table,
    *,
    labels: pa.Table | None = None,
    copies: Sequence[Mapping[str, Any]] = (),
    uploads: Sequence[StagedFile] = (),
    dropped_by_group: Mapping[str, Mapping[str, int]] | None = None,
    points: pa.Table | None = None,
    client: FakeS3 | None = None,
) -> StagedIngest:
    """Stage ``images`` as points parts with ``points``, else as dense parts.

    A dense part's label counts are one count of label 1 per image.
    """
    ids = images.column("image_id").to_pylist()
    return stage_ingest(
        FakeS3() if client is None else client,
        tmp_path / "stage",
        tmp_path / "cache",
        family=FAMILY,
        kind="dense" if points is None else "points",
        images=images,
        points=points,
        label_counts=None if points is not None else label_counts_table([(i, 1, 1) for i in ids]),
        labels=labels_of({1: "x"}) if labels is None else labels,
        label_mapping=None,
        taxonomy=None,
        external_ids=False,
        image_store=STORE,
        source=SOURCE,
        dropped_by_group={} if dropped_by_group is None else dropped_by_group,
        copies=copies,
        uploads=uploads,
        command="test",
        repo=REPO,
    )


def _part_dir(tmp_path: Path, ref: IngestRef) -> Path:
    return tmp_path / "stage" / DATASET_BUCKET / "pool" / FAMILY / ref.group / ref.ingest_id


def _plan(path: Path) -> list[str]:
    return [json.loads(line)["dst_key"] for line in path.read_text().splitlines()]


def test_stage_ingest_stages_the_registry_before_any_part(tmp_path):
    images = dense_images_table([("a", "-bad")])

    with pytest.raises(ValueError, match="-bad"):
        _run(tmp_path, images)

    labels = tmp_path / "stage" / DATASET_BUCKET / "pool" / FAMILY / "_labels"
    assert [p.name for p in labels.glob("*/ingest.json")] == ["ingest.json"]


def test_stage_ingest_refuses_groups_that_differ_only_by_case_before_anything_is_staged(tmp_path):
    images = dense_images_table([("a", "ATL"), ("b", "atl"), ("c", "s1")])

    with pytest.raises(ValueError, match=r"\['ATL', 'atl'\]"):
        _run(tmp_path, images)

    assert not (tmp_path / "stage").exists()


def test_stage_ingest_writes_each_parts_plans_with_only_its_own_keys(tmp_path):
    images = dense_images_table([("b", "s2"), ("a", "s1")])
    copies = [_copy("b.jpg"), _copy("a.jpg"), _copy("b_mask.png")]

    refs = _run(tmp_path, images, copies=copies, uploads=[_upload("a_mask.png")]).refs

    assert [ref.group for ref in refs] == ["s1", "s2"]
    s1, s2 = (_part_dir(tmp_path, ref) for ref in refs)
    assert _plan(s1 / "copies.jsonl") == ["images/coralnet/a.jpg"]
    assert _plan(s1 / "uploads.jsonl") == ["images/coralnet/a_mask.png"]
    assert _plan(s2 / "copies.jsonl") == ["images/coralnet/b.jpg", "images/coralnet/b_mask.png"]
    assert not (s2 / "uploads.jsonl").exists()


def test_a_group_whose_images_were_all_dropped_is_reported_and_stages_no_part(tmp_path):
    dropped = {"s1": {"no_dimensions": 1}, "s2": {"no_dimensions": 2, "source_missing": 1}}

    staged = _run(tmp_path, dense_images_table([("a", "s1")]), dropped_by_group=dropped)

    assert [ref.group for ref in staged.refs] == ["s1"]
    assert staged.emptied == {"s2": {"no_dimensions": 2, "source_missing": 1}}
    assert not (tmp_path / "stage" / DATASET_BUCKET / "pool" / FAMILY / "s2").exists()


def test_a_rerun_rewrites_a_lost_plan_of_a_reused_staged_part(tmp_path):
    images = dense_images_table([("a", "s1")])
    first = _run(tmp_path, images, copies=[_copy("a.jpg")]).refs
    plan = _part_dir(tmp_path, first[0]) / "copies.jsonl"
    written = plan.read_bytes()
    plan.unlink()

    again = _run(tmp_path, images, copies=[_copy("a.jpg")]).refs

    assert again == first
    assert plan.read_bytes() == written


def test_labels_that_renumber_an_earlier_id_are_refused_before_anything_is_staged(tmp_path):
    _run(tmp_path, dense_images_table([("a", "s1")]))
    files = staged_files(tmp_path / "stage")

    with pytest.raises(SchemaValidationError, match="missing"):
        _run(tmp_path, dense_images_table([("b", "s2")]), labels=labels_of({2: "x"}))

    assert staged_files(tmp_path / "stage") == files


def test_a_points_group_left_with_no_point_is_reported_and_stages_no_part(tmp_path):
    images = images_table([("a", "s1"), ("b", "s2")])
    dropped = {"s2": {"points_out_of_bounds": 3}}

    staged = _run(tmp_path, images, points=points_table([("a", 1, 1, 1)]), dropped_by_group=dropped)

    assert [ref.group for ref in staged.refs] == ["s1"]
    assert staged.emptied == {"s2": {"points_out_of_bounds": 3}}
    assert not (tmp_path / "stage" / DATASET_BUCKET / "pool" / FAMILY / "s2").exists()


def _rerun_onto_a_published_part(tmp_path: Path) -> tuple[list[IngestRef], list[IngestRef], Path]:
    """Stage and publish group s1, then rerun its ingest against an empty stage.

    The rerun stages its mask upload file first, as an ingest does before it knows a part is
    reused. Returns the first refs, the rerun's refs and the path of that upload file.
    """
    client = FakeS3()
    images = dense_images_table([("a", "s1")])
    first = _run(tmp_path, images, uploads=[_upload("a_mask.png")], client=client).refs
    publish_pool(client, tmp_path / "stage")
    shutil.rmtree(tmp_path / "stage")
    loose = tmp_path / "stage" / DATASET_BUCKET / f"{STORE.prefix}a_mask.png"
    loose.parent.mkdir(parents=True)
    loose.write_bytes(b"mask")
    again = _run(tmp_path, images, uploads=[_upload("a_mask.png")], client=client).refs
    return first, again, loose


def test_a_part_reused_from_the_bucket_gets_no_plan(tmp_path):
    first, again, _ = _rerun_onto_a_published_part(tmp_path)

    assert again == first
    assert not _part_dir(tmp_path, again[0]).exists()


def test_a_part_reused_from_the_bucket_leaves_none_of_its_upload_files_staged(tmp_path):
    _, _, loose = _rerun_onto_a_published_part(tmp_path)

    assert not loose.exists()
