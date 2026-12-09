"""Tests for ``segdata_etl.datasets.mermaid``: the annotations read and the label ids."""

from __future__ import annotations

import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from s3_fake import FakeS3
from taxonomy_fixtures import TAXONOMY_VERSION, publish_fixture_taxonomy

from segdata_etl import cli
from segdata_etl.datasets import mermaid
from segdata_spec import DATASET_BUCKET
from segdata_spec.schema import TaxonomyTables

from .conftest import Version, copy_entry, crc8, open_version, png

SOURCE_BUCKET = "coral-reef-training"
PARQUET_KEY = "mermaid/mermaid_confirmed_annotations.parquet"
CUTOFF = "2026-08-12"
BEFORE = datetime(2026, 8, 1, tzinfo=UTC)

# Sorted by (ba_id, gf_id or ""): Rubble, Encrusting, Massive; the name order differs.
RUBBLE = ("aaa", "Rubble", None, None)
ENCRUSTING = ("bbb", "Hard coral", "g2", "Encrusting")
MASSIVE = ("bbb", "Hard coral", "g5", "Massive")

TAXONOMY = TaxonomyTables(
    benthic_attributes=pa.table(
        {"id": ["aaa", "bbb"], "name": ["Rubble", "Hard coral"], "parent_id": [None, None]}
    ),
    growth_forms=pa.table({"id": ["g2", "g5"], "name": ["Encrusting", "Massive"]}),
)
ANNOTATION_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("image_id", pa.string()),
        ("point_id", pa.string()),
        ("row", pa.int64()),
        ("col", pa.int64()),
        ("benthic_attribute_id", pa.string()),
        ("benthic_attribute_name", pa.string()),
        ("growth_form_id", pa.string()),
        ("growth_form_name", pa.string()),
        ("updated_on", pa.timestamp("us", tz="UTC")),
        ("region_id", pa.string()),
        ("region_name", pa.string()),
    ]
)


def ann(
    image_id: str,
    point_id: str,
    row: int,
    col: int,
    label: tuple[str, str, str | None, str | None] = RUBBLE,
    *,
    updated_on: datetime = BEFORE,
    region: tuple[str, str] = ("r1", "Caribbean"),
) -> dict[str, Any]:
    ba_id, ba_name, gf_id, gf_name = label
    return {
        "id": f"ann-{point_id}",
        "image_id": image_id,
        "point_id": point_id,
        "row": row,
        "col": col,
        "benthic_attribute_id": ba_id,
        "benthic_attribute_name": ba_name,
        "growth_form_id": gf_id,
        "growth_form_name": gf_name,
        "updated_on": updated_on,
        "region_id": region[0],
        "region_name": region[1],
    }


def label_ids_by_pair(
    labels: list[tuple[str, str, str | None, str | None]],
    known: dict[tuple[str, str], int],
) -> dict[tuple[str, str | None], int]:
    rows = [ann("i1", f"p{n}", n, n, label) for n, label in enumerate(labels)]
    labelled, _ = mermaid.with_label_ids(pd.DataFrame(rows), known)
    return {
        (r.benthic_attribute_id, r.growth_form_name): int(r.label_id)
        for r in labelled.itertuples(index=False)
    }


def test_earlier_label_id_gaps_are_kept_and_new_pairs_number_from_the_maximum():
    labels = [(ba, ba, None, None) for ba in ("a", "b", "c", "d")]

    ids = label_ids_by_pair(labels, {("a", ""): 1, ("c", ""): 5})

    assert ids == {("a", None): 1, ("c", None): 5, ("b", None): 6, ("d", None): 7}


def test_annotations_replaced_between_their_head_and_get_raise_annotations_changed(monkeypatch):
    fake = FakeS3()
    fake.put("bucket", "annotations.parquet", b"replaced")
    head = fake.head_object
    # The HEAD reports the ETag of the parquet as it was before the replacement.
    monkeypatch.setattr(fake, "head_object", lambda **kw: {**head(**kw), "ETag": '"before"'})

    with pytest.raises(mermaid.AnnotationsChanged, match="rerun the ingest"):
        mermaid.read_annotations(fake, "s3://bucket/annotations.parquet")


def test_annotations_with_a_null_updated_on_are_refused_naming_the_count() -> None:
    fake = FakeS3()
    rows = [ann("i1", "p1", 1, 1), ann("i1", "p2", 2, 2), ann("i1", "p3", 3, 3)]
    rows[0]["updated_on"] = None
    rows[2]["updated_on"] = None
    sink = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows, schema=ANNOTATION_SCHEMA), sink)
    fake.put("bucket", "annotations.parquet", sink.getvalue())

    with pytest.raises(ValueError, match="2 annotations have a null updated_on"):
        mermaid.read_annotations(fake, "s3://bucket/annotations.parquet")


def _seed(s3: FakeS3, rows: list[dict[str, Any]], images: dict[str, bytes]) -> None:
    """Put the annotations parquet and the source images (as ``mermaid/<id>.png``) into ``s3``."""
    sink = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows, schema=ANNOTATION_SCHEMA), sink)
    s3.put(SOURCE_BUCKET, PARQUET_KEY, sink.getvalue())
    for image_id, data in images.items():
        s3.put(SOURCE_BUCKET, f"mermaid/{image_id}.png", data)


def _args(stage: Path, sha: str) -> Any:
    argv = ["build", "mermaid", "--stage-dir", str(stage), "--workers", "2"]
    argv += ["--taxonomy-version", TAXONOMY_VERSION, "--taxonomy-manifest-sha256", sha]
    return cli.build_parser().parse_args([*argv, "--annotation-date-cutoff", CUTOFF])


def _build(s3: FakeS3, repo: Path, tmp_path: Path) -> Version:
    stage = tmp_path / "stage"
    args = _args(stage, publish_fixture_taxonomy(s3, repo, TAXONOMY))
    assert mermaid.build(args, s3) == 0
    return open_version(stage, mermaid.FAMILY)


IMAGES = {"i1": png(8, 6), "i2": png(12, 9)}
ROWS = [
    ann("i1", "p1", 1, 2, ENCRUSTING),
    ann("i1", "p2", 3, 4, RUBBLE),
    ann("i2", "p3", 1, 2, MASSIVE, region=("r2", "Pacific")),
]


def test_build_stages_a_v1_points_version_with_labels_numbered_in_pair_order(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _seed(s3, ROWS, IMAGES)

    staged = _build(s3, repo, tmp_path)

    assert (staged.manifest.schema_version, staged.manifest.kind) == (1, "points")
    assert [
        (r["label_id"], r["name"], r["mermaid_benthic_attribute_id"], r["mermaid_growth_form"])
        for r in staged.labels.to_pylist()
    ] == [
        (1, "Rubble::", "aaa", ""),
        (2, "Hard coral::Encrusting", "bbb", "Encrusting"),
        (3, "Hard coral::Massive", "bbb", "Massive"),
    ]
    assert staged.points is not None
    assert [
        (p["image_id"], p["row"], p["col"], p["label_id"], p["annotator"])
        for p in staged.points.to_pylist()
    ] == [
        ("i1", 1, 2, 2, "default"),
        ("i1", 3, 4, 1, "default"),
        ("i2", 1, 2, 3, "default"),
    ]
    assert [(c["image_id"], c["label_id"], c["n"]) for c in staged.label_counts.to_pylist()] == [
        ("i1", 1, 1),
        ("i1", 2, 1),
        ("i2", 3, 1),
    ]


def test_build_plans_a_copy_of_each_source_image_into_the_mermaid_image_store(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _seed(s3, ROWS, IMAGES)

    staged = _build(s3, repo, tmp_path)

    assert staged.copies == [
        {
            **copy_entry(f"mermaid/{i}.png", IMAGES[i], f"images/mermaid/{i}.png"),
            "src_bucket": SOURCE_BUCKET,
        }
        for i in IMAGES
    ]
    assert staged.uploads == []
    assert {r["image_id"]: r["key"] for r in staged.images.to_pylist()} == {
        "i1": "i1.png",
        "i2": "i2.png",
    }
    assert staged.manifest.source.uri == f"s3://{SOURCE_BUCKET}/{PARQUET_KEY}"
    assert staged.manifest.source.type == "mermaid-confirmed-annotations"


@pytest.mark.parametrize(
    ("updated_on", "kept", "after_cutoff"),
    [
        (datetime(2026, 8, 12, 23, 59, 59, 999999, tzinfo=UTC), True, 0),
        (datetime(2026, 8, 13, tzinfo=UTC), False, 1),
    ],
)
def test_build_leaves_out_annotations_updated_after_the_cutoff_day(
    updated_on: datetime, kept: bool, after_cutoff: int, repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    late = ann("i2", "p4", 5, 5, RUBBLE, updated_on=updated_on)
    _seed(s3, [*ROWS, late], IMAGES)

    staged = _build(s3, repo, tmp_path)

    assert staged.points is not None
    assert ((5, 5) in {(p["row"], p["col"]) for p in staged.points.to_pylist()}) is kept
    assert staged.manifest.stats.dropped["annotation_after_cutoff"] == after_cutoff


def test_build_drops_an_image_missing_at_the_source_with_its_points_and_counts_it(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _seed(s3, ROWS, {"i1": IMAGES["i1"]})

    staged = _build(s3, repo, tmp_path)

    assert staged.images.column("image_id").to_pylist() == ["i1"]
    assert staged.points is not None
    assert set(staged.points.column("image_id").to_pylist()) == {"i1"}
    assert staged.manifest.stats.dropped == {
        "annotation_after_cutoff": 0,
        "image_deleted_at_source": 1,
        "points_of_deleted_images": 1,
        "image_unreadable_header": 0,
        "points_out_of_bounds": 0,
        "all_points_out_of_bounds": 0,
    }


def test_build_refuses_a_benthic_attribute_the_taxonomy_lacks_before_staging(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _seed(s3, [*ROWS, ann("i2", "p9", 3, 3, ("zzz", "Unknown", None, None))], IMAGES)
    stage = tmp_path / "stage"
    args = _args(stage, publish_fixture_taxonomy(s3, repo, TAXONOMY))

    with pytest.raises(ValueError, match=r"benthic attribute ids the taxonomy lacks: \['zzz'\]"):
        mermaid.build(args, s3)

    assert not (stage / DATASET_BUCKET / "datasets").exists()


def test_build_refuses_a_growth_form_the_taxonomy_lacks_before_staging(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _seed(s3, [*ROWS, ann("i2", "p9", 3, 3, ("bbb", "Hard coral", "gzz", "Weird"))], IMAGES)
    stage = tmp_path / "stage"
    args = _args(stage, publish_fixture_taxonomy(s3, repo, TAXONOMY))

    with pytest.raises(ValueError, match=r"growth form ids the taxonomy lacks: \['gzz'\]"):
        mermaid.build(args, s3)

    assert not (stage / DATASET_BUCKET / "datasets").exists()


def test_build_keeps_the_key_of_stored_identical_bytes_and_suffixes_changed_ones(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _seed(s3, ROWS, IMAGES)
    s3.put(DATASET_BUCKET, "images/mermaid/i1.png", IMAGES["i1"])
    s3.put(DATASET_BUCKET, "images/mermaid/i2.png", png(5, 5))

    staged = _build(s3, repo, tmp_path)

    assert {r["image_id"]: r["key"] for r in staged.images.to_pylist()} == {
        "i1": "i1.png",
        "i2": f"i2~{crc8(IMAGES['i2'])}.png",
    }
    assert [copy["dst_key"] for copy in staged.copies] == [
        f"images/mermaid/i2~{crc8(IMAGES['i2'])}.png"
    ]


def test_pair_rows_name_each_pair_and_keep_the_trailing_separator_without_a_growth_form() -> None:
    frame = pd.DataFrame([ann("i1", "p1", 0, 0, RUBBLE), ann("i1", "p2", 1, 1, ENCRUSTING)])
    _, pairs = mermaid.with_label_ids(frame, {})

    assert mermaid._pair_rows(pairs) == [
        {
            "label_id": 1,
            "name": "Rubble::",
            "mermaid_benthic_attribute_id": "aaa",
            "mermaid_benthic_attribute": "Rubble",
            "mermaid_growth_form": "",
            "mapping_source": "identity",
        },
        {
            "label_id": 2,
            "name": "Hard coral::Encrusting",
            "mermaid_benthic_attribute_id": "bbb",
            "mermaid_benthic_attribute": "Hard coral",
            "mermaid_growth_form": "Encrusting",
            "mapping_source": "identity",
        },
    ]


def test_build_drops_points_outside_their_image_and_an_image_left_with_none(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    rows = [
        *ROWS,
        ann("i1", "p4", 6, 0, RUBBLE),
        ann("i3", "p5", 0, 8, RUBBLE),
    ]
    _seed(s3, rows, {**IMAGES, "i3": png(8, 6)})

    staged = _build(s3, repo, tmp_path)

    assert staged.images.column("image_id").to_pylist() == ["i1", "i2"]
    assert staged.points is not None
    assert [(p["image_id"], p["row"], p["col"]) for p in staged.points.to_pylist()] == [
        ("i1", 1, 2),
        ("i1", 3, 4),
        ("i2", 1, 2),
    ]
    assert [copy["dst_key"] for copy in staged.copies] == [
        "images/mermaid/i1.png",
        "images/mermaid/i2.png",
    ]
    assert staged.manifest.stats.dropped == {
        "annotation_after_cutoff": 0,
        "image_deleted_at_source": 0,
        "points_of_deleted_images": 0,
        "image_unreadable_header": 0,
        "points_out_of_bounds": 2,
        "all_points_out_of_bounds": 1,
    }
