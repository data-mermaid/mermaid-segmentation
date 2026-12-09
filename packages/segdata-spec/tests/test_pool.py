import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pytest
from test_stage import _images

from segdata_spec.errors import (
    ChecksumMismatch,
    ManifestNotFound,
    PinMismatch,
    SchemaValidationError,
)
from segdata_spec.layout import cache_path, pool_labels_prefix, pool_part_prefix
from segdata_spec.manifest import (
    EtlInfo,
    FileEntry,
    ImageStore,
    IngestRef,
    LabelMapping,
    Pin,
    SourceInfo,
    dump_manifest,
)
from segdata_spec.pool import (
    IngestPart,
    LabelRegistry,
    PartStats,
    SeedInfo,
    check_registry_superset,
    content_sha256,
    ingest_id,
    read_part,
    read_registry,
    registry_content_sha256,
    resolve_label_counts,
    resolve_tables,
)
from segdata_spec.schema import (
    IMAGES_SCHEMA,
    LABEL_COUNTS_SCHEMA,
    LABELS_SCHEMA,
    POINTS_SCHEMA,
    conform,
)
from segdata_spec.stage import table_bytes

BUCKET = "seg-bucket"
STORE = ImageStore(bucket="seg-bucket", prefix="images/coralnet/", owner="segdata")
SOURCE = SourceInfo(type="segdata-seed", uri="s3://seg-bucket/datasets/x/", revision="r1")
ETL = EtlInfo(
    package="segdata-etl",
    command="segdata pool seed",
    git_sha="abcdef1234567",
    git_dirty=False,
    uv_lock_sha256="f" * 64,
)
CREATED = datetime(2026, 12, 6, 23, 30, tzinfo=UTC)


def _entry(sha: str) -> FileEntry:
    return FileEntry(sha256=sha, bytes=1, rows=1)


def _part(group: str, files: dict[str, FileEntry] | None = None, **overrides) -> IngestPart:
    fields = {
        "schema_version": 1,
        "family": "coralnet",
        "group": group,
        "ingest_id": "20261206-abcdef0",
        "kind": "points",
        "image_store": STORE,
        "source": SOURCE,
        "etl": ETL,
        "files": files or {},
        "stats": PartStats(n_images=0, n_points=0, image_bytes=0, dropped={}),
        "created_at": CREATED,
        "content_sha256": "0" * 64,
    }
    fields.update(overrides)
    return IngestPart(**fields)


def _part_images(ids: list[str], group: str) -> pa.Table:
    return conform(_images([(i, f"e-{i}", 10, group) for i in ids]), IMAGES_SCHEMA)


def _part_points(rows: list[tuple[str, int, int, int, str]]) -> pa.Table:
    """Rows are (image_id, row, col, label_id, annotator)."""
    return conform(
        pa.table(
            {
                "image_id": [r[0] for r in rows],
                "row": [r[1] for r in rows],
                "col": [r[2] for r in rows],
                "label_id": [r[3] for r in rows],
                "annotator": [r[4] for r in rows],
            }
        ),
        POINTS_SCHEMA,
    )


def _registry(rows: list[tuple[int, str, str | None]]) -> pa.Table:
    """Rows are (label_id, name, mermaid_benthic_attribute_id)."""
    return conform(
        pa.table(
            {
                "label_id": [r[0] for r in rows],
                "name": [r[1] for r in rows],
                "mermaid_benthic_attribute_id": pa.array([r[2] for r in rows], pa.string()),
                "mermaid_benthic_attribute": pa.nulls(len(rows), pa.string()),
                "mermaid_growth_form": pa.nulls(len(rows), pa.string()),
                "mapping_source": ["identity"] * len(rows),
            }
        ),
        LABELS_SCHEMA,
    )


LABELS = _registry([(5, "x", None), (6, "y", "ba-6"), (9, "unused", None)])


def _two_parts():
    first = (
        _part("g1"),
        {
            "images.parquet": _part_images(["c", "a"], "g1"),
            "points.parquet": _part_points(
                [
                    ("c", 1, 1, 5, "default"),
                    ("a", 2, 2, 5, "z"),
                    ("a", 2, 2, 6, "y"),
                    ("a", 1, 1, 5, "default"),
                ]
            ),
        },
    )
    second = (
        _part("g2"),
        {
            "images.parquet": _part_images(["d", "b"], "g2"),
            "points.parquet": _part_points([("d", 0, 0, 5, "default"), ("b", 3, 3, 6, "default")]),
        },
    )
    return first, second


def test_content_sha256_hashes_the_sorted_file_lines_whatever_the_insertion_order():
    forward = {"images.parquet": _entry("1" * 64), "points.parquet": _entry("2" * 64)}
    backward = {"points.parquet": _entry("2" * 64), "images.parquet": _entry("1" * 64)}
    changed = {"images.parquet": _entry("1" * 64), "points.parquet": _entry("3" * 64)}

    assert content_sha256(forward, {}) == (
        "f0983dd7cae389386030cf2f62fb844d8f14c776b981ed8d2211466a82dd6314"
    )
    assert content_sha256(backward, {}) == content_sha256(forward, {})
    assert content_sha256(changed, {}) != content_sha256(forward, {})


def test_content_sha256_adds_a_sorted_dropped_line_of_the_nonzero_counts():
    files = {"images.parquet": _entry("1" * 64), "points.parquet": _entry("2" * 64)}

    assert content_sha256(files, {"corrupt": 2, "none": 0, "blank": 1}) == (
        "3989939e090d1faf7fadc9a7659b4e052d4cd3105fcd4b9844add142fc265ce5"
    )
    assert content_sha256(files, {"none": 0}) == content_sha256(files, {})


def test_registry_content_sha256_hashes_the_file_lines_then_the_mapping_and_seed_lines():
    files = {"labels.parquet": _entry("1" * 64)}
    mapping = LabelMapping(source="identity", sha256="9" * 64, n_labels=1, n_mapped=0)
    seed = SeedInfo(
        pin=Pin(name="coralnet-raw", version="20261101-1111111", manifest_sha256="e" * 64),
        dropped={},
    )

    # sha256 of "labels.parquet:1…1\nlabel_mapping:{sorted compact JSON}\nseed:null\n".
    assert registry_content_sha256(files, mapping, None) == (
        "a015663fb775027dc6676b83304328c55eda68e9597e01aa61184523fc7394dc"
    )
    assert registry_content_sha256(files, mapping, seed) != registry_content_sha256(
        files, mapping, None
    )
    assert registry_content_sha256(files, None, None) != registry_content_sha256(
        files, mapping, None
    )


def test_registry_content_sha256_appends_a_taxonomy_line_only_when_there_is_a_taxonomy():
    files = {"labels.parquet": _entry("1" * 64)}
    taxonomy = Pin(name="taxonomy", version="20261101-2222222", manifest_sha256="d" * 64)

    # sha256 of "labels.parquet:1…1\nlabel_mapping:null\nseed:null\ntaxonomy:{sorted compact
    # JSON: manifest_sha256 "d…d", name "taxonomy", version "20261101-2222222"}\n".
    assert registry_content_sha256(files, None, None, taxonomy=taxonomy) == (
        "bab426ed30962d5cebf61a06eee7d69549d1dbb49262480c64b5fa9c602b0cff"
    )
    assert registry_content_sha256(files, None, None, taxonomy=taxonomy) != (
        registry_content_sha256(files, None, None, taxonomy=None)
    )


def test_registry_content_sha256_ignores_the_label_mapping_git_ref_but_not_its_sha256():
    files = {"labels.parquet": _entry("1" * 64)}
    at_one = LabelMapping(
        source="curated", sha256="9" * 64, n_labels=1, n_mapped=0, git_ref="aaaaaaa"
    )
    at_two = at_one.model_copy(update={"git_ref": "bbbbbbb"})
    other_file = at_one.model_copy(update={"sha256": "8" * 64})

    assert registry_content_sha256(files, at_one, None) == registry_content_sha256(
        files, at_two, None
    )
    assert registry_content_sha256(files, at_one, None) != registry_content_sha256(
        files, other_file, None
    )


def test_registry_content_sha256_appends_parts_and_dropped_lines_only_when_set():
    files = {"labels.parquet": _entry("1" * 64)}
    head = b"labels.parquet:" + b"1" * 64 + b"\nlabel_mapping:null\nseed:null\n"

    unset = registry_content_sha256(files, None, None, None, None, None)

    assert unset == hashlib.sha256(head).hexdigest()
    assert registry_content_sha256(files, None, None, parts={"g": "x"}) == (
        hashlib.sha256(head + b'parts:{"g":"x"}\n').hexdigest()
    )
    assert registry_content_sha256(files, None, None, dropped={"corrupt": 2}) == (
        hashlib.sha256(head + b'dropped:{"corrupt":2}\n').hexdigest()
    )


def test_a_registry_serializes_parts_and_dropped_only_when_set():
    base = {
        "schema_version": 1,
        "family": "coralnet",
        "ingest_id": "20261206-abcdef0",
        "files": {},
        "source": {"type": "test", "uri": "s3://src/", "revision": "r1"},
        "etl": {
            "package": "segdata-etl",
            "command": "c",
            "git_sha": "abc",
            "git_dirty": False,
            "uv_lock_sha256": "f" * 64,
        },
        "created_at": "2026-12-06T10:00:00Z",
        "content_sha256": "0" * 64,
    }
    bare = LabelRegistry.model_validate(base)
    full = LabelRegistry.model_validate({**base, "parts": {"g": "x"}, "dropped": {"corrupt": 2}})

    assert not {"parts", "dropped"} & json.loads(bare.model_dump_json()).keys()
    dumped = json.loads(full.model_dump_json())
    assert (dumped["parts"], dumped["dropped"]) == ({"g": "x"}, {"corrupt": 2})
    assert (bare.parts, bare.dropped) == (None, None)


def test_ingest_id_is_the_creation_date_and_the_content_sha7():
    assert ingest_id(CREATED, "abcdef0123456789" + "0" * 48) == "20261206-abcdef0"


@pytest.mark.parametrize(
    "new",
    [
        _registry([(5, "x", None), (6, "y", "ba-6"), (7, "z", None)]),
        _registry([(5, "x-renamed", None), (6, "y", "ba-6")]),
    ],
    ids=["append", "rename"],
)
def test_check_registry_superset_accepts_an_append_or_a_rename(new):
    check_registry_superset(_registry([(5, "x", None), (6, "y", "ba-6")]), new)


def _registry_with_attribute(rows: list[tuple[int, str | None, str | None]]) -> pa.Table:
    """Rows are (label_id, mermaid_benthic_attribute_id, mermaid_benthic_attribute)."""
    base = _registry([(r[0], f"n{r[0]}", r[1]) for r in rows])
    index = base.schema.get_field_index("mermaid_benthic_attribute")
    return base.set_column(
        index, base.schema.field(index), pa.array([r[2] for r in rows], pa.string())
    )


def test_check_registry_superset_accepts_a_change_in_a_renamable_column():
    check_registry_superset(
        _registry_with_attribute([(5, "ba-5", "Acropora")]),
        _registry_with_attribute([(5, "ba-5", "Acropora sp.")]),
        renamable=("name", "mermaid_benthic_attribute"),
    )


def test_check_registry_superset_refuses_a_change_outside_the_renamable_columns():
    with pytest.raises(SchemaValidationError, match=r"label_ids \[5\] changed"):
        check_registry_superset(
            _registry_with_attribute([(5, "ba-5", "Acropora")]),
            _registry_with_attribute([(5, "ba-other", "Acropora")]),
            renamable=("name", "mermaid_benthic_attribute"),
        )


@pytest.mark.parametrize(
    ("new", "match"),
    [
        (_registry([(5, "x", None)]), r"label_ids \[6\] are missing"),
        (_registry([(5, "x", None), (6, "y", "ba-other")]), r"label_ids \[6\] changed"),
    ],
    ids=["dropped-id", "changed-row"],
)
def test_check_registry_superset_refuses_a_registry_that_is_not_a_superset(new, match):
    with pytest.raises(SchemaValidationError, match=match):
        check_registry_superset(_registry([(5, "x", None), (6, "y", "ba-6")]), new)


@pytest.mark.parametrize(
    ("prev", "new", "match"),
    [
        (
            _registry([(5, "x", None), (9, "z", None)]),
            _registry([(5, "x", None), (7, "w", None), (9, "z", None)]),
            r"added label_ids \[7\] are not above the largest earlier id 9",
        ),
        (
            _registry([(5, "x", None), (6, "y", None), (6, "y2", None)]),
            _registry([(5, "x", None), (6, "y", None), (7, "z", None)]),
            r"earlier registry repeats label_ids \[6\]",
        ),
        (
            _registry([(5, "x", None), (6, "y", None)]),
            _registry([(5, "x", None), (6, "y", None), (6, "y2", None)]),
            r"newer registry repeats label_ids \[6\]",
        ),
    ],
    ids=["added-id-between-earlier-ids", "repeated-id-in-prev", "repeated-id-in-new"],
)
def test_check_registry_superset_refuses_bad_ids(prev, new, match):
    with pytest.raises(SchemaValidationError, match=match):
        check_registry_superset(prev, new)


def test_external_ids_admit_an_added_id_between_earlier_ids():
    prev = _registry([(5, "x", None), (9, "z", None)])

    check_registry_superset(
        prev, _registry([(5, "x", None), (7, "w", None), (9, "z", None)]), external_ids=True
    )


def test_external_ids_still_refuse_a_dropped_earlier_id():
    prev = _registry([(5, "x", None), (9, "z", None)])

    with pytest.raises(SchemaValidationError, match=r"label_ids \[9\] are missing"):
        check_registry_superset(
            prev, _registry([(5, "x", None), (7, "w", None)]), external_ids=True
        )


def test_resolve_tables_sorts_rows_stably_whatever_the_part_order():
    first, second = _two_parts()

    images, points, _ = resolve_tables([first, second], LABELS, "points")
    images_rev, points_rev, _ = resolve_tables([second, first], LABELS, "points")

    assert images.column("image_id").to_pylist() == ["a", "b", "c", "d"]
    assert points is not None
    assert [(r["image_id"], r["row"], r["col"], r["annotator"]) for r in points.to_pylist()] == [
        ("a", 1, 1, "default"),
        ("a", 2, 2, "z"),
        ("a", 2, 2, "y"),
        ("b", 3, 3, "default"),
        ("c", 1, 1, "default"),
        ("d", 0, 0, "default"),
    ]
    assert points_rev is not None
    assert table_bytes(images_rev) == table_bytes(images)
    assert table_bytes(points_rev) == table_bytes(points)


def test_resolve_tables_returns_the_registry_whole():
    _, _, labels = resolve_tables(list(_two_parts()), LABELS, "points")

    assert labels.column("label_id").to_pylist() == [5, 6, 9]
    assert labels.equals(LABELS)


@pytest.mark.parametrize(
    "override",
    [
        {"image_store": ImageStore(bucket="other", prefix="images/coralnet/", owner="segdata")},
        {"family": "mermaid"},
        {"kind": "dense"},
    ],
    ids=["image-store", "family", "kind"],
)
def test_resolve_tables_refuses_parts_that_disagree(override):
    first, (_, tables) = _two_parts()
    odd = (_part("g2", **override), tables)

    with pytest.raises(SchemaValidationError, match="parts disagree"):
        resolve_tables([first, odd], LABELS, "points")


def test_resolve_tables_refuses_agreeing_parts_of_another_kind():
    parts = [
        (_part("g1", kind="dense"), {"images.parquet": _part_images(["a"], "g1")}),
        (_part("g2", kind="dense"), {"images.parquet": _part_images(["b"], "g2")}),
    ]

    with pytest.raises(SchemaValidationError, match="differ from kind 'points'"):
        resolve_tables(parts, LABELS, "points")


def test_resolve_tables_refuses_an_image_id_in_two_parts():
    first, (part, tables) = _two_parts()
    clash = {**tables, "images.parquet": _part_images(["a", "b"], "g2")}

    with pytest.raises(SchemaValidationError, match=r"image_ids \['a'\]"):
        resolve_tables([first, (part, clash)], LABELS, "points")


def _dense_images(ids: list[str], group: str) -> pa.Table:
    table = _part_images(ids, group)
    n = len(ids)
    for name, values in (
        ("mask_key", [f"{i}.png" for i in ids]),
        ("mask_etag", ["me"] * n),
        ("mask_size", [5] * n),
    ):
        index = table.schema.get_field_index(name)
        table = table.set_column(
            index, table.schema.field(index), pa.array(values, table.schema.field(index).type)
        )
    return table


def test_resolve_tables_of_a_dense_family_has_no_points_and_keeps_the_masks():
    parts = [
        (_part("g2", kind="dense"), {"images.parquet": _dense_images(["d", "b"], "g2")}),
        (_part("g1", kind="dense"), {"images.parquet": _dense_images(["a"], "g1")}),
    ]

    images, points, _ = resolve_tables(parts, LABELS, "dense")

    assert points is None
    assert images.column("mask_key").to_pylist() == ["a.png", "b.png", "d.png"]


def _counts(rows: list[tuple[str, int, int]]) -> pa.Table:
    """Rows are (image_id, label_id, n)."""
    return conform(
        pa.table(
            {
                "image_id": [r[0] for r in rows],
                "label_id": [r[1] for r in rows],
                "n": [r[2] for r in rows],
            }
        ),
        LABEL_COUNTS_SCHEMA,
    )


def test_resolve_label_counts_sorts_by_image_and_label_whatever_the_part_order():
    parts = [
        (
            _part("g2", kind="dense"),
            {"stats/label_counts.parquet": _counts([("d", 5, 4), ("b", 6, 2), ("b", 5, 1)])},
        ),
        (
            _part("g1", kind="dense"),
            {"stats/label_counts.parquet": _counts([("c", 6, 7), ("a", 5, 3)])},
        ),
    ]

    counts = resolve_label_counts(parts)

    assert [(r["image_id"], r["label_id"], r["n"]) for r in counts.to_pylist()] == [
        ("a", 5, 3),
        ("b", 5, 1),
        ("b", 6, 2),
        ("c", 6, 7),
        ("d", 5, 4),
    ]


def test_resolve_label_counts_refuses_points_parts():
    first, _ = _two_parts()

    with pytest.raises(SchemaValidationError, match="differ from kind 'dense'"):
        resolve_label_counts([first])


def _write_part(root: Path, group: str, images: pa.Table) -> IngestRef:
    """Lay a part out under ``root`` as staging would; return its ref."""
    data = table_bytes(images)
    files = {
        "images.parquet": FileEntry(
            sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), rows=images.num_rows
        )
    }
    part = _part(group, files=files, kind="dense")
    part_dir = cache_path(root, BUCKET, pool_part_prefix("coralnet", group, part.ingest_id))
    part_dir.mkdir(parents=True, exist_ok=True)
    (part_dir / "images.parquet").write_bytes(data)
    ingest = dump_manifest(part)
    (part_dir / "ingest.json").write_bytes(ingest)
    return IngestRef(
        group=group, ingest_id=part.ingest_id, sha256=hashlib.sha256(ingest).hexdigest()
    )


def test_read_part_reads_from_the_first_dir_that_holds_the_part(tmp_path):
    stage, cache, empty = tmp_path / "stage", tmp_path / "cache", tmp_path / "empty"
    images = _dense_images(["a"], "g1")
    ref = _write_part(stage, "g1", images)
    _write_part(cache, "g1", images)
    corrupt = cache_path(cache, BUCKET, pool_part_prefix("coralnet", "g1", ref.ingest_id))
    (corrupt / "images.parquet").write_bytes(b"corrupt")

    part, blobs = read_part((stage, cache), BUCKET, "coralnet", ref)
    _, from_second = read_part((empty, stage), BUCKET, "coralnet", ref)

    assert part.group == "g1"
    assert blobs == {"images.parquet": table_bytes(images)}
    assert from_second == blobs


def _corrupt_table(root: Path, ref: IngestRef) -> IngestRef:
    part_dir = cache_path(root, BUCKET, pool_part_prefix("coralnet", ref.group, ref.ingest_id))
    (part_dir / "images.parquet").write_bytes(b"corrupt")
    return ref


@pytest.mark.parametrize(
    ("damage", "error"),
    [
        (lambda root, ref: ref.model_copy(update={"sha256": "0" * 64}), PinMismatch),
        (_corrupt_table, ChecksumMismatch),
        (lambda root, ref: ref.model_copy(update={"group": "g9"}), ManifestNotFound),
    ],
    ids=["ingest-sha", "table-bytes", "absent"],
)
def test_read_part_refuses_a_part_that_does_not_match_its_ref(tmp_path, damage, error):
    ref = _write_part(tmp_path, "g1", _dense_images(["a"], "g1"))

    with pytest.raises(error):
        read_part((tmp_path,), BUCKET, "coralnet", damage(tmp_path, ref))


def test_read_registry_refuses_an_ingest_sha_mismatch(tmp_path):
    registry = LabelRegistry(
        schema_version=1,
        family="coralnet",
        ingest_id="20261206-abcdef0",
        files={},
        source=SOURCE,
        etl=ETL,
        created_at=CREATED,
        content_sha256="0" * 64,
    )
    registry_dir = cache_path(tmp_path, BUCKET, pool_labels_prefix("coralnet", registry.ingest_id))
    registry_dir.mkdir(parents=True)
    (registry_dir / "ingest.json").write_bytes(dump_manifest(registry))

    with pytest.raises(PinMismatch):
        read_registry((tmp_path,), BUCKET, "coralnet", registry.ingest_id, "0" * 64)
