import re

import pyarrow as pa
import pytest

from segdata_spec.errors import SchemaValidationError
from segdata_spec.schema import (
    DATASET_TABLES,
    IMAGES_SCHEMA,
    POINTS_SCHEMA,
    DatasetTables,
    conform,
    count_labels,
    validate_dataset_tables,
    validate_taxonomy_tables,
)


def _images(
    ids=("a", "b"), mask_key=None, mask_etag=None, mask_size=None, source_name=None
) -> pa.Table:
    n = len(ids)
    masks = list(mask_key) if mask_key is not None else [None] * n
    # Rows with a mask get a full fingerprint unless the caller overrides the column.
    etags = mask_etag if mask_etag is not None else ["me" if m else None for m in masks]
    sizes = mask_size if mask_size is not None else [5 if m else None for m in masks]
    return pa.table(
        {
            "image_id": list(ids),
            "key": [f"images/d/g/{i}.jpg" for i in ids],
            "etag": ["e"] * n,
            "size": [10] * n,
            "crc64nvme": [None] * n,
            "media_type": ["image/jpeg"] * n,
            "width": [4] * n,
            "height": [4] * n,
            "group": ["g"] * n,
            "mask_key": masks,
            "mask_etag": list(etags),
            "mask_size": list(sizes),
            "mask_crc64nvme": [None] * n,
            "source_fingerprint": ["fp"] * n,
            "source_name": source_name if source_name is not None else [None] * n,
            "attrs": [None] * n,
        }
    )


def _points(label_ids=(7,)) -> pa.Table:
    n = len(label_ids)
    return pa.table(
        {
            "image_id": ["a"] * n,
            "row": [1] * n,
            "col": [2] * n,
            "label_id": list(label_ids),
            "annotator": ["default"] * n,
        }
    )


def _labels(ids=(7, 8), names=None) -> pa.Table:
    n = len(ids)
    return pa.table(
        {
            "label_id": list(ids),
            "name": list(names) if names is not None else [f"l{i}" for i in ids],
            "mermaid_benthic_attribute_id": [None] * n,
            "mermaid_benthic_attribute": [None] * n,
            "mermaid_growth_form": [None] * n,
            "mermaid_growth_form_id": [None] * n,
            "mapping_source": ["identity"] * n,
        }
    )


def _counts(ids=(7,)) -> pa.Table:
    return pa.table({"image_id": ["a"] * len(ids), "label_id": list(ids), "n": [1] * len(ids)})


def _tables(
    *, points: bool, images=None, labels=None, point_ids=(7,), count_ids=(7,)
) -> dict[str, pa.Table]:
    tables = {
        "images.parquet": images if images is not None else _images(),
        "labels.parquet": labels if labels is not None else _labels(),
        "stats/label_counts.parquet": _counts(count_ids),
    }
    if points:
        tables["points.parquet"] = _points(point_ids)
    return {name: conform(t, DATASET_TABLES[name]) for name, t in tables.items()}


def test_conform_selects_casts_and_orders_columns():
    table = pa.table(
        {
            "annotator": ["default"],
            "extra": [1],
            "col": pa.array([2], pa.int64()),
            "row": pa.array([1], pa.int64()),
            "label_id": pa.array([7], pa.int64()),
            "image_id": ["a"],
        }
    )

    result = conform(table, POINTS_SCHEMA)

    assert result.schema.equals(POINTS_SCHEMA)
    assert result.schema.field("row").type == pa.int32()
    assert result.to_pylist() == [
        {"image_id": "a", "row": 1, "col": 2, "label_id": 7, "annotator": "default"}
    ]


def test_conform_names_the_missing_column():
    table = _images().drop_columns(["group"])

    with pytest.raises(SchemaValidationError, match="group"):
        conform(table, IMAGES_SCHEMA)


def test_valid_tables_pass():
    validate_dataset_tables("points", _tables(points=True))
    validate_dataset_tables(
        "dense", _tables(points=False, images=_images(mask_key=["m/a.png", "m/b.png"]))
    )


@pytest.mark.parametrize(
    ("kind", "tables"),
    [
        ("points", _tables(points=True, images=_images(ids=("a", "a")))),
        ("points", _tables(points=True, labels=_labels(ids=(7, 7)))),
        ("points", _tables(points=False)),
        ("dense", _tables(points=True, images=_images(mask_key=["m/a.png", "m/b.png"]))),
        ("points", _tables(points=True, images=_images(mask_key=["m/a.png", None]))),
        (
            "dense",
            _tables(
                points=False,
                images=_images(mask_key=["m/a.png", "m/b.png"], mask_etag=["me", None]),
            ),
        ),
    ],
    ids=[
        "duplicate-image-id",
        "duplicate-label-id",
        "points-kind-without-points",
        "dense-kind-with-points",
        "points-kind-with-mask-key",
        "dense-kind-null-mask-etag",
    ],
)
def test_invalid_table_sets_are_rejected(kind, tables):
    with pytest.raises(SchemaValidationError):
        validate_dataset_tables(kind, tables)


@pytest.mark.parametrize(
    "name",
    ["images.parquet", "labels.parquet", "stats/label_counts.parquet"],
)
def test_a_missing_required_table_is_named(name):
    tables = _tables(points=True)
    del tables[name]

    with pytest.raises(SchemaValidationError, match=re.escape(f"missing table {name}")):
        validate_dataset_tables("points", tables)


@pytest.mark.parametrize(
    ("kind", "tables", "match"),
    [
        ("points", _tables(points=True, labels=_labels(ids=(0, 7))), r"\[0\] are below 1"),
        ("points", _tables(points=True, labels=_labels(ids=(-1, 7))), r"\[-1\] are below 1"),
        (
            "dense",
            _tables(
                points=False,
                images=_images(mask_key=["m/a.png", "m/b.png"]),
                labels=_labels(ids=(7, 8), names=("Acropora", "acropora")),
            ),
            r"case-folded.*\[\('Acropora', 7\), \('acropora', 8\)\]",
        ),
        ("points", _tables(points=True, point_ids=(7, 0)), r"\[0\] are not label_ids"),
        ("points", _tables(points=True, point_ids=(9,)), r"\[9\] are not label_ids"),
        (
            "points",
            _tables(points=True, labels=_labels(ids=(1, 9)), point_ids=(1, 5, 9)),
            r"points\.parquet: label_ids \[5\] are not label_ids of labels\.parquet",
        ),
        (
            "points",
            _tables(points=True, count_ids=(7, 99)),
            r"stats/label_counts\.parquet: label_ids \[99\] are not label_ids of labels\.parquet",
        ),
        (
            "dense",
            _tables(
                points=False,
                images=_images(mask_key=["m/a.png", "m/b.png"]),
                count_ids=(7, 99),
            ),
            r"stats/label_counts\.parquet: label_ids \[99\] are not label_ids of labels\.parquet",
        ),
    ],
    ids=[
        "label-id-zero",
        "label-id-negative",
        "case-folded-duplicate-name",
        "point-id-zero",
        "point-id-above-max",
        "point-id-in-a-gap-of-the-label-ids",
        "count-id-unknown-points",
        "count-id-unknown-dense",
    ],
)
def test_label_table_rules_reject_the_tables(kind, tables, match):
    with pytest.raises(SchemaValidationError, match=match):
        validate_dataset_tables(kind, tables)


@pytest.mark.parametrize(
    ("file_name", "column"),
    [
        ("labels.parquet", "name"),
        ("labels.parquet", "label_id"),
        ("points.parquet", "label_id"),
        ("stats/label_counts.parquet", "label_id"),
    ],
)
def test_a_null_label_column_is_rejected_on_unconformed_tables(file_name, column):
    # The read path passes tables as stored, without conform's non-null cast.
    tables = _tables(points=True)
    table = tables[file_name]
    index = table.schema.get_field_index(column)
    nulls = pa.nulls(table.num_rows, table.schema.field(column).type)
    tables[file_name] = table.set_column(index, pa.field(column, nulls.type), nulls)

    with pytest.raises(SchemaValidationError, match=f"{column!r} holds nulls"):
        validate_dataset_tables("points", tables)


@pytest.mark.parametrize("file_name", ["points.parquet", "stats/label_counts.parquet"])
@pytest.mark.parametrize(
    ("change", "message"),
    [("dropped", "missing column 'label_id'"), ("string", "not an integer")],
)
def test_a_missing_or_non_integer_label_id_is_rejected_on_unconformed_tables(
    file_name, change, message
):
    # The read path passes tables as stored, so the column may be absent or mistyped.
    tables = _tables(points=True)
    table = tables[file_name]
    if change == "dropped":
        tables[file_name] = table.drop_columns(["label_id"])
    else:
        index = table.schema.get_field_index("label_id")
        strings = table.column("label_id").cast(pa.string())
        tables[file_name] = table.set_column(index, pa.field("label_id", pa.string()), strings)

    with pytest.raises(SchemaValidationError, match=re.escape(file_name) + ".*" + message):
        validate_dataset_tables("points", tables)


def test_dense_kind_rejects_a_null_mask_key_alone():
    images = _images(mask_key=["m/a.png", None], mask_etag=["me", "me"], mask_size=[5, 5])

    with pytest.raises(SchemaValidationError, match="mask_key"):
        validate_dataset_tables("dense", _tables(points=False, images=images))


def _taxonomy(attributes: list[tuple[str, str | None]], growth_forms=("g1", "g2")):
    return {
        "benthic_attributes.parquet": pa.table(
            {
                "id": [a for a, _ in attributes],
                "name": [f"n{a}" for a, _ in attributes],
                "parent_id": [p for _, p in attributes],
            }
        ),
        "growth_forms.parquet": pa.table(
            {"id": list(growth_forms), "name": [f"n{g}" for g in growth_forms]}
        ),
    }


def test_a_valid_taxonomy_tree_is_accepted():
    validate_taxonomy_tables(_taxonomy([("1", None), ("2", "1"), ("3", "2")]))


@pytest.mark.parametrize(
    ("tables", "match"),
    [
        (_taxonomy([("1", None), ("1", None)]), "benthic_attributes.parquet.*unique"),
        (_taxonomy([("1", None)], growth_forms=("g1", "g1")), "growth_forms.parquet.*unique"),
        (_taxonomy([("1", None), ("2", "99")]), "unknown parent ids.*99"),
        (_taxonomy([("1", "1")]), "cycle"),
        (_taxonomy([("a", "b"), ("b", "a")]), "cycle.*'a', 'b'"),
        (_taxonomy([("c", "a"), ("a", "b"), ("b", "a")]), "cycle.*'a', 'b'\\]"),
    ],
    ids=[
        "duplicate-attribute-id",
        "duplicate-growth-form-id",
        "dangling-parent",
        "self-parent",
        "two-node-cycle",
        "cycle-reached-through-a-tail",
    ],
)
def test_invalid_taxonomy_tables_are_rejected(tables, match):
    with pytest.raises(SchemaValidationError, match=match):
        validate_taxonomy_tables(tables)


@pytest.mark.parametrize(
    ("with_points", "expected"),
    [
        (False, ["images.parquet", "labels.parquet", "stats/label_counts.parquet"]),
        (
            True,
            ["images.parquet", "points.parquet", "labels.parquet", "stats/label_counts.parquet"],
        ),
    ],
    ids=["without-points", "with-points"],
)
def test_dataset_tables_by_file_name_keys(with_points, expected):
    tables = _tables(points=with_points)
    dataset = DatasetTables(
        images=tables["images.parquet"],
        labels=tables["labels.parquet"],
        label_counts=tables["stats/label_counts.parquet"],
        points=tables.get("points.parquet"),
    )

    assert list(dataset.by_file_name()) == expected


def test_count_labels_counts_points_per_image_and_label_sorted_by_image_then_label() -> None:
    rows = [("b", 0, 0, 5), ("a", 0, 0, 7), ("a", 1, 1, 5), ("a", 2, 2, 5)]
    points = pa.table(
        {
            "image_id": [r[0] for r in rows],
            "row": [r[1] for r in rows],
            "col": [r[2] for r in rows],
            "label_id": [r[3] for r in rows],
            "annotator": ["default"] * len(rows),
        }
    )
    assert count_labels(points).to_pylist() == [
        {"image_id": "a", "label_id": 5, "n": 2},
        {"image_id": "a", "label_id": 7, "n": 1},
        {"image_id": "b", "label_id": 5, "n": 1},
    ]
