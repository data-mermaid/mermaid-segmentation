"""PyArrow schemas for the dataset and taxonomy tables, with conformance checks."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import pyarrow as pa
import pyarrow.compute as pc

from segdata_spec.errors import SchemaValidationError

IMAGES_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("key", pa.string(), nullable=False),
        pa.field("etag", pa.string(), nullable=False),
        pa.field("size", pa.int64(), nullable=False),
        pa.field("crc64nvme", pa.string(), nullable=True),
        pa.field("media_type", pa.string(), nullable=False),
        pa.field("width", pa.int32(), nullable=False),
        pa.field("height", pa.int32(), nullable=False),
        pa.field("group", pa.string(), nullable=False),
        pa.field("mask_key", pa.string(), nullable=True),
        pa.field("mask_etag", pa.string(), nullable=True),
        pa.field("mask_size", pa.int64(), nullable=True),
        pa.field("mask_crc64nvme", pa.string(), nullable=True),
        pa.field("source_fingerprint", pa.string(), nullable=False),
        pa.field("source_name", pa.string(), nullable=True),
        # Dataset-specific extras, serialised as a JSON object string.
        pa.field("attrs", pa.string(), nullable=True),
    ]
)

POINTS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("row", pa.int32(), nullable=False),
        pa.field("col", pa.int32(), nullable=False),
        pa.field("label_id", pa.int32(), nullable=False),
        pa.field("annotator", pa.string(), nullable=False),
    ]
)

LABELS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("label_id", pa.int32(), nullable=False),
        pa.field("name", pa.string(), nullable=False),
        pa.field("mermaid_benthic_attribute_id", pa.string(), nullable=True),
        pa.field("mermaid_benthic_attribute", pa.string(), nullable=True),
        pa.field("mermaid_growth_form", pa.string(), nullable=True),
        # With mermaid_benthic_attribute_id, the key of a MERMAID label across versions: label_id
        # belongs to one version. "" is no growth form; null is an unmapped label.
        pa.field("mermaid_growth_form_id", pa.string(), nullable=True),
        pa.field("mapping_source", pa.string(), nullable=False),
    ]
)

LABEL_COUNTS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("label_id", pa.int32(), nullable=False),
        pa.field("n", pa.int64(), nullable=False),
    ]
)

BENTHIC_ATTRIBUTES_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("name", pa.string(), nullable=False),
        pa.field("parent_id", pa.string(), nullable=True),
    ]
)

GROWTH_FORMS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("name", pa.string(), nullable=False),
    ]
)

FEATURE_INDEX_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("key", pa.string(), nullable=False),
        pa.field("etag", pa.string(), nullable=False),
        pa.field("size", pa.int64(), nullable=False),
        pa.field("crc64nvme", pa.string(), nullable=True),
        pa.field("n_points", pa.int32(), nullable=False),
    ]
)

IMAGES_TABLE = "images.parquet"
POINTS_TABLE = "points.parquet"
LABELS_TABLE = "labels.parquet"
LABEL_COUNTS_TABLE = "stats/label_counts.parquet"
BENTHIC_ATTRIBUTES_TABLE = "benthic_attributes.parquet"
GROWTH_FORMS_TABLE = "growth_forms.parquet"

DATASET_TABLES: dict[str, pa.Schema] = {
    IMAGES_TABLE: IMAGES_SCHEMA,
    POINTS_TABLE: POINTS_SCHEMA,
    LABELS_TABLE: LABELS_SCHEMA,
    LABEL_COUNTS_TABLE: LABEL_COUNTS_SCHEMA,
}

TAXONOMY_TABLES: dict[str, pa.Schema] = {
    BENTHIC_ATTRIBUTES_TABLE: BENTHIC_ATTRIBUTES_SCHEMA,
    GROWTH_FORMS_TABLE: GROWTH_FORMS_SCHEMA,
}


def count_labels(points: pa.Table) -> pa.Table:
    """Build ``stats/label_counts.parquet``: points per ``(image_id, label_id)``, sorted by both."""
    counts = (
        points.group_by(["image_id", "label_id"], use_threads=False)
        .aggregate([("row", "count")])
        .sort_by([("image_id", "ascending"), ("label_id", "ascending")])
    )
    return pa.table(
        {
            "image_id": counts.column("image_id"),
            "label_id": counts.column("label_id"),
            "n": counts.column("row_count"),
        }
    ).cast(LABEL_COUNTS_SCHEMA)


@dataclass(frozen=True)
class DatasetTables:
    """The tables of one dataset version; ``points`` is present exactly for a points dataset."""

    images: pa.Table
    labels: pa.Table
    label_counts: pa.Table
    points: pa.Table | None = None

    def by_file_name(self) -> dict[str, pa.Table]:
        """The tables keyed by their file name in the version, omitting an absent ``points``."""
        named = {IMAGES_TABLE: self.images}
        if self.points is not None:
            named[POINTS_TABLE] = self.points
        named[LABELS_TABLE] = self.labels
        named[LABEL_COUNTS_TABLE] = self.label_counts
        return named


@dataclass(frozen=True)
class TaxonomyTables:
    """The two tables of one taxonomy version."""

    benthic_attributes: pa.Table
    growth_forms: pa.Table

    def by_file_name(self) -> dict[str, pa.Table]:
        """The tables keyed by their file name in the version."""
        return {
            BENTHIC_ATTRIBUTES_TABLE: self.benthic_attributes,
            GROWTH_FORMS_TABLE: self.growth_forms,
        }


def conform(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """Select ``schema``'s columns in order and cast them to its types.

    Raises:
        SchemaValidationError: A column is missing, a value cannot be cast, or a non-nullable
            column holds nulls.
    """
    missing = [name for name in schema.names if name not in table.column_names]
    if missing:
        raise SchemaValidationError(f"table is missing required columns: {missing}")
    try:
        result = table.select(schema.names).cast(schema)
    except (ValueError, pa.ArrowNotImplementedError) as exc:
        # pyarrow raises ValueError for nulls in a non-nullable column and ArrowInvalid for bad values.
        raise SchemaValidationError(f"table does not cast to the schema: {exc}") from exc
    return result


# How many offending ids an error message names.
MAX_LISTED_IDS = 10


def _require_unique(table: pa.Table, column: str, file_name: str) -> None:
    if pc.count_distinct(table.column(column)).as_py() != table.num_rows:
        raise SchemaValidationError(f"{file_name}: {column!r} values are not unique")


def _require_no_nulls(table: pa.Table, column: str, file_name: str) -> None:
    if table.column(column).null_count:
        raise SchemaValidationError(f"{file_name}: {column!r} holds nulls")


def _check_labels(labels: pa.Table) -> pa.ChunkedArray:
    """Check the label table rules of the global-id scheme and return the ``label_id`` column.

    A source's global label id is ``offset + label_id`` with 0 as background, so ids start at 1.
    Names must be unique case-folded, since targets are looked up by name.
    """
    for column in ("label_id", "name"):
        _require_no_nulls(labels, column, LABELS_TABLE)
    _require_unique(labels, "label_id", LABELS_TABLE)
    ids = labels.column("label_id")
    below_one = sorted(set(ids.filter(pc.less(ids, 1)).to_pylist()))
    if below_one:
        raise SchemaValidationError(
            f"{LABELS_TABLE}: label_ids {below_one[:MAX_LISTED_IDS]} are below 1; "
            "0 is background and ids start at 1"
        )
    by_folded: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for name, label_id in zip(labels.column("name").to_pylist(), ids.to_pylist(), strict=True):
        by_folded[name.casefold()].append((name, label_id))
    repeated = [sorted(rows) for _, rows in sorted(by_folded.items()) if len(rows) > 1]
    if repeated:
        raise SchemaValidationError(
            f"{LABELS_TABLE}: names repeat when case-folded, as (name, label_id): "
            f"{repeated[:MAX_LISTED_IDS]}"
        )
    return ids


def _check_known_label_ids(table: pa.Table, file_name: str, known: pa.ChunkedArray) -> None:
    """Check every ``label_id`` of ``table`` is one of the ``known`` ``labels.parquet`` ids."""
    if "label_id" not in table.column_names:
        raise SchemaValidationError(f"{file_name}: missing column 'label_id'")
    id_type = table.schema.field("label_id").type
    if not pa.types.is_integer(id_type):
        raise SchemaValidationError(f"{file_name}: column 'label_id' is {id_type}, not an integer")
    _require_no_nulls(table, "label_id", file_name)
    ids = table.column("label_id")
    bad = sorted(set(ids.filter(pc.invert(pc.is_in(ids, value_set=known))).to_pylist()))
    if bad:
        raise SchemaValidationError(
            f"{file_name}: label_ids {bad[:MAX_LISTED_IDS]} are not label_ids of {LABELS_TABLE}"
        )


def validate_dataset_tables(
    kind: Literal["points", "dense"], tables: Mapping[str, pa.Table]
) -> None:
    """Check cross-table rules on dataset tables keyed by file name.

    Staging passes conformed tables; reading passes the tables as stored, so the label checks
    reject nulls themselves.

    Raises:
        SchemaValidationError: A required table is absent, ``points.parquet`` presence disagrees
            with ``kind``, ids repeat, a ``label_id`` or label ``name`` is null, a ``labels.parquet``
            ``label_id`` is below 1, label names repeat when case-folded, a ``points.parquet`` or
            ``stats/label_counts.parquet`` ``label_id`` is missing, is not an integer, or is not a
            ``label_id`` of ``labels.parquet``,
            ``mask_key`` population disagrees with ``kind``, or a
            row with a ``mask_key`` lacks ``mask_etag`` or ``mask_size``.
    """
    for name in (IMAGES_TABLE, LABELS_TABLE, LABEL_COUNTS_TABLE):
        if name not in tables:
            raise SchemaValidationError(f"missing table {name}")
    if (kind == "points") != (POINTS_TABLE in tables):
        raise SchemaValidationError(f"{POINTS_TABLE} must be present exactly when kind is points")
    images = tables[IMAGES_TABLE]
    _require_unique(images, "image_id", IMAGES_TABLE)
    known = _check_labels(tables[LABELS_TABLE])
    if kind == "points":
        _check_known_label_ids(tables[POINTS_TABLE], POINTS_TABLE, known)
    _check_known_label_ids(tables[LABEL_COUNTS_TABLE], LABEL_COUNTS_TABLE, known)
    masks = images.column("mask_key")
    if kind == "dense" and masks.null_count:
        raise SchemaValidationError("dense dataset: every image needs a mask_key")
    if kind == "dense":
        for column in ("mask_etag", "mask_size"):
            if images.column(column).null_count:
                raise SchemaValidationError(f"dense dataset: every image needs a {column}")
    if kind == "points" and masks.null_count != images.num_rows:
        raise SchemaValidationError("points dataset: mask_key must be null for every image")


def _find_cycle(parents: Mapping[str, str | None]) -> list[str] | None:
    """Return the ids of one parent-chain cycle, or None; a self-parent is a cycle of one."""
    done: set[str] = set()
    for start in parents:
        path: list[str] = []
        on_path: set[str] = set()
        node: str | None = start
        while node is not None and node not in done:
            if node in on_path:
                return path[path.index(node) :]
            path.append(node)
            on_path.add(node)
            node = parents.get(node)
        done.update(path)
    return None


def validate_taxonomy_tables(tables: Mapping[str, pa.Table]) -> None:
    """Check cross-row rules on conformed taxonomy tables keyed by file name.

    Raises:
        SchemaValidationError: ids repeat in either table, a ``parent_id`` is not a benthic
            attribute id, or the parent graph holds a cycle (a self-parent included).
    """
    attributes = tables[BENTHIC_ATTRIBUTES_TABLE]
    _require_unique(attributes, "id", BENTHIC_ATTRIBUTES_TABLE)
    _require_unique(tables[GROWTH_FORMS_TABLE], "id", GROWTH_FORMS_TABLE)
    parents = dict(
        zip(attributes["id"].to_pylist(), attributes["parent_id"].to_pylist(), strict=True)
    )
    unknown = {p for p in parents.values() if p is not None} - parents.keys()
    if unknown:
        raise SchemaValidationError(
            f"benthic_attributes.parquet: unknown parent ids {sorted(unknown)}"
        )
    cycle = _find_cycle(parents)
    if cycle is not None:
        raise SchemaValidationError(
            f"benthic_attributes.parquet: parent cycle through ids {sorted(cycle)}"
        )
