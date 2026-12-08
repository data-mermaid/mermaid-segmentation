"""Compare an old version's tables with its republished version.

Each table is ``identical`` (same bytes), ``logically equal`` (same schema and rows once both sides
are sorted canonically) or ``differs``, with the count of distinct rows only on each side. The
counts come from left-anti joins on every column, in which nulls compare equal. The manifests,
and so ``stats.dropped``, are not compared.
"""

from __future__ import annotations

import io

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from segdata_spec.schema import IMAGES_TABLE, LABEL_COUNTS_TABLE, LABELS_TABLE, POINTS_TABLE

# Each table's canonical sort keys; points then sort by their remaining columns.
_SORT_KEYS: dict[str, tuple[str, ...]] = {
    IMAGES_TABLE: ("image_id",),
    POINTS_TABLE: ("image_id", "row", "col"),
    LABELS_TABLE: ("label_id",),
    LABEL_COUNTS_TABLE: ("image_id", "label_id"),
}
# The tables compared, in report order.
TABLES = tuple(_SORT_KEYS)


def _canonical(table: pa.Table, name: str) -> pa.Table:
    keys = list(_SORT_KEYS[name])
    if name == POINTS_TABLE:
        keys += [column for column in table.column_names if column not in keys]
    return table.sort_by([(key, "ascending") for key in keys])


def _fill_value(type_: pa.DataType) -> pa.Scalar:
    """Return the value a null of ``type_`` is filled with; its null flag column tells them apart."""
    if pa.types.is_string(type_) or pa.types.is_large_string(type_):
        return pa.scalar("", type_)
    if pa.types.is_integer(type_) or pa.types.is_floating(type_):
        return pa.scalar(0, type_)
    if pa.types.is_boolean(type_):
        return pa.scalar(False)
    raise ValueError(f"verify-republish cannot compare a column of type {type_}")


def _distinct_null_safe(table: pa.Table) -> pa.Table:
    """Return the distinct rows of ``table``, each column paired with a null flag.

    Joins never match nulls, so each null is filled and flagged: null then equals null only.
    """
    columns: dict[str, pa.ChunkedArray] = {}
    for name in table.column_names:
        column = table.column(name)
        columns[f"{name}__null"] = pc.is_null(column)
        columns[name] = pc.fill_null(column, _fill_value(column.type))
    encoded = pa.table(columns)
    return encoded.group_by(encoded.column_names, use_threads=False).aggregate([])


def _only_left(left: pa.Table, right: pa.Table) -> int:
    return left.join(right, keys=left.column_names, join_type="left anti").num_rows


def _mismatch_counts(old: pa.Table | None, new: pa.Table | None) -> tuple[int, int]:
    """Count the distinct rows only in ``old`` and only in ``new``, with nulls comparing equal.

    Tables of different schemas share no row, and an absent table has none.
    """
    old_rows = None if old is None else _distinct_null_safe(old)
    new_rows = None if new is None else _distinct_null_safe(new)
    if old_rows is None or new_rows is None or not old_rows.schema.equals(new_rows.schema):
        return (
            0 if old_rows is None else old_rows.num_rows,
            0 if new_rows is None else new_rows.num_rows,
        )
    return _only_left(old_rows, new_rows), _only_left(new_rows, old_rows)


def _read(data: bytes | None) -> pa.Table | None:
    return None if data is None else pq.read_table(io.BytesIO(data))


def compare_table(name: str, old: bytes | None, new: bytes | None) -> str:
    """Return the verdict on one table: ``identical``, ``logically equal`` or ``differs (...)``.

    ``None`` is a table the version does not hold.
    """
    if old is not None and old == new:
        return "identical"
    old_table, new_table = _read(old), _read(new)
    if (
        old_table is not None
        and new_table is not None
        and old_table.schema.equals(new_table.schema)
        and _canonical(old_table, name).equals(_canonical(new_table, name))
    ):
        return "logically equal"
    only_old, only_new = _mismatch_counts(old_table, new_table)
    return f"differs (only_old={only_old} only_new={only_new})"
