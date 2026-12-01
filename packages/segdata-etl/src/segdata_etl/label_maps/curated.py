"""Load a dataset's curated label map from the packaged CSV."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.csv as pacsv

CURATED_SCHEMA = pa.schema(
    [
        ("label_id", pa.int32()),
        ("name", pa.string()),
        ("mermaid_benthic_attribute", pa.string()),
    ]
)

CuratedKey = Literal["label_id", "name"]

_REPO_DIR = "packages/segdata-etl/src/segdata_etl/label_maps/curated"


@dataclass(frozen=True)
class CuratedSource:
    """Provenance of a curated map: repo-relative CSV path and sha256 of the CSV bytes."""

    path: str
    sha256: str


def _directory(root: Path | None) -> Path | Traversable:
    return root if root is not None else resources.files(__package__) / "curated"


def _row_key(dataset: str, row: Mapping[str, Any], key: CuratedKey) -> str:
    """Return the row's ``key`` value as a label; a name key must be stripped lowercase.

    A label_id-keyed row also carries its source ``name``; a name-keyed row has no ``label_id``.

    Raises:
        ValueError: The row lacks the expected key, a name-keyed row has a ``label_id``, or a name
            is not stripped lowercase.
    """
    if key == "name" and row["label_id"] is not None:
        raise ValueError(f"curated map {dataset}: a row has label_id but the map is keyed by name")
    value = row[key]
    if value is None:
        raise ValueError(f"curated map {dataset}: a row has no {key}")
    if key == "name" and value != value.strip().lower():
        raise ValueError(f"curated map {dataset}: name {value!r} is not normalized")
    return f"{key} {value!r}" if key == "name" else f"{key} {value}"


def _validate(dataset: str, rows: Iterable[Mapping[str, Any]], key: CuratedKey) -> None:
    """Refuse a row without a valid key, or a key that repeats; a null target is unmapped."""
    seen: set[str] = set()
    for row in rows:
        label = _row_key(dataset, row, key)
        if label in seen:
            raise ValueError(f"curated map {dataset}: duplicate {label}")
        seen.add(label)


def load_curated(dataset: str, *, key: CuratedKey, root: Path | None = None) -> pa.Table:
    """Read ``<dataset>.csv`` from the packaged ``curated`` directory, or from ``root`` when given.

    An empty cell is null; a null ``mermaid_benthic_attribute`` leaves the label unmapped. Every
    row is keyed by ``key``; a name-keyed row has an empty ``label_id``.

    Raises:
        ValueError: A key repeats, a name key is not stripped lowercase, or a row has no ``key``
            or a name-keyed row has a ``label_id``.
    """
    with resources.as_file(_directory(root) / f"{dataset}.csv") as path:
        table = pacsv.read_csv(
            path,
            convert_options=pacsv.ConvertOptions(
                column_types=CURATED_SCHEMA, strings_can_be_null=True
            ),
        )
    _validate(dataset, table.to_pylist(), key)
    return table


def curated_source(dataset: str, *, root: Path | None = None) -> CuratedSource:
    """Return the CSV path of ``dataset``'s curated map and the sha256 of its raw bytes.

    The path is repo-relative for the packaged map, and under ``root`` when ``root`` is given.
    """
    raw = (_directory(root) / f"{dataset}.csv").read_bytes()
    path = f"{_REPO_DIR}/{dataset}.csv" if root is None else str(root / f"{dataset}.csv")
    return CuratedSource(path=path, sha256=hashlib.sha256(raw).hexdigest())
