"""Pure keying of an ingest's images and masks through their groups' pool indexes.

Every pool ingest pipeline keys its rows the same way; only the family's suffixed key formats
differ, so each caller passes its own.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from segdata_etl.catalog_datasets import PoolFamilyState
from segdata_etl.pool.index import (
    IMAGE_COLUMNS,
    MASK_COLUMNS,
    PoolIndex,
    assign_pool_keys,
    match_candidates,
    matched_ids,
    pool_index,
    pooled_keys,
    stored_row_ids,
)
from segdata_spec.schema import IMAGES_SCHEMA

# Builds the key of changed bytes of a pooled object from its row and CRC suffix.
SuffixedKey = Callable[[Mapping[str, Any], str], str]

_EMPTY_INDEX = pool_index(IMAGES_SCHEMA.empty_table(), frozenset())


def _rows_by_group(rows: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_group.setdefault(row["group"], []).append(row)
    return dict(sorted(by_group.items()))


def _index(state: PoolFamilyState, group: str) -> PoolIndex:
    """A group with no staged or published part indexes no image."""
    return state.indexes.get(group, _EMPTY_INDEX)


def _masked(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row["mask_key"] is not None]


def _candidate_keys(
    rows: Sequence[Mapping[str, Any]],
    held: Mapping[str, tuple[str, int, str | None]],
    stems: frozenset[str],
    columns: tuple[str, str, str],
) -> list[str]:
    stored = stored_row_ids(rows, stems, columns=columns)
    return [row[columns[0]] for row in match_candidates(rows, held, stored)]


def stored_keys_to_check(rows: Sequence[dict[str, Any]], state: PoolFamilyState) -> list[str]:
    """Return the keys the image store holds for images or masks the pool index lacks.

    ``rows`` are ``images.parquet`` rows with their unpooled keys. A HEAD settles each key.
    """
    keys = []
    for group, group_rows in _rows_by_group(rows).items():
        index = _index(state, group)
        keys += _candidate_keys(group_rows, index.objects, state.stems, IMAGE_COLUMNS)
        keys += _candidate_keys(_masked(group_rows), index.masks, state.stems, MASK_COLUMNS)
    return keys


def _pool_keys(
    rows: Sequence[Mapping[str, Any]],
    held: Mapping[str, tuple[str, int, str | None]],
    published: frozenset[str],
    stems: frozenset[str],
    heads: Mapping[str, tuple[int, str] | None],
    make_key: SuffixedKey,
    columns: tuple[str, str, str],
) -> tuple[list[str], set[str]]:
    """Key the object ``columns`` name of each row through the pool; return the keys and the pooled."""
    stored = stored_row_ids(rows, stems, columns=columns)
    matches = matched_ids(match_candidates(rows, held, stored), heads, columns=columns)
    keys = assign_pool_keys(rows, held, stored, matches, make_key, columns=columns)
    return keys, pooled_keys(rows, keys, published, matches)


def _key_group(
    rows: Sequence[dict[str, Any]],
    index: PoolIndex,
    stems: frozenset[str],
    heads: Mapping[str, tuple[int, str] | None],
    image_key: SuffixedKey,
    mask_key: SuffixedKey,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Key one group's images, then the masks of its masked rows; return the rows and the pooled."""
    keys, pooled = _pool_keys(
        rows, index.objects, index.published_keys, stems, heads, image_key, IMAGE_COLUMNS
    )
    keyed = [{**row, "key": key} for row, key in zip(rows, keys, strict=True)]
    masked = _masked(keyed)
    mask_keys, mask_pooled = _pool_keys(
        masked, index.masks, index.published_keys, stems, heads, mask_key, MASK_COLUMNS
    )
    for row, key in zip(masked, mask_keys, strict=True):
        row["mask_key"] = key
    return keyed, pooled | mask_pooled


def assign_keys(
    rows: Sequence[dict[str, Any]],
    state: PoolFamilyState,
    heads: Mapping[str, tuple[int, str] | None],
    image_key: SuffixedKey,
    mask_key: SuffixedKey,
) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """Key each row's image, and its mask, through its group's pool index; return rows and pooled keys.

    Equal bytes keep the pooled key; other bytes of a pooled or stored object get the key
    ``image_key`` or ``mask_key`` builds with a ``~<crc8>`` suffix. A key is pooled when a
    published part names it or the store holds equal bytes there. Rows keep their order.
    """
    keyed: dict[str, dict[str, Any]] = {}
    pooled: set[str] = set()
    for group, group_rows in _rows_by_group(rows).items():
        new_rows, group_pooled = _key_group(
            group_rows, _index(state, group), state.stems, heads, image_key, mask_key
        )
        pooled |= group_pooled
        keyed.update((row["image_id"], row) for row in new_rows)
    return [keyed[row["image_id"]] for row in rows], frozenset(pooled)
