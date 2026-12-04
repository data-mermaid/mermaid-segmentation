"""What CoralNet ``_complete.json`` markers record beyond completion: parent pins and skipped images.

A pinned source is complete given a published ``coralnet-raw`` version: some of its images live
only in that version, not in the scrape bucket. The marker's ``parent`` entry names that version
and carries string ``dataset``, ``version`` and ``manifest_sha256`` fields; any other ``parent``
value, ``null`` included, is a malformed marker.

A source with skipped images is complete without them: CoralNet could not serve them, and the
marker's ``skipped_image_ids`` lists their ids as non-negative integers; any other value is a
malformed marker.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import pandas as pd
from botocore.exceptions import ClientError

from coralnet_scraper.s3_io import (
    MARKER_PARENT_FIELDS,
    MARKER_PARENT_KEY,
    MARKER_SKIPPED_IDS_KEY,
    MarkerParent,
    object_key_complete_marker,
    read_json_s3,
)


@dataclass(frozen=True)
class MarkerInfo:
    """What one source's marker records.

    Attributes:
        parent: The ``parent`` pin, or ``None`` when the marker has no ``parent`` key.
        skipped_image_ids: The image ids (as strings, like the build's ``image_id``) the
            scraper skipped as unfetchable; empty when the marker lists none.
    """

    parent: MarkerParent | None
    skipped_image_ids: frozenset[str]


def _is_valid_parent(value: object) -> bool:
    return isinstance(value, dict) and all(
        isinstance(value.get(f), str) for f in MARKER_PARENT_FIELDS
    )


def _is_valid_skip_list(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in value
    )


def _marker_of(client: Any, bucket: str, prefix: str, source_id: int) -> MarkerInfo | None:
    """The source marker's parent pin and skipped images; ``None`` when there is no marker.

    Raises:
        RuntimeError: The marker is unreadable (an S3 error other than not-found, malformed
            JSON, or a JSON document that is not an object), its ``parent`` is not an object
            with string ``dataset``, ``version`` and ``manifest_sha256``, or its
            ``skipped_image_ids`` is not a list of non-negative integers.
    """
    key = object_key_complete_marker(prefix, source_id)
    try:
        document = read_json_s3(client, bucket, key)
    except (ClientError, ValueError) as e:
        raise RuntimeError(f"source {source_id}: cannot read s3://{bucket}/{key}: {e}") from e
    if document is None:
        return None
    if not isinstance(document, dict):
        raise RuntimeError(f"source {source_id}: s3://{bucket}/{key} is not a JSON object")
    parent = None
    if MARKER_PARENT_KEY in document:
        value = document[MARKER_PARENT_KEY]
        if not _is_valid_parent(value):
            raise RuntimeError(
                f"source {source_id}: s3://{bucket}/{key} has a malformed parent: {value!r}"
            )
        parent = MarkerParent(**{f: value[f] for f in MARKER_PARENT_FIELDS})
    skipped = document.get(MARKER_SKIPPED_IDS_KEY, [])
    if not _is_valid_skip_list(skipped):
        raise RuntimeError(
            f"source {source_id}: s3://{bucket}/{key} has malformed skipped_image_ids: {skipped!r}"
        )
    return MarkerInfo(parent=parent, skipped_image_ids=frozenset(str(i) for i in skipped))


def read_markers(
    client: Any, bucket: str, prefix: str, source_ids: Iterable[int], *, workers: int
) -> dict[int, MarkerInfo]:
    """Map each id among ``source_ids`` that has a marker to what the marker records.

    Markers are read on ``workers`` threads.

    Raises:
        RuntimeError: A marker is unreadable or malformed; the message names the source id.
    """
    ids = list(source_ids)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        infos = list(pool.map(lambda sid: _marker_of(client, bucket, prefix, sid), ids))
    return {sid: info for sid, info in zip(ids, infos, strict=True) if info is not None}


def pinned_of(markers: dict[int, MarkerInfo]) -> dict[int, MarkerParent]:
    """The ``parent`` pin of each source whose marker has one."""
    return {sid: m.parent for sid, m in markers.items() if m.parent is not None}


def skipped_of(markers: dict[int, MarkerInfo]) -> dict[int, frozenset[str]]:
    """The skipped image ids of each source whose marker lists any."""
    return {sid: m.skipped_image_ids for sid, m in markers.items() if m.skipped_image_ids}


def skipped_mask(images: pd.DataFrame, skipped: Mapping[int, frozenset[str]]) -> pd.Series:
    """Whether each row's ``image_id`` is among the skipped ids its ``source_id``'s marker lists."""
    return pd.Series(
        [
            str(iid) in skipped.get(int(sid), frozenset())
            for sid, iid in zip(images["source_id"], images["image_id"], strict=True)
        ],
        index=images.index,
        dtype=bool,
    )
