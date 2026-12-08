"""Thin IO nodes: reads whose targets come from an earlier node's output, so no dataset can hold them.

Each takes the ``S3ClientDataset`` client and a request built by a pure node, and returns the
facts it read. Every decision about those facts is made by a pure node.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from segdata_etl.common.copy_plan import ImageOutcome
from segdata_etl.common.ingested import IngestedDataset
from segdata_etl.datasets.external import IngestedImage, probe_one
from segdata_etl.pool.index import head_stored


def probe_ingested_images(
    client: Any, ingested: IngestedDataset, images: Sequence[IngestedImage], workers: int
) -> list[ImageOutcome]:
    """HEAD and sniff each ingested image on ``workers`` threads, in ``images`` order.

    Raises:
        SourceChanged: An image changed since the listing or while it was read.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda image: probe_one(client, ingested, image), images))


def head_image_store(
    client: Any, image_prefix: str, keys: Sequence[str]
) -> dict[str, tuple[int, str] | None]:
    """HEAD each key under ``image_prefix``: its size and CRC64NVME, or None when absent."""
    return head_stored(client, image_prefix, keys)
