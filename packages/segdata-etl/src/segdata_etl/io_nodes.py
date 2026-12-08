"""Thin IO nodes: reads whose targets come from an earlier node's output, so no dataset can hold them.

Each takes the ``S3ClientDataset`` client and a request built by a pure node, and returns the
facts it read. Every decision about those facts is made by a pure node.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from botocore.exceptions import ClientError

from segdata_etl.common.copy_plan import ImageOutcome
from segdata_etl.common.ingested import IngestedDataset
from segdata_etl.common.s3_objects import SourceChanged
from segdata_etl.datasets.external import IngestedImage, probe_one
from segdata_etl.pool.index import head_stored
from segdata_spec.s3 import is_precondition_failed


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


def _read_mask(client: Any, ingested: IngestedDataset, image: IngestedImage) -> bytes:
    """GET ``image``'s ingested mask, if it still has its listed ETag.

    Raises:
        SourceChanged: The mask's ETag differs from the listing.
    """
    key = ingested.prefix + str(image.mask_key)
    etag = ingested.objects[str(image.mask_key)].etag
    try:
        data: bytes = client.get_object(Bucket=ingested.bucket, Key=key, IfMatch=f'"{etag}"')[
            "Body"
        ].read()
    except ClientError as exc:
        if is_precondition_failed(exc):
            raise SourceChanged(
                f"s3://{ingested.bucket}/{key} changed since it was listed"
            ) from exc
        raise
    return data


def read_masks(
    client: Any, ingested: IngestedDataset, images: Sequence[IngestedImage], workers: int
) -> dict[str, bytes]:
    """Download each image's ingested mask on ``workers`` threads, keyed by image id.

    Raises:
        SourceChanged: A mask's ETag differs from the listing.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        masks = list(pool.map(lambda image: _read_mask(client, ingested, image), images))
    return {image.image_id: mask for image, mask in zip(images, masks, strict=True)}
