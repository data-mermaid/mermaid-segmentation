"""Thin IO nodes: reads whose targets come from an earlier node's output, so no dataset can hold them.

Each takes the ``S3ClientDataset`` client and a request built by a pure node, and returns the
facts it read. Every decision about those facts is made by a pure node.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError

from segdata_etl.catalog_datasets import PoolFamilyState
from segdata_etl.common.copy_plan import ImageOutcome
from segdata_etl.common.ingested import IngestedDataset
from segdata_etl.common.labels import load_taxonomy
from segdata_etl.common.s3_objects import SourceChanged
from segdata_etl.datasets import mermaid
from segdata_etl.datasets.external import IngestedImage, probe_one
from segdata_etl.pool.index import head_stored
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import Publishable
from segdata_spec.read import Taxonomy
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


def probe_mermaid_images(
    client: Any,
    regions: Mapping[str, tuple[Any, Any]],
    pool_rows: Mapping[str, dict[str, Any]],
    workers: int,
) -> list[ImageOutcome]:
    """Probe each MERMAID source image on ``workers`` threads, in image id order.

    Raises:
        SourceChanged: A source image was replaced between its HEAD and its read.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(
            pool.map(
                lambda image_id: mermaid.probe_image(
                    client, image_id, regions[image_id], pool_rows
                ),
                sorted(regions),
            )
        )


@dataclass(frozen=True)
class RegistryTaxonomy:
    """The taxonomy the newest registry pins, or None when there is no registry or no pin.

    A Kedro dataset refuses to hold None, so the absent taxonomy travels in this wrapper.
    """

    taxonomy: Taxonomy | None


def registry_taxonomy(
    checked_repo: Publishable, client: Any, pool_state: PoolFamilyState, cache_dir: str
) -> RegistryTaxonomy:
    """Read the taxonomy the family's newest registry pins, synced into ``cache_dir``.

    ``checked_repo`` is only a dependency: the pool is read after the repo and taxonomy checks.

    Raises:
        PublishRefused: The registry's pinned taxonomy is not published.
    """
    registry = pool_state.snapshot.registry
    if registry is None or registry[0].taxonomy is None:
        return RegistryTaxonomy(None)
    return RegistryTaxonomy(
        load_taxonomy(client, DATASET_BUCKET, registry[0].taxonomy, cache_dir=Path(cache_dir))
    )
