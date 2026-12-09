"""Helpers shared by the versioned-dataset builders that make no S3 calls."""

from __future__ import annotations

from segdata_spec.layout import image_prefix
from segdata_spec.manifest import ImageStore


def image_store(bucket: str, dataset: str) -> ImageStore:
    """Return the segdata-owned image store of ``dataset`` in ``bucket``."""
    return ImageStore(bucket=bucket, prefix=image_prefix(dataset), owner="segdata")
