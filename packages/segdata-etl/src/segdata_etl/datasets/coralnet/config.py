"""Configuration constants and environment-variable resolution for the CoralNet dataset build."""

from __future__ import annotations

from coralnet_scraper.config import get_bucket, get_prefix

__all__ = [
    "DEFAULT_OUTPUT_S3_PREFIX",
    "RESIZE_THRESHOLD",
    "get_bucket",
    "get_prefix",
]

DEFAULT_OUTPUT_S3_PREFIX = "etl-outputs/coralnet"
# Longest edge in pixels; larger images are resized down to it.
RESIZE_THRESHOLD = 2048
