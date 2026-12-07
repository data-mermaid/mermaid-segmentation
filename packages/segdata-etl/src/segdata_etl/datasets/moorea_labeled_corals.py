"""``segdata pool ingest moorea_labeled_corals``: stage a pool part per year of the ingested Moorea prefix."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from segdata_etl.datasets import external

DATASET = "moorea_labeled_corals"


def add_arguments(parser: argparse.ArgumentParser, *, workdir: Path) -> None:
    """Add the shared external-ingest options; Moorea needs no others and no ``workdir``."""
    del workdir
    external.add_build_arguments(parser)


def run(args: argparse.Namespace, client: Any) -> int:
    """Stage a ``moorea_labeled_corals`` pool part per year and the family's label registry.

    Points take the case-merged ``source_label_name``; the licence comes from the ingest manifest.

    Returns:
        0 when every group's part is staged or reused, 1 when some group lost every image.

    Raises:
        PublishRefused: The git tree is dirty or unpushed.
    """
    return external.build_point_dataset(
        args,
        client,
        dataset=DATASET,
        annotated_ids=lambda annotations: zip(
            annotations["year"].astype(str), annotations["image_id"].astype(str), strict=True
        ),
        what="moorea images",
    )
