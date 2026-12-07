"""``segdata pool ingest catlin_seaview``: stage a pool part per region of the ingested Catlin Seaview prefix."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from segdata_etl.datasets import external

DATASET = "catlin_seaview"


def add_arguments(parser: argparse.ArgumentParser, *, workdir: Path) -> None:
    """Add the shared external-ingest options; Catlin needs no others and no ``workdir``."""
    del workdir
    external.add_build_arguments(parser)


def run(args: argparse.Namespace, client: Any) -> int:
    """Stage a ``catlin_seaview`` pool part per region and the family's label registry.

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
            annotations["region"], annotations["image_id"], strict=True
        ),
        what="catlin images",
    )
