"""``segdata build catlin_seaview``: its images sit at ``images/<region>/<image_id>.<ext>``."""

from __future__ import annotations

import argparse
from typing import Any

from segdata_etl.datasets import external

DATASET = "catlin_seaview"
CITATION = (
    "Seaview Survey Photo-quadrat and Image Classification Dataset (Gonzalez-Rivero et al., 2019)"
)
LICENSE = "CC BY-NC-SA 4.0"


def add_build_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared external-build options; Catlin needs no others."""
    external.add_build_arguments(parser)


def build(args: argparse.Namespace, client: Any) -> int:
    """Stage a ``catlin_seaview`` version, one group per region.

    Returns:
        0 once the version is staged.
    """
    return external.build_point_dataset(
        args,
        client,
        dataset=DATASET,
        citation=CITATION,
        source_license=LICENSE,
        annotated_ids=lambda annotations: zip(
            annotations["region"], annotations["image_id"], strict=True
        ),
        what="catlin images",
    )
