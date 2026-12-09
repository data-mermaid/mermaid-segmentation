"""``segdata build moorea_labeled_corals``: its images sit at ``images/<year>/<image_id>.<ext>``."""

from __future__ import annotations

import argparse
from typing import Any

from segdata_etl.datasets import external

DATASET = "moorea_labeled_corals"
CITATION = "Beijbom et al., 'Automated Annotation of Coral Reef Survey Images', IEEE CVPR, 2012."
LICENSE = "CC BY 4.0"


def add_build_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared external-build options; Moorea needs no others."""
    external.add_build_arguments(parser)


def build(args: argparse.Namespace, client: Any) -> int:
    """Stage a ``moorea_labeled_corals`` version, one group per year.

    Points take the case-merged ``source_label_name``.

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
            annotations["year"].astype(str), annotations["image_id"].astype(str), strict=True
        ),
        what="moorea images",
    )
