"""The Coralscapes V2 ``instances`` config as a dense Hugging Face source.

Image and label are read from the pinned revision; the ``instance_ids`` column is not read.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from segdata_etl.datasets import external
from segdata_etl.datasets.hf_dense import DenseSource, RowInfo, build_dense

DATASET = "coralscapes_v2"


def _vocab(raw: bytes) -> dict[int, str]:
    return {int(k): v for k, v in json.loads(raw).items()}


def _describe(row: Mapping[str, Any], split: str) -> RowInfo:
    return RowInfo(
        group=split,
        stem=row["stem"],
        source_name=row["stem"],
        attrs={"site": row["site"], "hf_split": split},
    )


def _assign_ids(infos: Sequence[RowInfo]) -> dict[tuple[str, str], str]:
    repeated = sorted(s for s, n in Counter(i.stem for i in infos).items() if n > 1)
    if repeated:
        raise ValueError(f"coralscapes stems are not unique: {repeated[:5]}")
    return {(i.group, i.stem): i.stem for i in infos}


SOURCE = DenseSource(
    dataset=DATASET,
    repo="josauder/coralscapesV2",
    revision="8a4567b2fbec14882e09aebff63a7a1ca5e24dca",
    license="apache-2.0",
    citation=(
        "Sauder et al., CoralscapesV2: Panoptic and Fine-Grained Visual Scene Understanding "
        "in Coral Reefs, ECCV Workshop on Marine Vision, 2026"
    ),
    vocab_file="id2label.json",
    shard_dir="instances/",
    shard_pattern=re.compile(r"instances/(train|validation|test)-.*\.parquet"),
    meta_columns=("stem", "site"),
    parse_vocab=_vocab,
    describe=_describe,
    assign_ids=_assign_ids,
)


def add_build_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared external-build options; the revision is pinned in ``SOURCE``."""
    external.add_build_arguments(parser)


def build(args: argparse.Namespace, client: Any) -> int:
    """Stage a ``coralscapes_v2`` version of the pinned revision.

    Returns:
        0 once the version is staged.
    """
    return build_dense(SOURCE, args, client)
