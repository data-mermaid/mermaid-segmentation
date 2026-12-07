"""``segdata pool ingest ucsd_mosaics``: stage the UCSD mosaics mirror as pool parts.

The ingest reads image and label from the pinned Hugging Face revision, never writes to S3, and
leaves a dense part per site under ``--stage-dir``, each with its ``uploads.jsonl``, and the label
registry.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from segdata_etl.datasets import hf_dense
from segdata_etl.datasets.hf_dense import DenseSource, RowInfo

logger = logging.getLogger(__name__)

DATASET = "ucsd_mosaics"
REVISION = "6a6483841f8ee20bd7d8ee2aa760f10d1e9db704"


def _vocab(raw: bytes) -> dict[int, str]:
    return {int(c["id"]): c["name"] for c in json.loads(raw)}


def _describe(row: Mapping[str, Any], split: str) -> RowInfo:
    del split  # the site column names the group
    return RowInfo(
        group=row["site"].lower(),
        stem=hf_dense.stem_of(row["filename"]),
        source_name=row["filename"],
        attrs={"site": row["site"], "original_split": row["original_split"]},
    )


def _assign_ids(infos: Sequence[RowInfo]) -> dict[tuple[str, str], str]:
    """Use the bare stem as the id when stems are unique across sites, else ``<group>/<stem>``.

    Raises:
        ValueError: Two sites differ only by case, so their lowercased groups would merge; or a
            ``(group, stem)`` pair repeats, so two rows would share an id.
    """
    sites_by_group: dict[str, set[str]] = {}
    for info in infos:
        sites_by_group.setdefault(info.group, set()).add(info.attrs["site"])
    merged = sorted(s for sites in sites_by_group.values() if len(sites) > 1 for s in sites)
    if merged:
        raise ValueError(f"ucsd_mosaics sites {merged} differ only by case")
    pairs = Counter((i.group, i.stem) for i in infos)
    repeated = sorted(p for p, n in pairs.items() if n > 1)
    if repeated:
        raise ValueError(f"ucsd_mosaics (site, stem) pairs are not unique: {repeated[:5]}")
    shared = any(n > 1 for n in Counter(i.stem for i in infos).values())
    logger.info("image ids are %s", "group-qualified" if shared else "bare stems")
    return {(i.group, i.stem): f"{i.group}/{i.stem}" if shared else i.stem for i in infos}


SOURCE = DenseSource(
    dataset=DATASET,
    repo="josauder/UCSD-mosaics-mirror",
    revision=REVISION,
    license="Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)",
    citation=(
        "Edwards et al. 2017, Coral Reefs 36; Alonso et al. 2019, J. Field Robotics 36; "
        "Raine et al. 2024, CVPR"
    ),
    vocab_file="classes.json",
    shard_dir="data/",
    shard_pattern=re.compile(r"data/([^/]+)-\d+-of-\d+\.parquet"),
    meta_columns=("filename", "site", "original_split"),
    parse_vocab=_vocab,
    describe=_describe,
    assign_ids=_assign_ids,
)


def add_arguments(parser: argparse.ArgumentParser, *, workdir: Path) -> None:
    """Add ``--revision``, the taxonomy pin and ``--cache-dir``; ``workdir`` is unused because the ingest stages under ``--stage-dir``."""
    del workdir
    hf_dense.add_build_arguments(parser, SOURCE)


def run(args: argparse.Namespace, client: Any) -> int:
    """Stage a UCSD mosaics pool part per site and the label registry; ``client`` is only read."""
    return hf_dense.run_ingest(SOURCE, args, client)
