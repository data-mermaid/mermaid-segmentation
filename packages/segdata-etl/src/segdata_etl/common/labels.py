"""Label helpers shared by the dataset builds.

Class-id and palette construction, benthic-attribute name lookup in a taxonomy, reading the
``--taxonomy-*`` pin flags, loading the pinned taxonomy, and the manifest record of a curated
label mapping.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from segdata_etl.common.cli_flags import pin_values
from segdata_spec.manifest import LabelMapping, Pin
from segdata_spec.read import Taxonomy, open_taxonomy
from segdata_spec.sync import require_published_taxonomy, sync
from segdata_spec.taxonomy import TAXONOMY_NAME

TaxonomyNameIndex = Mapping[str, list[tuple[str, str]]]


class AmbiguousTaxonomyName(ValueError):
    """A name matches more than one taxonomy benthic attribute, ignoring case."""

    def __init__(self, name: str, matches: list[str]) -> None:
        """Record ``name`` and name every attribute spelling it matches."""
        super().__init__(
            f"{name!r} matches several taxonomy benthic attributes (ignoring case): {matches}"
        )


def build_classes_and_colors(
    names: Iterable[str], seed: int = 1337
) -> tuple[dict[str, int], dict[str, list[int]]]:
    """Return ``classes.json`` and ``colors.json`` content.

    Names are deduplicated and numbered alphabetically from 1; ``unlabeled`` is 0 and black.
    Colors are drawn in alphabetical order from a seeded generator, so they are reproducible.
    """
    ordered = sorted(set(names))
    classes = {"unlabeled": 0}
    classes.update({name: i for i, name in enumerate(ordered, start=1)})
    rng = np.random.default_rng(seed)
    colors: dict[str, list[int]] = {"unlabeled": [0, 0, 0]}
    for name in ordered:
        colors[name] = [int(x) for x in rng.integers(0, 256, size=3)]
    return classes, colors


def canonicalize(labels: Iterable[str]) -> dict[str, str]:
    """Case-merge label spellings; prefer mixed case over all-caps, then lexicographic order."""
    groups: dict[str, list[str]] = defaultdict(list)
    for label in labels:
        groups[label.lower()].append(label)
    out: dict[str, str] = {}
    for variants in groups.values():
        mixed = [v for v in variants if v != v.upper()]
        canonical = sorted(mixed)[0] if mixed else sorted(variants)[0]
        for v in variants:
            out[v] = canonical
    return out


def taxonomy_name_index(attributes: pa.Table) -> dict[str, list[tuple[str, str]]]:
    """Index a ``benthic_attributes`` table's ``(id, name)`` rows by lowercased name."""
    index: dict[str, list[tuple[str, str]]] = {}
    for attr_id, name in zip(
        attributes.column("id").to_pylist(), attributes.column("name").to_pylist(), strict=True
    ):
        index.setdefault(name.lower(), []).append((attr_id, name))
    return index


def resolve_taxonomy_name(name: str, index: TaxonomyNameIndex) -> tuple[str, str] | None:
    """Return the taxonomy ``(id, canonical name)`` of ``name`` ignoring case, or None if absent.

    Raises:
        AmbiguousTaxonomyName: ``name`` matches more than one taxonomy row.
    """
    matches = index.get(name.lower(), [])
    if len(matches) > 1:
        raise AmbiguousTaxonomyName(name, [match_name for _, match_name in matches])
    return matches[0] if matches else None


def taxonomy_pin_from_args(args: argparse.Namespace) -> Pin:
    """Return the ``mermaid-benthic`` pin given by the ``--taxonomy-*`` flags."""
    version, sha = pin_values(args, "taxonomy-")
    return Pin.model_validate({"name": TAXONOMY_NAME, "version": version, "manifest_sha256": sha})


def load_taxonomy(client: Any, bucket: str, pin: Pin, *, cache_dir: Path) -> Taxonomy:
    """Check the pinned taxonomy is published in ``bucket``, sync it and open it.

    Raises:
        PublishRefused: The pinned taxonomy manifest is not published in ``bucket``.
    """
    require_published_taxonomy(client, bucket, pin)
    sync(client, {}, cache_dir, bucket=bucket, taxonomy=pin)
    return open_taxonomy(cache_dir, bucket, pin)


def label_mapping_record(
    labels: pa.Table, *, sha256: str, path: str, git_sha: str | None
) -> LabelMapping:
    """Describe the curated mapping of ``labels`` for the manifest."""
    targets = labels.column("mermaid_benthic_attribute").to_pylist()
    ids = labels.column("mermaid_benthic_attribute_id").to_pylist()
    return LabelMapping(
        source="curated",
        sha256=sha256,
        path=path,
        git_ref=git_sha,
        n_labels=labels.num_rows,
        n_mapped=sum(target is not None for target in targets),
        n_unresolved=sum(t is not None and i is None for t, i in zip(targets, ids, strict=True)),
    )
