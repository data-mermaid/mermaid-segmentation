"""Frozen run-scoped concept channel layout from class_to_concepts.csv."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from mermaidseg.dataset_reconciliation.concept_ranks import ConceptLayout
from mermaidseg.dataset_reconciliation.concepts import (
    DEFAULT_CLASS_TO_CONCEPTS_CSV,
    apply_concept_removal,
    binary_value2id,
    encode_concept_channels_from_df,
    rank_value2id,
    read_class_to_concepts,
)

if TYPE_CHECKING:
    from mermaidseg.dataset_reconciliation.label_space import LabelSpace

# MERMAID label names are "BA::GF", but class_to_concepts.csv keys their rows by the bare BA.
TARGET_KEYED_CONCEPT_DATASETS: frozenset[str] = frozenset({"mermaid"})


def concept_label_key(dataset: str, label_name: str, target: str | None) -> str:
    """Return the ``class_to_concepts.csv`` label key of one label of ``dataset``.

    Datasets in ``TARGET_KEYED_CONCEPT_DATASETS`` key by ``target`` (the label's
    ``mermaid_benthic_attribute``), so labels sharing a benthic attribute share a row; every other
    dataset keys by ``label_name``. A target-keyed label without a target keeps its name.
    """
    if dataset.lower() in TARGET_KEYED_CONCEPT_DATASETS and target:
        return target
    return label_name


def concept_keys(dataset: str, labels: pd.DataFrame) -> pd.Series:
    """Map each ``label_id`` of ``labels`` to its concept label key (see ``concept_label_key``).

    Args:
        dataset: Dataset name.
        labels: ``labels.parquet`` rows (``label_id``, ``name``, ``mermaid_benthic_attribute``).
    """
    keys = [
        concept_label_key(dataset, name, target)
        for name, target in zip(labels["name"], labels["mermaid_benthic_attribute"], strict=True)
    ]
    return pd.Series(keys, index=labels["label_id"].to_numpy())


@dataclass(frozen=True)
class ConceptSchema:
    """Run-scoped frozen concept channel layout.

    Channel widths are derived from all CSV rows for the requested sources, independent of which
    labels appear in train vs val splits.
    """

    channel_names: tuple[str, ...]
    concept_value2id: dict[str, dict]
    num_channels: int
    row_by_key: dict[tuple[str, str], np.ndarray]

    @classmethod
    def from_csv(
        cls,
        path: str | Path = DEFAULT_CLASS_TO_CONCEPTS_CSV,
        *,
        sources: set[str],
        removed_concepts: Iterable[str] = (),
    ) -> ConceptSchema:
        """Build a schema from CSV rows whose ``source_dataset_source`` is in ``sources``.

        ``removed_concepts`` (channel names, ``training.concept_removal``) are left out: a removed
        taxonomic value becomes ``not_given`` at its rank, a removed binary concept loses its column.
        Exactly those channels must disappear; anything else is an error.
        """
        df = read_class_to_concepts(path)
        sources_lower = {s.lower() for s in sources}
        df_run = df[df["source_dataset_source"].isin(sources_lower)].reset_index(drop=True)
        removed_concepts = list(dict.fromkeys(removed_concepts))
        if removed_concepts:
            _, full_channels, _ = encode_concept_channels_from_df(df_run)
            not_channels = sorted(set(removed_concepts) - set(full_channels))
            if not_channels:
                raise ValueError(
                    f"removed concepts that are not channels of this run: {not_channels}"
                )
            df_run = apply_concept_removal(df_run, removed_concepts)

        encoded_df, channel_names, concept_value2id = encode_concept_channels_from_df(df_run)

        if removed_concepts:
            expected = [c for c in full_channels if c not in set(removed_concepts)]
            if list(channel_names) != expected:
                raise RuntimeError(
                    "concept removal changed more than the removed channels: "
                    f"{sorted(set(expected) ^ set(channel_names))}"
                )

        ConceptLayout.from_channel_names(channel_names)

        row_by_key: dict[tuple[str, str], np.ndarray] = {}
        for _, row in encoded_df.iterrows():
            key = (
                str(row["source_dataset_source"]).lower(),
                str(row["source_label_class_name"]).lower(),
            )
            row_by_key[key] = row[list(channel_names)].to_numpy(dtype=np.float32)

        return cls(
            channel_names=tuple(channel_names),
            concept_value2id=concept_value2id,
            num_channels=len(channel_names),
            row_by_key=row_by_key,
        )

    @classmethod
    def from_label_space(cls, space: LabelSpace) -> ConceptSchema:
        """Build the schema of a label space's ``concepts`` table.

        The channels, their order and ``concept_value2id`` are those :meth:`from_csv` gives for
        the inputs the label space was resolved from. ``row_by_key`` is empty: the per-label
        rows come from :meth:`LabelSpace.lookups`.
        """
        names = [str(name) for name in space.concepts["name"]]
        layout = ConceptLayout.from_channel_names(names)
        concept_value2id: dict[str, dict] = {
            rank.rank: rank_value2id(rank.values) for rank in layout.ranks
        }
        for name in layout.binary_names:
            concept_value2id[name] = binary_value2id()
        return cls(
            channel_names=tuple(names),
            concept_value2id=concept_value2id,
            num_channels=len(names),
            row_by_key={},
        )

    def row_for(self, source: str, label_name: str) -> np.ndarray:
        """Return the length-``C`` concept vector for ``(source, label_name)``."""
        key = (source.lower(), label_name.lower())
        return self.row_by_key.get(key, np.zeros(self.num_channels, dtype=np.float32))

    @property
    def layout(self) -> ConceptLayout:
        """Rank slices and binary tail of the channels."""
        return ConceptLayout.from_channel_names(self.channel_names)

    def channel_id2name(self) -> dict[int, str]:
        """Map 1-indexed channel id to channel name (e.g. ``kingdom__animalia``)."""
        return {i + 1: name for i, name in enumerate(self.channel_names)}
