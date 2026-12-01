"""Benthic-attribute concept hierarchy and source-label-to-concept mapping.

Exposes the helpers that build a label/concept matrix from a list of label names, and a
GPU-friendly ``source_labels_to_concepts`` lookup driven by a precomputed
``(N+1, C)`` float tensor (with row 0 as the all-zeros background row).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from mermaidseg.dataset_reconciliation.concept_ranks import (
    NONE_TAXON,
    TAXONOMIC_CONCEPTS,
    ConceptCode,
    split_channel,
)

DEFAULT_CLASS_TO_CONCEPTS_CSV = (
    Path(__file__).resolve().parents[2] / "configs" / "class_to_concepts.csv"
)


MORPHOLOGIC_CONCEPTS = [
    "oval",
    "arborescent",
    "encrusting",
    "digitate",
    "meandroid",
    "columnar",
    "free_living",
    "plating",
    "fleshy",
    "submassive",
    "round",
    "massive",
    "tubular",
    "bushy",
    "external_polyps",
    "foliose",
    "solitary",
    "brain",
    "phaceloid",
    "branching",
    "tabular",
    "corymbose",
    "lobed_brain",
    "cup_coral",
]

HEALTH_CONCEPTS = ["live", "bleached"]

NONCORAL_CONCEPTS = [
    "algae",
    "background",
    "anthropogenic",
    "trash",
    "transect",
    "transect_line",
    "macroalgae",
    "dark",
    "human",
    "sand",
    "hard_substrate",
    "rubble",
    "calcifying",
    "fish",
    "water surface",
    "water column",
]


BINARY_CELLS = frozenset({"true", "false", "not_given"})
_RANK_PLACEHOLDERS = frozenset({"", "nan", "not given"})
_BINARY_CODES = {
    "not_given": ConceptCode.NOT_GIVEN,
    "false": ConceptCode.FALSE,
    "true": ConceptCode.TRUE,
}


def read_class_to_concepts(path: str | Path = DEFAULT_CLASS_TO_CONCEPTS_CSV) -> pd.DataFrame:
    """Read ``class_to_concepts.csv`` with every cell a string and the label keys lower-cased.

    ``dtype=str, keep_default_na=False`` keeps pandas from turning a column into bools or NaN.
    Each taxonomic rank cell is normalised once here by ``parse_concept_cell(rank=True)``
    (stripped, lower-cased), so later comparisons need no further normalisation. An invalid rank
    cell (``""``, ``"nan"``, ``"not given"``) raises ``ValueError``.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for rank in TAXONOMIC_CONCEPTS:
        if rank in df.columns:
            df[rank] = df[rank].map(lambda v: parse_concept_cell(v, rank=True))
    for key in ("source_dataset_source", "source_label_class_name"):
        df[key] = df[key].str.lower()
    return df


def parse_concept_cell(value: object, *, rank: bool) -> str:
    """Return one concept cell as its lower-cased value.

    A binary cell is ``"true"``, ``"false"`` or ``"not_given"``. A rank cell is ``"not_given"`` or
    a taxon, which may be ``"none"``. Case and surrounding whitespace are ignored. Any other cell,
    including ``""``, ``"nan"`` and ``"not given"``, raises ``ValueError``.
    """
    cell = value.strip().lower() if isinstance(value, str) else None
    if cell is None or (cell in _RANK_PLACEHOLDERS if rank else cell not in BINARY_CELLS):
        kind = "taxonomic" if rank else "binary"
        raise ValueError(f"invalid {kind} concept cell {value!r}")
    return cell


def _parse_channel_cell(value: object, column: str, *, rank: bool) -> str:
    """Parse one cell, prefixing a ``ValueError`` with the ``column`` it came from."""
    try:
        return parse_concept_cell(value, rank=rank)
    except ValueError as error:
        raise ValueError(f"{column}: {error}") from error


def encode_concept_row(row: Mapping[str, object], channel_names: Sequence[str]) -> NDArray[np.int8]:
    """Encode one concept-table row into ``channel_names`` order (0 not_given, 1 False, 2 True).

    A channel ``rank__value`` is 2 when the row has ``value`` at ``rank`` and 1 when it has another
    value that has a channel. ``not_given``, a value without a channel and a missing column give 0
    at every channel of the rank. A binary channel reads the column of the same name; a missing
    column gives 0.

    Raises:
        ValueError: A cell does not parse. The message names the column.
    """
    channels = set(channel_names)
    out = np.zeros(len(channel_names), dtype=np.int8)
    for i, channel in enumerate(channel_names):
        rank, value = split_channel(channel)
        if rank is not None:
            if rank not in row:
                continue
            cell = _parse_channel_cell(row[rank], rank, rank=True)
            if cell == value:
                out[i] = ConceptCode.TRUE
            elif cell != "not_given" and f"{rank}__{cell}" in channels:
                out[i] = ConceptCode.FALSE
        elif channel in row:
            out[i] = _BINARY_CODES[_parse_channel_cell(row[channel], channel, rank=False)]
    return out


def generate_taxonomic_binary_id_mapping(
    df: pd.DataFrame, taxonomic_col: str
) -> dict[str, list[int]] | None:
    """Generate binary-style encodings for a taxonomic rank.

    Every value for a rank except ``not_given`` becomes one column; ``none`` is a value like any
    other. ``not_given`` maps to all zeros, and each value maps to 2 in its own column and 1 in the
    others.
    """
    concrete_values = sorted(
        {parse_concept_cell(value, rank=True) for value in df[taxonomic_col].dropna().unique()}
        - {"not_given"}
    )
    if not concrete_values:
        return None
    return rank_value2id(concrete_values)


def rank_value2id(values: Sequence[str]) -> dict[str, list[int]]:
    """``concept_value2id`` entry of a rank whose channels hold ``values``, in channel order.

    ``not_given`` is all ``NOT_GIVEN``; each value is ``TRUE`` in its own channel and ``FALSE`` in
    the others.
    """
    width = len(values)
    mapping: dict[str, list[int]] = {"not_given": [int(ConceptCode.NOT_GIVEN)] * width}
    for index, value in enumerate(values):
        mapping[value] = [
            int(ConceptCode.TRUE if i == index else ConceptCode.FALSE) for i in range(width)
        ]
    return mapping


def generate_binary_concept_id_mapping(
    df: pd.DataFrame, taxonomic_col: str
) -> dict[str, int] | None:
    """Generate the ``not_given`` / ``FALSE`` / ``TRUE`` codes of a binary concept column.

    A column holding both true and false values maps ``not_given`` to 0, false to 1 and true to 2.
    Any other column is not a meaningful concept and has no mapping.
    """
    cells = {parse_concept_cell(value, rank=False) for value in df[taxonomic_col].dropna().unique()}
    if {"true", "false"} <= cells:
        return binary_value2id()
    return None


def binary_value2id() -> dict[str, int]:
    """``concept_value2id`` entry of a binary concept: its ``not_given``/``FALSE``/``TRUE`` codes."""
    return {
        "not_given": int(ConceptCode.NOT_GIVEN),
        "FALSE": int(ConceptCode.FALSE),
        "TRUE": int(ConceptCode.TRUE),
    }


def encode_concept_channels_from_df(
    df_mapping: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], dict[str, dict]]:
    """Encode concept channels from a mapping DataFrame.

    Channel widths are derived from ``df_mapping`` alone (not from a registry
    subset), so the same DataFrame always yields the same layout.

    Returns:
        encoded_df: meta columns plus one column per concept channel.
        channel_names: ordered channel column names.
        concept_value2id: structure expected by loss/model slicing.
    """
    meta = df_mapping[["source_dataset_source", "source_label_class_name"]].copy()
    channel_names: list[str] = []
    concept_value2id: dict[str, dict] = {}

    for col in TAXONOMIC_CONCEPTS:
        taxonomic_binary_mapping = generate_taxonomic_binary_id_mapping(df_mapping, col)
        if taxonomic_binary_mapping is None:
            continue
        concept_value2id[col] = taxonomic_binary_mapping
        channel_names.extend(
            f"{col}__{value}" for value in taxonomic_binary_mapping if value != "not_given"
        )

    for col in MORPHOLOGIC_CONCEPTS + HEALTH_CONCEPTS + NONCORAL_CONCEPTS:
        if col not in df_mapping.columns:
            continue
        binary_mapping = generate_binary_concept_id_mapping(df_mapping, col)
        if binary_mapping is not None:
            concept_value2id[col] = binary_mapping
            channel_names.append(col)

    rows = [encode_concept_row(row, channel_names) for row in df_mapping.to_dict("records")]
    codes = np.stack(rows) if rows else np.zeros((0, len(channel_names)), dtype=np.int8)
    encoded_df = pd.concat(
        [meta, pd.DataFrame(codes, columns=channel_names, index=df_mapping.index)], axis=1
    )
    return encoded_df, channel_names, concept_value2id


def source_labels_to_concepts(
    source_labels: torch.Tensor,
    lookup: torch.Tensor,
) -> torch.Tensor:
    """Map an integer source-label segmentation map to a per-pixel concept vector.

    Pure GPU index op; ``lookup`` is expected to live on the same device as
    ``source_labels``.

    Args:
        source_labels: Integer label map with shape ``(B, H, W)``, values in
            ``[0, N]`` where 0 is background. Must be a long tensor.
        lookup: Concept lookup of shape ``(N+1, C)``; row 0 is the all-zeros
            background row.

    Returns:
        Concept map with shape ``(B, C, H, W)`` on the same device as inputs.
    """
    if source_labels.dtype != torch.long:
        source_labels = source_labels.long()
    mapped = lookup[source_labels]  # (B, H, W, C)
    return mapped.permute(0, 3, 1, 2).contiguous()


def concept_kind(channel: str) -> str:
    """``genus__acropora`` -> ``genus``; a binary concept -> ``binary``.

    Raises:
        ValueError: ``channel`` has an unknown rank prefix (see ``split_channel``).
    """
    rank, _ = split_channel(channel)
    return "binary" if rank is None else rank


def apply_concept_removal(df_mapping: pd.DataFrame, concepts: Iterable[str]) -> pd.DataFrame:
    """Concept table with ``concepts`` removed, before channel encoding.

    ``rank__value`` sets that rank to ``not_given`` where it equals ``value`` (coarser ranks stay);
    a binary concept's column is dropped. ``rank__none`` cannot be removed: ``none`` marks
    non-organisms and is not a taxon.
    """
    df = df_mapping.copy()
    concepts = list(dict.fromkeys(concepts))
    for concept in concepts:
        rank, value = split_channel(concept)
        if rank is None:
            df = df.drop(columns=concept)
            continue
        if value == NONE_TAXON:
            raise ValueError(f"cannot remove {concept!r}: 'none' is not a taxon")
        df.loc[df[rank].astype(str) == value, rank] = "not_given"
    return df
