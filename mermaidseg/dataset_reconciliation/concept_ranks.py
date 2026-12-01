"""Taxonomic concept ranks, the concept code and the concept channel layout (stdlib only)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum

#: Label is not an organism. Is a channel, but is not a taxon.
NONE_TAXON = "none"

# Ordered taxonomic ranks used throughout the codebase.
# Keep this centralized so callers can import the canonical ordering.
TAXONOMIC_CONCEPTS = [
    "kingdom",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    # "species",
]


class ConceptCode(IntEnum):
    """Code of one concept channel in a concept row."""

    NOT_GIVEN = 0
    FALSE = 1
    TRUE = 2


def split_channel(name: str) -> tuple[str | None, str]:
    """Split a concept channel name into ``(rank, value)``.

    A taxonomic channel ``rank__value`` gives ``(rank, value)``; a binary channel gives
    ``(None, name)``.

    Raises:
        ValueError: ``name`` holds ``__`` but its prefix is not in ``TAXONOMIC_CONCEPTS``.
    """
    rank, sep, value = name.partition("__")
    if not sep:
        return None, name
    if rank not in TAXONOMIC_CONCEPTS:
        raise ValueError(f"concept channel {name!r} has unknown rank prefix {rank!r}")
    return rank, value


@dataclass(frozen=True)
class RankSlice:
    """Channels ``start:stop`` of one taxonomic rank.

    Attributes:
        rank: Taxonomic rank.
        start: First channel of the rank.
        stop: One past the last channel of the rank.
        values: Value of each channel, in channel order.
        none_index: Position of the ``none`` value within the slice, or ``None`` without one.
    """

    rank: str
    start: int
    stop: int
    values: tuple[str, ...]
    none_index: int | None

    @property
    def width(self) -> int:
        """Number of channels of the rank."""
        return self.stop - self.start


@dataclass(frozen=True)
class ConceptLayout:
    """Which concept channels belong to which rank, and where the binary tail starts.

    Rank channels come first, each rank contiguous and in ``TAXONOMIC_CONCEPTS`` order; the
    binary channels form the tail.

    Attributes:
        channel_names: Every channel name, in channel order.
        ranks: The slice of each rank present, in channel order.
        binary_names: Binary channel names, in channel order.
        binary_offset: Channel index where the binary tail starts.
    """

    channel_names: tuple[str, ...]
    ranks: tuple[RankSlice, ...]
    binary_names: tuple[str, ...]
    binary_offset: int

    @classmethod
    def from_channel_names(cls, names: Iterable[str]) -> ConceptLayout:
        """Build the layout of the ordered channel ``names``.

        Raises:
            ValueError: A name has an unknown rank prefix, a rank's channels are not contiguous,
                ranks are out of ``TAXONOMIC_CONCEPTS`` order, or a rank channel follows a
                binary channel.
        """
        channel_names = tuple(names)
        parsed = [split_channel(name) for name in channel_names]
        offset = next((i for i, (rank, _) in enumerate(parsed) if rank is None), len(channel_names))
        late = [channel_names[i] for i in range(offset, len(parsed)) if parsed[i][0] is not None]
        if late:
            raise ValueError(
                f"rank channels {late} follow the binary channel {channel_names[offset]!r}"
            )
        rank_channels = [(rank, value) for rank, value in parsed[:offset] if rank is not None]
        return cls(
            channel_names=channel_names,
            ranks=_rank_slices(rank_channels),
            binary_names=channel_names[offset:],
            binary_offset=offset,
        )

    @classmethod
    def from_concept_value2id(cls, concept_value2id: Mapping[str, Mapping]) -> ConceptLayout:
        """Build the layout of a model's nested ``concept_value2id``.

        The channels are ``rank__value`` for each value of each rank key other than
        ``not_given``, then the binary keys. Only the keys are read.

        Raises:
            ValueError: As :meth:`from_channel_names`.
        """
        names = [
            f"{rank}__{value}"
            for rank, values in concept_value2id.items()
            if rank in TAXONOMIC_CONCEPTS
            for value in values
            if value != "not_given"
        ]
        names += [key for key in concept_value2id if key not in TAXONOMIC_CONCEPTS]
        return cls.from_channel_names(names)


def _rank_slices(rank_channels: Sequence[tuple[str, str]]) -> tuple[RankSlice, ...]:
    """Group consecutive ``(rank, value)`` channels into one :class:`RankSlice` per rank.

    Raises:
        ValueError: A rank's channels are not contiguous, or ranks are out of
            ``TAXONOMIC_CONCEPTS`` order.
    """
    runs: list[tuple[str, int, list[str]]] = []
    for index, (rank, value) in enumerate(rank_channels):
        if runs and runs[-1][0] == rank:
            runs[-1][2].append(value)
            continue
        if any(seen == rank for seen, _, _ in runs):
            raise ValueError(f"{rank} concept channels are not contiguous")
        runs.append((rank, index, [value]))
    order = [rank for rank, _, _ in runs]
    if order != [rank for rank in TAXONOMIC_CONCEPTS if rank in order]:
        raise ValueError(f"taxonomic ranks must follow TAXONOMIC_CONCEPTS order, got {order}")
    return tuple(
        RankSlice(
            rank=rank,
            start=start,
            stop=start + len(values),
            values=tuple(values),
            none_index=values.index(NONE_TAXON) if NONE_TAXON in values else None,
        )
        for rank, start, values in runs
    )
