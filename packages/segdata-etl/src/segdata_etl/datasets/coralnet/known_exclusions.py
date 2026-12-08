"""CoralNet sources that are excluded from the build on purpose, read from a committed CSV.

``data/known_exclusions.csv`` lists one source per row: ``source_id``, ``kind`` (one of
:data:`KINDS`) and ``reason``, sorted by ``source_id``. ``build-annotations`` treats the exclusion
of a listed source as expected. A source of kind ``rejected`` is complete but kept out of the build
until someone checks its data; ``build-annotations`` drops it without reading it. People edit the
file by hand; the build prints rows to paste for any source it excludes that the file does not
list.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path

REJECTED = "rejected"
KINDS: tuple[str, ...] = ("private", "deleted", "no_confirmed", "content_error", REJECTED)
# Kinds whose groups a pool selection leaves out; the other kinds hold no new data.
LEFT_OUT_KINDS: frozenset[str] = frozenset({REJECTED, "content_error"})
COLUMNS: tuple[str, ...] = ("source_id", "kind", "reason")
PACKAGED_KNOWN_EXCLUSIONS: Traversable = (
    resources.files(__package__) / "data" / "known_exclusions.csv"
)


@dataclass(frozen=True)
class KnownExclusion:
    """One row of the known-exclusions file."""

    source_id: int
    kind: str
    reason: str


def parse_known_exclusions(text: str) -> dict[int, KnownExclusion]:
    """Parse the known-exclusions CSV text, keyed by source id.

    Raises:
        ValueError: The header is not ``source_id,kind,reason``, a ``source_id`` is not a
            non-negative integer, ids are not strictly ascending (so a duplicate is refused), a
            ``kind`` is not in :data:`KINDS`, or a ``reason`` is blank. The message names the line.
    """
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if header != list(COLUMNS):
        raise ValueError(f"known exclusions: header must be {','.join(COLUMNS)}, got {header}")
    rows: dict[int, KnownExclusion] = {}
    previous = -1
    for line, fields in enumerate(reader, start=2):
        if len(fields) != len(COLUMNS):
            raise ValueError(f"known exclusions line {line}: expected 3 fields, got {fields}")
        sid_text, kind, reason = (f.strip() for f in fields)
        if not sid_text.isdigit():
            raise ValueError(f"known exclusions line {line}: bad source_id {sid_text!r}")
        sid = int(sid_text)
        if sid <= previous:
            raise ValueError(
                f"known exclusions line {line}: source_id {sid} is not above {previous}"
            )
        if kind not in KINDS:
            raise ValueError(f"known exclusions line {line}: kind {kind!r} is not one of {KINDS}")
        if not reason:
            raise ValueError(f"known exclusions line {line}: source {sid} has no reason")
        rows[sid] = KnownExclusion(sid, kind, reason)
        previous = sid
    return rows


def load_known_exclusions(
    path: Traversable | Path = PACKAGED_KNOWN_EXCLUSIONS,
) -> dict[int, KnownExclusion]:
    """Read and check the known-exclusions file; see :func:`parse_known_exclusions`."""
    return parse_known_exclusions(path.read_text(encoding="utf-8"))


def split_exclusions(
    exclusions: Mapping[str, list[int]], known: Mapping[int, KnownExclusion]
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Split a build's exclusions (kind to source ids) into those ``known`` lists and the rest.

    Returns:
        ``(expected, unexpected)``, each mapping an exclusion kind to its sorted source ids; a
        kind with no ids on one side is absent from it.
    """
    expected: dict[str, list[int]] = {}
    unexpected: dict[str, list[int]] = {}
    for kind, ids in exclusions.items():
        for sid in sorted(ids):
            side = expected if sid in known else unexpected
            side.setdefault(kind, []).append(sid)
    return expected, unexpected


def group_of(source_id: int) -> str:
    """Return the pool group of CoralNet source ``source_id``."""
    return f"s{source_id}"


def parse_excluded_groups(data: bytes) -> set[str]:
    """Return the pool groups of the sources the exclusions file bytes ``data`` leave out.

    Raises:
        ValueError: The file is malformed; see :func:`parse_known_exclusions`.
    """
    known = parse_known_exclusions(data.decode("utf-8"))
    return {group_of(sid) for sid, row in known.items() if row.kind in LEFT_OUT_KINDS}


def excluded_groups(path: Path) -> set[str]:
    """Return the pool groups of the sources the exclusions file at ``path`` leaves out.

    Raises:
        ValueError: The file is malformed; see :func:`parse_known_exclusions`.
    """
    return parse_excluded_groups(path.read_bytes())
