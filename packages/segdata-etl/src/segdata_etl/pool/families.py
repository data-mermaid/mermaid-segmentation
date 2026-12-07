"""The label-registry rules and selection hooks of each pool family."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from segdata_etl.datasets.coralnet.known_exclusions import excluded_groups

# A MERMAID benthic attribute or growth form keeps its id when renamed, so its label keeps its
# label_id.
RENAMABLE_COLUMNS = ("name", "mermaid_benthic_attribute", "mermaid_growth_form")


@dataclass(frozen=True)
class FamilyRules:
    """How a family's label registry may change and which groups its selections leave out.

    ``external_ids`` is True for a family whose label ids an outside source assigns, so an added
    id may fall below the registry's largest. ``renamable`` lists the label columns a later
    registry may change. ``excluded_groups`` reads an exclusions file into the groups a selection
    leaves out; None for a family with no exclusions file.
    """

    external_ids: bool
    renamable: tuple[str, ...] = ("name",)
    excluded_groups: Callable[[Path], set[str]] | None = None


_EXTERNAL = FamilyRules(external_ids=True)

_RULES: dict[str, FamilyRules] = {
    "coralnet": FamilyRules(external_ids=True, excluded_groups=excluded_groups),
    "mermaid": FamilyRules(external_ids=False, renamable=RENAMABLE_COLUMNS),
    "catlin_seaview": _EXTERNAL,
    "coralscapes_v2": _EXTERNAL,
    "benthos_yuval": _EXTERNAL,
    "moorea_labeled_corals": _EXTERNAL,
    "pacific_labeled_corals": _EXTERNAL,
    "ucsd_mosaics": _EXTERNAL,
}


def family_rules(family: str) -> FamilyRules:
    """Return the rules of ``family``.

    Raises:
        ValueError: ``family`` is not a known pool family.
    """
    try:
        return _RULES[family]
    except KeyError:
        raise ValueError(f"unknown pool family {family!r}; known: {sorted(_RULES)}") from None
