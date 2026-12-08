"""Pure nodes of the republished-version comparison: the verdicts and the refusal."""

from __future__ import annotations

from segdata_etl.pool.verify import TABLES, compare_table


class TablesDiffer(RuntimeError):
    """A table of the republished version differs from the old version's; the verdicts are printed."""


def compare(old: dict[str, bytes], new: dict[str, bytes]) -> tuple[dict[str, str], str]:
    """Judge each table either version holds; return the verdicts and one ``<table>: <verdict>`` line each."""
    verdicts = {
        name: compare_table(name, old.get(name), new.get(name))
        for name in TABLES
        if name in old or name in new
    }
    return verdicts, "\n".join(f"{name}: {verdict}" for name, verdict in verdicts.items())


def refuse_differences(verdicts: dict[str, str]) -> None:
    """Fail the run, after the verdicts are printed, when any table differs.

    Raises:
        TablesDiffer: Names each differing table.
    """
    differing = [name for name, verdict in verdicts.items() if verdict.startswith("differs")]
    if differing:
        raise TablesDiffer(f"tables differ: {differing}")
