"""Pure nodes of the split leakage check: the check and the refusal, and no read or write."""

from __future__ import annotations

import pandas as pd

from segdata_etl.catalog_datasets import PinnedTables
from segdata_etl.splits.inputs import require_crc64nvme
from segdata_etl.splits.leakage import LeakageReport, check_leakage, format_report


class LeakageFound(RuntimeError):
    """An image or a split_group crosses splits; the report and its CSVs are written."""


def check(split_table: pd.DataFrame, coralnet: PinnedTables) -> tuple[LeakageReport, str]:
    """Check the split against the version's images; return the report and its text.

    Raises:
        ValueError: A group the split file lists holds an image without a CRC64NVME.
    """
    images = coralnet.version.images.to_pandas()
    listed = images[images["group"].isin(split_table["group"])]
    require_crc64nvme(listed["group"], listed["crc64nvme"])
    report = check_leakage(split_table, images)
    return report, format_report(report)


def refuse_leakage(report: LeakageReport) -> None:
    """Fail the run, after the report is written, when anything crosses splits.

    Raises:
        LeakageFound: The report finds leakage.
    """
    if report.has_leakage:
        raise LeakageFound("images or split_groups cross splits; see the leakage CSVs")
