"""``segdata ingest <name>`` followed by ``segdata pool ingest <name>`` on the same prefix.

The pool ingest reads the manifest the ingest wrote, so every staged part's licence and citation are
the ingest's, and the drop counts it logs are the ones the ingest recorded for the planted damaged or
dropped items.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
from ingest.raw_trees import (
    CATLIN_CSV_HEADER,
    PACIFIC_EVAL_ANN,
    PACIFIC_LABELMAP,
    PACIFIC_SITES,
    add_moorea_image,
    jpg_bytes,
    write_benthos_raw,
    write_catlin_tree,
    write_pacific_subset,
)
from s3_fake import FakeS3

from segdata_etl import cli

from .conftest import make_repo, stage_pool


def _ingest_then_pool(
    name: str,
    raw: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    *workdir_flags: str,
) -> None:
    """Ingest ``raw`` through the CLI parser's defaults, then pool-ingest that prefix.

    Asserts every staged part carries the ingest's licence and citation and no drop.
    """
    s3 = FakeS3()
    argv = ["ingest", name, "--data-dir", str(raw), "--workers", "2", *workdir_flags]
    args = cli.build_parser().parse_args(argv)
    assert args.run(args, s3) == 0
    repo = make_repo(tmp_path, monkeypatch)
    with caplog.at_level(logging.INFO):
        staged = stage_pool(name, s3, repo, tmp_path)
    for part in staged.parts.values():
        assert part.ingest.stats.dropped == {"image_unreadable_header": 0}
        assert part.ingest.source.license
        assert part.ingest.source.citation


def test_catlin_pool_ingest_records_the_ingest_source_and_damaged_image_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    jpg = jpg_bytes(64)
    raw = write_catlin_tree(
        tmp_path / "raw",
        {
            "ATL": f"{CATLIN_CSV_HEADER}\n1,10,3,Sand\n2,5,6,Sand\n",
            "PAC_AUS": f"{CATLIN_CSV_HEADER}\n7,1,2,Coral\n8,4,4,Coral\n",
        },
        # ATL/2 is truncated and PAC_AUS/8 has no file.
        {"ATL/1": jpg, "ATL/2": jpg[: len(jpg) // 2], "PAC_AUS/7": jpg},
    )

    _ingest_then_pool(
        "catlin_seaview",
        raw,
        tmp_path,
        monkeypatch,
        caplog,
        "--workdir",
        str(tmp_path / "work"),
    )

    assert "'damaged_images': 2" in caplog.text


def test_moorea_pool_ingest_records_the_ingest_source_damaged_images_and_off_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    raw = tmp_path / "raw"
    add_moorea_image(raw, "2008", "good.jpg", ["1;1;Sand", "2;2;OFF", "3;3;Off"])
    bad = jpg_bytes()
    add_moorea_image(raw, "2008", "bad.jpg", ["2;2;Coral"], bad[: len(bad) // 2])

    _ingest_then_pool("moorea_labeled_corals", raw, tmp_path, monkeypatch, caplog)

    assert "{'damaged_images': 1, 'off_annotations': 2}" in caplog.text


def test_pacific_pool_ingest_records_the_ingest_source_and_both_annotation_drop_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    raw = tmp_path / "raw"
    # One heron_reef evaluation row has labelid 99 (in no labelmap), another imageid 5 (in no
    # imagemap).
    planted = PACIFIC_EVAL_ANN + "1,10,20,1,2,3,,,,\n" + "1,2,2,99,,,,,,\n" + "5,1,1,1,,,,,,\n"
    for site in PACIFIC_SITES:
        (raw / site).mkdir(parents=True)
        (raw / site / "labelmap.txt").write_text(PACIFIC_LABELMAP)
        for subset in ("reference", "evaluation"):
            write_pacific_subset(
                raw,
                site,
                subset,
                imagemap=f"imageid,imagefile\n1,{site}_{subset}.JPG\n",
                annotations=planted if (site, subset) == ("heron_reef", "evaluation") else None,
            )

    _ingest_then_pool("pacific_labeled_corals", raw, tmp_path, monkeypatch, caplog)

    assert "{'annotations_unknown_archived': 1, 'annotations_unmapped_imageid': 1}" in caplog.text


def test_benthos_pool_ingest_records_the_ingest_source_and_no_drops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    raw = write_benthos_raw(
        tmp_path / "raw", rs24_mask=np.array([[1, 2, 2, 1], [1, 1, 2, 2]], dtype=np.uint8)
    )

    _ingest_then_pool(
        "benthos_yuval",
        raw,
        tmp_path,
        monkeypatch,
        caplog,
        "--workdir",
        str(tmp_path / "work"),
    )
