"""``segdata build moorea_labeled_corals`` from a fake ingest prefix into a local stage."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
from s3_fake import FakeS3

from segdata_etl.common.release import INGEST_BUCKET
from segdata_etl.datasets import moorea_labeled_corals

from .conftest import copy_entry, ingest_manifest_bytes, jpeg, png, stage_build

PREFIX = "external_validation_datasets/moorea_labeled_corals/"
CLASSES = {"unlabeled": 0, "Acrop": 3, "Sand": 8, "Porit": 11}
# (year, image_id, ext) -> bytes
IMAGES = {
    ("2008", "mcr_a", ".jpg"): jpeg(7, 5),
    ("2008", "mcr_b", ".png"): png(6, 4),
    ("2009", "mcr_c", ".jpg"): jpeg(5, 3),
}
Annotation = tuple[str, str, str, int, int, str, str]
ANNOTATIONS: list[Annotation] = [
    ("2008", "mcr_a", ".jpg", 1, 2, "Acrop", "ACROP"),
    ("2008", "mcr_b", ".png", 3, 5, "Sand", "sand"),
    ("2009", "mcr_c", ".jpg", 2, 4, "Porit", "Porit"),
    ("2009", "mcr_c", ".jpg", 0, 0, "Acrop", "acrop"),
]


def _ingested(s3: FakeS3) -> None:
    columns = ["year", "image_id", "image_ext", "row", "col", "source_label_name", "raw_label_name"]
    buf = io.BytesIO()
    pd.DataFrame(ANNOTATIONS, columns=columns).to_parquet(buf, index=False)
    files = {
        "manifest.json": ingest_manifest_bytes("moorea_labeled_corals"),
        "classes.json": json.dumps(CLASSES).encode(),
        "moorea_labeled_corals_annotations.parquet": buf.getvalue(),
    }
    for (year, image_id, ext), data in IMAGES.items():
        files[f"images/{year}/{image_id}{ext}"] = data
    for name, data in files.items():
        s3.put(INGEST_BUCKET, PREFIX + name, data)


def test_build_stages_a_moorea_version_grouped_by_year(repo: Path, tmp_path: Path) -> None:
    s3 = FakeS3()
    _ingested(s3)

    staged = stage_build(moorea_labeled_corals.DATASET, s3, repo, tmp_path)

    assert staged.manifest.dataset == "moorea_labeled_corals"
    assert staged.images.select(["image_id", "key", "group"]).to_pylist() == [
        {"image_id": "mcr_a", "key": "2008/mcr_a.jpg", "group": "2008"},
        {"image_id": "mcr_b", "key": "2008/mcr_b.png", "group": "2008"},
        {"image_id": "mcr_c", "key": "2009/mcr_c.jpg", "group": "2009"},
    ]
    assert staged.points is not None
    assert staged.points.select(["image_id", "label_id"]).to_pylist() == [
        {"image_id": "mcr_a", "label_id": 3},
        {"image_id": "mcr_b", "label_id": 8},
        {"image_id": "mcr_c", "label_id": 11},
        {"image_id": "mcr_c", "label_id": 3},
    ]
    assert staged.copies == [
        copy_entry(
            f"{PREFIX}images/{year}/{image_id}{ext}",
            data,
            f"images/moorea_labeled_corals/{year}/{image_id}{ext}",
        )
        for (year, image_id, ext), data in IMAGES.items()
    ]
    assert staged.manifest.source.citation == (
        "Beijbom et al., 'Automated Annotation of Coral Reef Survey Images', IEEE CVPR, 2012."
    )
    assert staged.manifest.source.license == "CC BY 4.0"
