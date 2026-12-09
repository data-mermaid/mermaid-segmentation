"""``segdata build benthos_yuval`` from a fake ingest prefix of tiles and masks, and its mask checks."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from s3_fake import FakeS3, crc64nvme

from segdata_etl.common.copy_plan import ImageHeader
from segdata_etl.common.release import INGEST_BUCKET
from segdata_etl.datasets import benthos_yuval
from segdata_etl.datasets.external import IngestedImage
from segdata_spec import DATASET_BUCKET

from .conftest import ingest_manifest_bytes, ingested_etag, mask_png, png, stage_build

PREFIX = "external_validation_datasets/benthos_yuval/"
CLASSES = {"unlabeled": 0, "algae": 1, "coral": 3, "sand": 4}
# RS24/0_0 holds {0: 5, 1: 7, 3: 4} pixels.
MASK_RS24_0_0 = np.array([[0, 0, 0, 0], [0, 1, 1, 1], [1, 1, 1, 1], [3, 3, 3, 3]])
# (site, stem) -> (image width, image height, mask array)
TILES = {
    ("RS24", "0_0"): (4, 4, MASK_RS24_0_0),
    ("RS24", "0_4"): (4, 2, np.ones((2, 4))),
    ("CR_DoubleWreck", "0_0"): (3, 3, np.full((3, 3), 3)),
}
Annotation = tuple[str, str, str, int, int]
ANNOTATIONS: list[Annotation] = [
    ("RS24", "0_0", "unlabeled", 4, 4),
    ("RS24", "0_0", "algae", 4, 4),
    ("RS24", "0_0", "coral", 4, 4),
    ("RS24", "0_4", "algae", 2, 4),
    ("CR_DoubleWreck", "0_0", "coral", 3, 3),
]


def _annotations() -> pd.DataFrame:
    columns = ["site", "image_id", "source_label_name", "tile_height", "tile_width"]
    return pd.DataFrame(ANNOTATIONS, columns=columns)


def _ingested(s3: FakeS3) -> None:
    buf = io.BytesIO()
    _annotations().to_parquet(buf, index=False)
    files = {
        "manifest.json": ingest_manifest_bytes("benthos_yuval"),
        "classes.json": json.dumps(CLASSES).encode(),
        "benthos_yuval_annotations.parquet": buf.getvalue(),
    }
    for (site, stem), (width, height, mask) in TILES.items():
        files[f"images/{site}/{stem}.png"] = png(width, height)
        files[f"labels/{site}/{stem}.png"] = mask_png(mask)
    for name, data in files.items():
        s3.put(INGEST_BUCKET, PREFIX + name, data)


def test_tile_labels_lists_each_tiles_label_ids_without_unlabeled() -> None:
    assert benthos_yuval._tile_labels(_annotations(), CLASSES) == {
        "RS24_0_0": {1, 3},
        "RS24_0_4": {1},
        "CR_DoubleWreck_0_0": {3},
    }


def test_checked_counts_refuses_a_mask_holding_a_label_id_not_in_the_labels() -> None:
    image = IngestedImage(image_id="t", group="g", key="images/g/t.png", etag="e")
    sniffed = {image.key: ImageHeader("image/png", 2, 1)}

    with pytest.raises(ValueError, match="tile t"):
        benthos_yuval._checked_counts(
            [image], sniffed, {"t": mask_png(np.array([[1, 4]]))}, {"t": {1, 4}}, [1, 3]
        )


def test_checked_counts_refuses_a_mask_whose_labels_differ_from_the_tiles_rows() -> None:
    image = IngestedImage(image_id="t", group="g", key="images/g/t.png", etag="e")
    sniffed = {image.key: ImageHeader("image/png", 2, 1)}

    with pytest.raises(ValueError, match=r"mask labels \[1\] differ from .* labels \[1, 3\]"):
        benthos_yuval._checked_counts(
            [image], sniffed, {"t": mask_png(np.array([[1, 1]]))}, {"t": {1, 3}}, [1, 3]
        )


def test_build_stages_each_mask_for_upload_and_counts_labels_from_mask_pixels(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _ingested(s3)

    staged = stage_build(benthos_yuval.DATASET, s3, repo, tmp_path)

    assert staged.manifest.kind == "dense"
    assert staged.points is None
    assert staged.label_counts.to_pylist() == [
        {"image_id": "CR_DoubleWreck_0_0", "label_id": 3, "n": 9},
        {"image_id": "RS24_0_0", "label_id": 1, "n": 7},
        {"image_id": "RS24_0_0", "label_id": 3, "n": 4},
        {"image_id": "RS24_0_4", "label_id": 1, "n": 8},
    ]
    expected = []
    for (site, stem), (_, _, mask) in sorted(TILES.items()):
        key = f"images/benthos_yuval/{site}/{site}_{stem}_mask.png"
        data = mask_png(mask)
        assert (tmp_path / "stage" / DATASET_BUCKET / key).read_bytes() == data
        expected.append(
            {
                "local_path": f"{DATASET_BUCKET}/{key}",
                "dst_bucket": DATASET_BUCKET,
                "dst_key": key,
                "size": len(data),
                "crc64nvme": crc64nvme(data),
                "content_type": "image/png",
            }
        )
    assert staged.uploads == expected
    assert sorted(r["mask_etag"] for r in staged.images.to_pylist()) == sorted(
        ingested_etag(mask_png(mask)) for _, _, mask in TILES.values()
    )
    assert len(staged.copies) == 3
