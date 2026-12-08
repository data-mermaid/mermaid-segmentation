"""The Benthos prepare node, on an in-memory ingested prefix of tiles and masks."""

from __future__ import annotations

import pandas as pd
import pyarrow as pa

from segdata_etl.datasets.benthos_yuval import build_tiles_and_images
from segdata_etl.datasets.external import IngestedImage

from .conftest import ingested_dataset

CLASSES = {"unlabeled": 0, "algae": 1, "coral": 3, "sand": 4}
LABELS = pa.table({"label_id": [1, 3, 4]})
KEYS = [
    "images/RS24/0_0.png",
    "images/RS24/0_4.png",
    "images/CR_DoubleWreck/0_0.png",
    "labels/RS24/0_0.png",
    "labels/RS24/0_4.png",
    "labels/CR_DoubleWreck/0_0.png",
    "classes.json",
]
ANNOTATIONS = [
    ("RS24", "0_0", "unlabeled"),
    ("RS24", "0_0", "algae"),
    ("RS24", "0_0", "coral"),
    ("RS24", "0_4", "algae"),
    ("CR_DoubleWreck", "0_0", "coral"),
]


def test_tiles_are_named_by_site_with_their_mask_keys_and_listed_labels_without_unlabeled() -> None:
    frame = pd.DataFrame(ANNOTATIONS, columns=["site", "image_id", "source_label_name"])
    ingested = ingested_dataset("benthos_yuval", frame, CLASSES, KEYS)

    tile_labels, label_ids, images = build_tiles_and_images(ingested, LABELS)

    assert tile_labels == {"RS24_0_0": {1, 3}, "RS24_0_4": {1}, "CR_DoubleWreck_0_0": {3}}
    assert label_ids == [1, 3, 4]

    def tile(image_id: str, site: str, stem: str) -> IngestedImage:
        key = f"images/{site}/{stem}.png"
        return IngestedImage(image_id, site, key, f"e-{key}", mask_key=f"labels/{site}/{stem}.png")

    assert images == [
        tile("CR_DoubleWreck_0_0", "CR_DoubleWreck", "0_0"),
        tile("RS24_0_0", "RS24", "0_0"),
        tile("RS24_0_4", "RS24", "0_4"),
    ]
