"""``segdata build ucsd_mosaics`` from a faked Hugging Face revision into a local stage."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pytest
from s3_fake import FakeS3
from taxonomy_fixtures import publish_fixture_taxonomy

from segdata_etl.datasets import ucsd_mosaics

from .conftest import build_args, jpeg, open_version
from .hf_helpers import image_col, install_hub, mask_png

DATASET = "ucsd_mosaics"
CSV = "label_id,name,mermaid_benthic_attribute\n1,coral,hard coral\n2,sand,sand\n"
CLASSES = [{"id": 1, "name": "coral"}, {"id": 2, "name": "sand"}]

IMG_A = jpeg(4, 3)
MASK_A = mask_png([1] * 8 + [2] * 4, 4, 3)
IMG_B = jpeg(3, 2)
MASK_B = mask_png([2] * 6, 3, 2)


def test_build_stages_a_dense_version_with_one_group_per_site(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shard = {
        "filename": pa.array(["mosaic_a.png", "mosaic_b.png"]),
        "site": pa.array(["Site1", "Site2"]),
        "original_split": pa.array(["train", "test"]),
        "image": image_col([IMG_A, IMG_B]),
        "label": image_col([MASK_A, MASK_B]),
    }
    hub = install_hub(
        monkeypatch,
        tmp_path,
        dataset=DATASET,
        vocabulary=("classes.json", CLASSES),
        curated_csv=CSV,
        shards={"data/train-00000-of-00001.parquet": shard},
    )
    s3 = FakeS3()
    stage = tmp_path / "stage"
    args = build_args(DATASET, stage, publish_fixture_taxonomy(s3, repo))

    assert ucsd_mosaics.build(args, s3) == 0

    staged = open_version(stage, DATASET)
    assert hub.revisions == {ucsd_mosaics.REVISION}
    assert (staged.manifest.schema_version, staged.manifest.kind) == (1, "dense")
    assert {
        r["image_id"]: (r["group"], r["key"], r["mask_key"]) for r in staged.images.to_pylist()
    } == {
        "mosaic_a": ("site1", "site1/mosaic_a.jpg", "site1/mosaic_a_label.png"),
        "mosaic_b": ("site2", "site2/mosaic_b.jpg", "site2/mosaic_b_label.png"),
    }
    assert sorted(
        (c["image_id"], c["label_id"], c["n"]) for c in staged.label_counts.to_pylist()
    ) == [("mosaic_a", 1, 8), ("mosaic_a", 2, 4), ("mosaic_b", 2, 6)]
    assert len(staged.uploads) == 4
    assert staged.manifest.source.uri == "hf://datasets/josauder/UCSD-mosaics-mirror"
    assert staged.manifest.source.revision == ucsd_mosaics.REVISION
