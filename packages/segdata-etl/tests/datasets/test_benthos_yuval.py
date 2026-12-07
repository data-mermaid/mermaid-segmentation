"""``segdata pool ingest benthos_yuval`` from a fake ingest prefix of tiles and masks into a local stage."""

from __future__ import annotations

import io
import json
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from pool.test_seed import publish_pool
from s3_fake import FakeS3

from segdata_etl.datasets import benthos_yuval
from segdata_spec import DATASET_BUCKET

from .conftest import (
    INGEST_BUCKET,
    Staged,
    assert_copies_match_sources,
    crc8,
    ingest_args,
    ingest_manifest_bytes,
    ingested_etag,
    make_repo,
    mask_png,
    png,
    probed_columns,
    publish_fixture_taxonomy,
    stage_pool,
)

PREFIX = "external_validation_datasets/benthos_yuval/"
CLASSES = {"unlabeled": 0, "algae": 1, "coral": 3, "sand": 4}
# RS24/0_0 holds {0: 5, 1: 7, 3: 4} pixels.
MASK_RS24_0_0 = np.array([[0, 0, 0, 0], [0, 1, 1, 1], [1, 1, 1, 1], [3, 3, 3, 3]])
MASK_CR_0_0 = np.full((3, 3), 3)
# (site, stem) -> (image width, image height, mask array)
TILES = {
    ("RS24", "0_0"): (4, 4, MASK_RS24_0_0),
    ("RS24", "0_4"): (4, 2, np.ones((2, 4))),
    ("CR_DoubleWreck", "0_0"): (3, 3, MASK_CR_0_0),
}
Annotation = tuple[str, str, str, int, int]
ANNOTATIONS: list[Annotation] = [
    ("RS24", "0_0", "unlabeled", 4, 4),
    ("RS24", "0_0", "algae", 4, 4),
    ("RS24", "0_0", "coral", 4, 4),
    ("RS24", "0_4", "algae", 2, 4),
    ("CR_DoubleWreck", "0_0", "coral", 3, 3),
]


def _parquet(rows: list[Annotation]) -> bytes:
    columns = ["site", "image_id", "source_label_name", "tile_height", "tile_width"]
    buf = io.BytesIO()
    pd.DataFrame(rows, columns=columns).to_parquet(buf, index=False)
    return buf.getvalue()


def _ingested(
    s3: FakeS3,
    annotations: list[Annotation] = ANNOTATIONS,
    masks: dict[tuple[str, str], np.ndarray | None] | None = None,
) -> dict[str, bytes]:
    """Write a Benthos-shaped prefix; ``masks`` overrides a tile's mask, None drops it."""
    files = {
        "manifest.json": ingest_manifest_bytes("benthos_yuval"),
        "classes.json": json.dumps(CLASSES).encode(),
        "benthos_yuval_annotations.parquet": _parquet(annotations),
    }
    overrides = masks or {}
    for (site, stem), (width, height, mask) in TILES.items():
        files[f"images/{site}/{stem}.png"] = png(width, height)
        mask = overrides.get((site, stem), mask)
        if mask is not None:
            files[f"labels/{site}/{stem}.png"] = mask_png(mask)
    for name, data in files.items():
        s3.put(INGEST_BUCKET, PREFIX + name, data)
    return files


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_repo(tmp_path, monkeypatch)


@pytest.fixture
def s3() -> FakeS3:
    fake = FakeS3()
    _ingested(fake)
    return fake


@pytest.fixture
def staged(s3: FakeS3, repo: Path, tmp_path: Path) -> Staged:
    return stage_pool(benthos_yuval.DATASET, s3, repo, tmp_path)


def _file(s3: FakeS3, name: str) -> bytes:
    return s3.objects[(INGEST_BUCKET, PREFIX + name)]


def test_ingest_names_tiles_by_site_with_their_mask_columns(s3: FakeS3, staged: Staged) -> None:
    def row(site: str, stem: str, w: int, h: int) -> dict[str, object]:
        image = _file(s3, f"images/{site}/{stem}.png")
        mask = _file(s3, f"labels/{site}/{stem}.png")
        return {
            "image_id": f"{site}_{stem}",
            "key": f"{site}/{site}_{stem}.png",
            **probed_columns(image),
            "media_type": "image/png",
            "width": w,
            "height": h,
            "group": site,
            "mask_key": f"{site}/{site}_{stem}_mask.png",
            **probed_columns(mask, "mask_"),
            "source_fingerprint": ingested_etag(image),
            "source_name": f"{stem}.png",
            "attrs": None,
        }

    assert sorted(staged.rows("images"), key=lambda r: r["image_id"]) == [
        row("CR_DoubleWreck", "0_0", 3, 3),
        row("RS24", "0_0", 4, 4),
        row("RS24", "0_4", 4, 2),
    ]


def test_ingest_plans_image_copies_and_stages_each_mask_for_upload(
    s3: FakeS3, staged: Staged
) -> None:
    assert_copies_match_sources(
        staged,
        {
            f"{site}_{stem}": (
                f"{PREFIX}images/{site}/{stem}.png",
                _file(s3, f"images/{site}/{stem}.png"),
            )
            for site, stem in TILES
        },
    )
    uploads = {}
    for site, stem in sorted(TILES):
        mask = _file(s3, f"labels/{site}/{stem}.png")
        key = f"images/benthos_yuval/{site}/{site}_{stem}_mask.png"
        assert (staged.stage / DATASET_BUCKET / key).read_bytes() == mask
        uploads.setdefault(site, []).append(
            {
                "local_path": f"{DATASET_BUCKET}/{key}",
                "dst_bucket": DATASET_BUCKET,
                "dst_key": key,
                "size": len(mask),
                "crc64nvme": probed_columns(mask)["crc64nvme"],
                "content_type": "image/png",
            }
        )
    assert {group: part.uploads for group, part in staged.parts.items()} == uploads


def test_ingest_stages_dense_parts_counting_mask_pixels_without_unlabeled(
    staged: Staged,
) -> None:
    assert {part.ingest.kind for part in staged.parts.values()} == {"dense"}
    assert {part.points for part in staged.parts.values()} == {None}
    assert sorted(staged.rows("label_counts"), key=lambda r: (r["image_id"], r["label_id"])) == [
        {"image_id": "CR_DoubleWreck_0_0", "label_id": 3, "n": 9},
        {"image_id": "RS24_0_0", "label_id": 1, "n": 7},
        {"image_id": "RS24_0_0", "label_id": 3, "n": 4},
        {"image_id": "RS24_0_4", "label_id": 1, "n": 8},
    ]


@pytest.mark.parametrize(
    ("masks", "annotations", "message"),
    [
        ({("RS24", "0_4"): np.ones((3, 4))}, ANNOTATIONS, "RS24_0_4.*size"),
        ({("RS24", "0_4"): np.full((2, 4), 2)}, ANNOTATIONS, r"RS24_0_4.*\[2\]"),
        ({}, [a for a in ANNOTATIONS if a[:3] != ("RS24", "0_0", "coral")], "RS24_0_0.*labels"),
        ({("RS24", "0_4"): None}, ANNOTATIONS, "labels/RS24/0_4.png"),
        ({("RS24", "0_4"): np.ones((2, 4, 3), dtype=np.uint8)}, ANNOTATIONS, "RS24_0_4.*mode RGB"),
    ],
    ids=[
        "size-differs",
        "value-not-a-label",
        "labels-disagree-with-parquet",
        "mask-missing",
        "rgb-mask",
    ],
)
def test_ingest_refuses_a_bad_mask_before_staging(
    repo: Path,
    tmp_path: Path,
    masks: dict[tuple[str, str], np.ndarray | None],
    annotations: list[Annotation],
    message: str,
) -> None:
    s3 = FakeS3()
    _ingested(s3, annotations, masks)
    stage = tmp_path / "stage"
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)

    with pytest.raises(ValueError, match=message):
        benthos_yuval.run(ingest_args(benthos_yuval.DATASET, stage, taxonomy_sha), s3)

    assert not stage.exists()


def test_ingest_drops_a_tile_with_an_unreadable_header_with_its_mask_and_counts(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _ingested(s3)
    s3.put(INGEST_BUCKET, PREFIX + "images/RS24/0_4.png", b"not an image")

    staged = stage_pool(benthos_yuval.DATASET, s3, repo, tmp_path)

    assert staged.parts["RS24"].ingest.stats.dropped == {"image_unreadable_header": 1}
    assert [r["image_id"] for r in staged.parts["RS24"].images.to_pylist()] == ["RS24_0_0"]
    assert not (
        staged.stage / DATASET_BUCKET / "images/benthos_yuval/RS24/RS24_0_4_mask.png"
    ).exists()
    assert [r["dst_key"] for r in staged.parts["RS24"].uploads] == [
        "images/benthos_yuval/RS24/RS24_0_0_mask.png"
    ]
    assert staged.parts["RS24"].label_counts.to_pylist() == [
        {"image_id": "RS24_0_0", "label_id": 1, "n": 7},
        {"image_id": "RS24_0_0", "label_id": 3, "n": 4},
    ]


def test_reingesting_changed_mask_bytes_stages_them_at_a_crc_suffixed_mask_key_only(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _ingested(s3)
    first = stage_pool(benthos_yuval.DATASET, s3, repo, tmp_path)
    publish_pool(s3, first.stage)
    # The same labels as MASK_RS24_0_0 in other places, so the mask still passes the dense check.
    changed = mask_png(MASK_RS24_0_0[::-1])
    s3.put(INGEST_BUCKET, PREFIX + "labels/RS24/0_0.png", changed)
    again = tmp_path / "again"
    args = ingest_args(benthos_yuval.DATASET, again, first.taxonomy_sha)

    assert args.run(args, s3) == 0

    (part,) = (again / DATASET_BUCKET / "pool" / benthos_yuval.DATASET / "RS24").iterdir()
    rows = {r["image_id"]: r for r in pq.read_table(part / "images.parquet").to_pylist()}
    suffixed = f"RS24/RS24_0_0~{crc8(changed)}_mask.png"
    assert {i: (r["key"], r["mask_key"]) for i, r in rows.items()} == {
        "RS24_0_0": ("RS24/RS24_0_0.png", suffixed),
        "RS24_0_4": ("RS24/RS24_0_4.png", "RS24/RS24_0_4_mask.png"),
    }
    assert (again / DATASET_BUCKET / "images/benthos_yuval" / suffixed).read_bytes() == changed
    uploads = [json.loads(line) for line in (part / "uploads.jsonl").read_text().splitlines()]
    assert [u["dst_key"] for u in uploads] == [f"images/benthos_yuval/{suffixed}"]
    assert not (part / "copies.jsonl").exists()
    staged_images = again / DATASET_BUCKET / "images"
    assert sorted(p.name for p in staged_images.rglob("*") if p.is_file()) == [
        PurePosixPath(suffixed).name
    ]


def test_ingest_refuses_a_mask_with_no_tile_before_staging(repo: Path, tmp_path: Path) -> None:
    s3 = FakeS3()
    _ingested(s3)
    s3.put(INGEST_BUCKET, PREFIX + "labels/RS24/9_9.png", mask_png(np.ones((4, 4))))
    stage = tmp_path / "stage"
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)

    with pytest.raises(ValueError, match=r"benthos masks.*unexpected \['labels/RS24/9_9.png'\]"):
        benthos_yuval.run(ingest_args(benthos_yuval.DATASET, stage, taxonomy_sha), s3)

    assert not stage.exists()
