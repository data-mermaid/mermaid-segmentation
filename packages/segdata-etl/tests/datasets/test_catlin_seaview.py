"""``segdata build catlin_seaview`` from a fake ingest prefix into a local stage."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import pytest
from s3_fake import FakeS3
from taxonomy_fixtures import TAXONOMY_VERSION

from segdata_etl.common.release import INGEST_BUCKET
from segdata_etl.datasets import catlin_seaview
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.layout import taxonomy_prefix

from .conftest import (
    Version,
    build_args,
    copy_entry,
    crc8,
    ingest_manifest_bytes,
    ingested_etag,
    jpeg,
    no_mask,
    probed_columns,
    stage_build,
)

PREFIX = "external_validation_datasets/catlin_seaview/"
# (region, image_id) -> (width, height)
IMAGE_SIZES = {("ATL", "1001"): (7, 5), ("ATL", "1002"): (6, 4), ("PAC_USA", "2001"): (5, 3)}
CLASSES = {"unlabeled": 0, "Acropora digitate": 5, "Loose Substrate: Sand": 9, "Water": 12}
ANNOTATIONS = [
    ("ATL", "1001", 1, 2, "Acropora digitate"),
    ("ATL", "1001", 3, 4, "Loose Substrate: Sand"),
    ("ATL", "1002", 0, 0, "Acropora digitate"),
    ("PAC_USA", "2001", 2, 1, "Water"),
]


def _parquet(rows: list[tuple[str, str, int, int, str]]) -> bytes:
    columns = ["region", "image_id", "row", "col", "source_label_name"]
    buf = io.BytesIO()
    pd.DataFrame(rows, columns=columns).to_parquet(buf, index=False)
    return buf.getvalue()


def _images() -> dict[tuple[str, str], bytes]:
    return {pair: jpeg(*size) for pair, size in IMAGE_SIZES.items()}


def _ingested(
    s3: FakeS3,
    images: dict[tuple[str, str], bytes] | None = None,
    annotations: list[tuple[str, str, int, int, str]] | None = None,
) -> None:
    """Write a Catlin-shaped ingest prefix into ``s3``; the arguments replace the defaults."""
    files = {
        "manifest.json": ingest_manifest_bytes("catlin_seaview", {"damaged_images": 2}),
        "classes.json": json.dumps(CLASSES).encode(),
        "catlin_seaview_annotations.parquet": _parquet(annotations or ANNOTATIONS),
    }
    for (region, image_id), data in (images or _images()).items():
        files[f"images/{region}/{image_id}.jpg"] = data
    for name, data in files.items():
        s3.put(INGEST_BUCKET, PREFIX + name, data)


@pytest.fixture
def staged(repo: Path, tmp_path: Path) -> Version:
    s3 = FakeS3()
    _ingested(s3)
    return stage_build(catlin_seaview.DATASET, s3, repo, tmp_path)


def _image_row(region: str, image_id: str) -> dict[str, object]:
    width, height = IMAGE_SIZES[(region, image_id)]
    data = jpeg(width, height)
    return {
        "image_id": image_id,
        "key": f"{region}/{image_id}.jpg",
        **probed_columns(data),
        "media_type": "image/jpeg",
        "width": width,
        "height": height,
        "group": region,
        **no_mask(),
        "source_fingerprint": ingested_etag(data),
        "source_name": f"{image_id}.jpg",
        "attrs": None,
    }


def test_build_stages_a_v1_points_version_of_the_ingested_images(staged: Version) -> None:
    assert (staged.manifest.schema_version, staged.manifest.dataset) == (1, "catlin_seaview")
    assert staged.manifest.kind == "points"
    assert sorted(staged.images.to_pylist(), key=lambda r: r["image_id"]) == [
        _image_row("ATL", "1001"),
        _image_row("ATL", "1002"),
        _image_row("PAC_USA", "2001"),
    ]


def test_build_stages_the_points_and_counts_labels_from_them(staged: Version) -> None:
    assert staged.points is not None
    assert staged.points.to_pylist() == [
        {"image_id": "1001", "row": 1, "col": 2, "label_id": 5, "annotator": "default"},
        {"image_id": "1001", "row": 3, "col": 4, "label_id": 9, "annotator": "default"},
        {"image_id": "1002", "row": 0, "col": 0, "label_id": 5, "annotator": "default"},
        {"image_id": "2001", "row": 2, "col": 1, "label_id": 12, "annotator": "default"},
    ]
    assert [(c["image_id"], c["label_id"], c["n"]) for c in staged.label_counts.to_pylist()] == [
        ("1001", 5, 1),
        ("1001", 9, 1),
        ("1002", 5, 1),
        ("2001", 12, 1),
    ]
    assert staged.labels.column("label_id").to_pylist() == [5, 9, 12]


def test_build_syncs_the_pinned_taxonomy_under_the_stage_dir(staged: Version) -> None:
    stage = staged.path.parents[3]
    synced = stage / "cache" / DATASET_BUCKET / taxonomy_prefix("mermaid-benthic", TAXONOMY_VERSION)
    assert (synced / "manifest.json").is_file()


def test_build_plans_one_copy_per_image_from_the_ingest_prefix(staged: Version) -> None:
    assert staged.copies == [
        copy_entry(
            f"{PREFIX}images/{region}/{image_id}.jpg",
            jpeg(*IMAGE_SIZES[(region, image_id)]),
            f"images/catlin_seaview/{region}/{image_id}.jpg",
        )
        for region, image_id in sorted(IMAGE_SIZES, key=lambda pair: pair[1])
    ]
    assert staged.uploads == []


def test_build_records_the_catlin_source_and_the_ingest_drops(staged: Version) -> None:
    source = staged.manifest.source
    assert source.uri == f"s3://{INGEST_BUCKET}/{PREFIX}"
    assert source.citation == (
        "Seaview Survey Photo-quadrat and Image Classification Dataset "
        "(Gonzalez-Rivero et al., 2019)"
    )
    assert source.license == "CC BY-NC-SA 4.0"
    assert staged.manifest.stats.dropped == {"damaged_images": 2, "image_unreadable_header": 0}


def test_build_drops_an_undecodable_image_with_its_points_and_counts_it(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _ingested(s3, {**_images(), ("ATL", "1002"): b"not an image"})

    staged = stage_build(catlin_seaview.DATASET, s3, repo, tmp_path)

    assert staged.images.column("image_id").to_pylist() == ["1001", "2001"]
    assert staged.points is not None
    assert set(staged.points.column("image_id").to_pylist()) == {"1001", "2001"}
    assert [copy["dst_key"] for copy in staged.copies] == [
        "images/catlin_seaview/ATL/1001.jpg",
        "images/catlin_seaview/PAC_USA/2001.jpg",
    ]
    assert staged.manifest.stats.dropped == {"damaged_images": 2, "image_unreadable_header": 1}


def test_build_drops_points_outside_their_image_and_an_image_left_with_none(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    # 1001 is 7x5 and 1002 is 4 rows tall: (5, 0) and (4, 0) fall below their images.
    annotations = [
        ("ATL", "1001", 1, 2, "Acropora digitate"),
        ("ATL", "1001", 3, 4, "Loose Substrate: Sand"),
        ("ATL", "1001", 5, 0, "Water"),
        ("ATL", "1002", 4, 0, "Acropora digitate"),
        ("PAC_USA", "2001", 2, 1, "Water"),
    ]
    _ingested(s3, annotations=annotations)

    staged = stage_build(catlin_seaview.DATASET, s3, repo, tmp_path)

    assert staged.images.column("image_id").to_pylist() == ["1001", "2001"]
    assert staged.points is not None
    assert [
        (p["image_id"], p["row"], p["col"], p["label_id"]) for p in staged.points.to_pylist()
    ] == [("1001", 1, 2, 5), ("1001", 3, 4, 9), ("2001", 2, 1, 12)]
    assert [(c["image_id"], c["label_id"], c["n"]) for c in staged.label_counts.to_pylist()] == [
        ("1001", 5, 1),
        ("1001", 9, 1),
        ("2001", 12, 1),
    ]
    assert [copy["dst_key"] for copy in staged.copies] == [
        "images/catlin_seaview/ATL/1001.jpg",
        "images/catlin_seaview/PAC_USA/2001.jpg",
    ]
    assert staged.manifest.stats.dropped == {
        "all_points_out_of_bounds": 1,
        "damaged_images": 2,
        "image_unreadable_header": 0,
        "points_out_of_bounds": 2,
    }


def test_build_keeps_a_stored_image_key_and_suffixes_one_whose_bytes_changed(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _ingested(s3)
    s3.put(DATASET_BUCKET, "images/catlin_seaview/ATL/1001.jpg", jpeg(7, 5))
    s3.put(DATASET_BUCKET, "images/catlin_seaview/ATL/1002.jpg", jpeg(9, 9))
    changed = jpeg(6, 4)

    staged = stage_build(catlin_seaview.DATASET, s3, repo, tmp_path)

    assert {row["image_id"]: row["key"] for row in staged.images.to_pylist()} == {
        "1001": "ATL/1001.jpg",
        "1002": f"ATL/1002~{crc8(changed)}.jpg",
        "2001": "PAC_USA/2001.jpg",
    }
    assert [copy["dst_key"] for copy in staged.copies] == [
        f"images/catlin_seaview/ATL/1002~{crc8(changed)}.jpg",
        "images/catlin_seaview/PAC_USA/2001.jpg",
    ]


def test_build_refuses_an_unpublished_taxonomy_before_probing_an_image(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _ingested(s3)
    stage = tmp_path / "stage"

    with pytest.raises(PublishRefused, match="is not published"):
        catlin_seaview.build(build_args(catlin_seaview.DATASET, stage, "0" * 64), s3)

    assert [key for _, _, key, _ in s3.calls if key.startswith(f"{PREFIX}images/")] == []
    assert not stage.exists()


def _survey(s3, monkeypatch, photo, *, size=994, row=1005):
    import hashlib

    from segdata_etl import catlin_frames

    target = "37035029001"
    other = "37035020101"
    _ingested(
        s3,
        {("IND_MDV", target): jpeg(size, size), ("IND_MDV", other): jpeg(994, 994)},
        [("IND_MDV", target, row, 0, "Water"), ("IND_MDV", other, 0, 0, "Water")],
    )
    monkeypatch.setattr(catlin_frames, "SHA256", {target: hashlib.sha256(photo).hexdigest()})
    return f"{PREFIX}photo_quadrats/IND_MDV/{target}.jpg"


def test_recover_point_only_in_the_reviewed_frame(repo, tmp_path, monkeypatch):
    s3 = FakeS3()
    photo = jpeg(1031, 1031)
    key = _survey(s3, monkeypatch, photo)
    s3.put(INGEST_BUCKET, key, photo)
    version = stage_build(catlin_seaview.DATASET, s3, repo, tmp_path)
    rows = {r["image_id"]: r for r in version.images.to_pylist()}
    assert rows["37035029001"]["width"] == 1031
    assert json.loads(rows["37035029001"]["attrs"])["frame"] == "photo_quadrats"
    assert rows["37035020101"]["width"] == 994
    assert rows["37035020101"]["attrs"] is None
    assert version.points.num_rows == 2
    assert copy_entry(key, photo, "images/catlin_seaview/IND_MDV/37035029001.jpg") in version.copies


def test_a_partial_set_of_reviewed_crops_stops_build(repo, tmp_path, monkeypatch):
    from segdata_etl import catlin_frames

    s3 = FakeS3()
    photo = jpeg(1031, 1031)
    s3.put(INGEST_BUCKET, _survey(s3, monkeypatch, photo), photo)
    monkeypatch.setitem(catlin_frames.SHA256, "37035029501", "0" * 64)
    with pytest.raises(ValueError, match="missing from the ingest.*37035029501"):
        stage_build(catlin_seaview.DATASET, s3, repo, tmp_path)


@pytest.mark.parametrize("bad", ["missing", "checksum", "dimensions", "bounds", "crop", "corrupt"])
def test_bad_survey_frame_stops_build(bad, repo, tmp_path, monkeypatch):
    s3 = FakeS3()
    photo = jpeg(994, 994) if bad == "dimensions" else jpeg(1031, 1031)
    if bad == "corrupt":
        photo = b"bad"
    key = _survey(
        s3,
        monkeypatch,
        photo,
        size=995 if bad == "crop" else 994,
        row=1031 if bad == "bounds" else 1005,
    )
    if bad != "missing":
        s3.put(INGEST_BUCKET, key, photo + b"!" if bad == "checksum" else photo)
    with pytest.raises((ValueError, OSError)):
        stage_build(catlin_seaview.DATASET, s3, repo, tmp_path)
