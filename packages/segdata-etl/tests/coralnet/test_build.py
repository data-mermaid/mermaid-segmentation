"""``segdata build coralnet``: one curated, mapped ``coralnet`` version staged from a fake scrape."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from s3_fake import FakeS3, crc64nvme
from taxonomy_fixtures import CLEAN_GIT, TAXONOMY_VERSION, publish_fixture_taxonomy

from coralnet_scraper.s3_io import read_csv_s3
from segdata_etl import cli
from segdata_etl.datasets.coralnet import annotations, build
from segdata_etl.datasets.coralnet.known_exclusions import KnownExclusion
from segdata_etl.label_maps.coralnet_api import CoralNetLabelMapping, CoralNetLabelMappings
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.layout import MANIFEST_NAME
from segdata_spec.manifest import Manifest
from segdata_spec.schema import (
    IMAGES_TABLE,
    LABEL_COUNTS_TABLE,
    LABELS_TABLE,
    POINTS_TABLE,
)

SCRAPE = "scrape"
PREFIX = "coralnet-public-images"
COMPLETED = "2026-12-01T10:00:00+00:00"
LABELSET = b"Label ID,Name\n10,Acropora\n20,Sand\n"
FETCHED_AT = "2026-12-05T08:00:00+00:00"


def _jpeg(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 120, 200)).save(buf, format="JPEG")
    return buf.getvalue()


@dataclass(frozen=True)
class ScrapedImage:
    """One scraped image: its source, id, image_list name, bytes and ``(row, col, label)`` points."""

    source_id: int
    image_id: str
    name: str
    data: bytes
    points: tuple[tuple[int, int, int], ...]


IMAGE_101 = ScrapedImage(1, "101", "a.jpg", _jpeg(8, 6), ((1, 2, 10), (3, 4, 20)))
IMAGE_201 = ScrapedImage(2, "201", "b.jpg", _jpeg(5, 5), ((0, 0, 10),))


def _mapping(provider_id: int, ba_id: str, ba_name: str, gf: str | None) -> CoralNetLabelMapping:
    return CoralNetLabelMapping(
        id=f"m{provider_id}",
        benthic_attribute_id=ba_id,
        benthic_attribute_name=ba_name,
        growth_form_id=gf,
        growth_form_name=None if gf is None else "Branching",
        provider="CoralNet",
        provider_id=provider_id,
        provider_label=None,
    )


MAPPINGS = CoralNetLabelMappings(
    records={
        10: _mapping(10, "ba-acro", "Acropora", "g1"),
        20: _mapping(20, "ba-sand", "Sand", None),
    },
    source="api",
    fetched_at=FETCHED_AT,
)


def scrape_key(image: ScrapedImage) -> str:
    return f"{PREFIX}/s{image.source_id}/images/{image.image_id}.jpg"


def put_source(
    s3: FakeS3,
    source_id: int,
    images: list[ScrapedImage],
    *,
    objects: bool = True,
    completed_at: str = COMPLETED,
    skipped: tuple[int, ...] = (),
) -> None:
    """Write a source's CSVs and marker, and its image objects unless ``objects`` is False.

    The marker records ``completed_at`` and the ``skipped`` image ids.
    """
    base = f"{PREFIX}/s{source_id}/"
    annotation_rows = [
        f"{image.name},{row},{col},{label},Confirmed"
        for image in images
        for row, col, label in image.points
    ]
    image_rows = [f"{image.name},/image/{image.image_id}/view/" for image in images]
    files = {
        "annotations.csv": "\n".join(["Name,Row,Column,Label ID,Status", *annotation_rows]) + "\n",
        "image_list.csv": "\n".join(["Name,Image Page", *image_rows]) + "\n",
        "_complete.json": json.dumps(
            {"completed_at": completed_at, "skipped_image_ids": list(skipped)}
        ),
    }
    for name, text in files.items():
        s3.put(SCRAPE, base + name, text.encode())
    s3.put(SCRAPE, base + "labelset.csv", LABELSET)
    if objects:
        for image in images:
            s3.put(SCRAPE, scrape_key(image), image.data)


@pytest.fixture(autouse=True)
def _scrape_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MERMAID_CORALNET_BUCKET", SCRAPE)
    monkeypatch.setenv("MERMAID_CORALNET_PREFIX", PREFIX)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root holding ``uv.lock``, with a clean pushed git state."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "uv.lock").write_text("lock")
    monkeypatch.setattr("segdata_spec.git.find_repo_root", lambda _start: root)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: CLEAN_GIT)
    return root


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> FakeS3:
    """The fake holding the scrape; the CSV reads go to it, and the API serves ``MAPPINGS``."""
    fake = FakeS3()
    monkeypatch.setattr(annotations, "make_s3_client", lambda **_kw: fake)
    monkeypatch.setattr(annotations, "make_ibis_connection", lambda: None)
    monkeypatch.setattr(
        annotations, "make_csv_reader_ibis", lambda _con, client: partial(read_csv_s3, client)
    )
    monkeypatch.setattr(build, "fetch_coralnet_label_mappings", lambda: MAPPINGS)
    return fake


@pytest.fixture
def scrape(s3: FakeS3) -> FakeS3:
    """Source 1 holds image 101 and source 2 image 201, each with its CSVs, marker and object."""
    put_source(s3, 1, [IMAGE_101])
    put_source(s3, 2, [IMAGE_201])
    return s3


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


@dataclass(frozen=True)
class Version:
    """The one staged ``coralnet`` version: its folder, manifest, tables and copies."""

    path: Path
    manifest: Manifest
    images: pa.Table
    points: pa.Table
    labels: pa.Table
    label_counts: pa.Table
    copies: list[dict[str, Any]]


def open_version(stage: Path) -> Version:
    (path,) = (stage / DATASET_BUCKET / "datasets" / "coralnet").iterdir()
    return Version(
        path=path,
        manifest=Manifest.model_validate_json((path / MANIFEST_NAME).read_bytes()),
        images=pq.read_table(path / IMAGES_TABLE),
        points=pq.read_table(path / POINTS_TABLE),
        labels=pq.read_table(path / LABELS_TABLE),
        label_counts=pq.read_table(path / LABEL_COUNTS_TABLE),
        copies=_jsonl(path / "copies.jsonl"),
    )


def build_args(stage: Path, taxonomy_sha: str, source_ids: str = "all") -> Any:
    argv = ["build", "coralnet", "--stage-dir", str(stage), "--workers", "2"]
    argv += ["--taxonomy-version", TAXONOMY_VERSION, "--taxonomy-manifest-sha256", taxonomy_sha]
    return cli.build_parser().parse_args([*argv, "--source-ids", source_ids])


def run_build(s3: FakeS3, repo: Path, tmp_path: Path, source_ids: str = "all") -> Version:
    """Publish the fixture taxonomy, run ``build coralnet`` and open the staged version."""
    stage = tmp_path / "stage"
    args = build_args(stage, publish_fixture_taxonomy(s3, repo), source_ids)
    assert args.run(args, s3) == 0
    return open_version(stage)


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()  # noqa: S324


def image_row(
    image: ScrapedImage, width: int, height: int, key: str | None = None
) -> dict[str, Any]:
    return {
        "image_id": image.image_id,
        "key": key or f"s{image.source_id}/{image.image_id}.jpg",
        "etag": _md5(image.data),
        "size": len(image.data),
        "crc64nvme": crc64nvme(image.data),
        "media_type": "image/jpeg",
        "width": width,
        "height": height,
        "group": f"s{image.source_id}",
        "mask_key": None,
        "mask_etag": None,
        "mask_size": None,
        "mask_crc64nvme": None,
        "source_fingerprint": _md5(image.data),
        "source_name": image.name,
        "attrs": json.dumps({"source_id": image.source_id, "source_key": scrape_key(image)}),
    }


def copy_entry(image: ScrapedImage, key: str | None = None) -> dict[str, Any]:
    return {
        "src_bucket": SCRAPE,
        "src_key": scrape_key(image),
        "src_etag": _md5(image.data),
        "etag": _md5(image.data),
        "dst_bucket": DATASET_BUCKET,
        "dst_key": "images/coralnet/" + (key or f"s{image.source_id}/{image.image_id}.jpg"),
        "size": len(image.data),
        "crc64nvme": crc64nvme(image.data),
    }


def test_build_stages_a_points_version_of_the_scraped_sources(
    scrape: FakeS3, repo: Path, tmp_path: Path
) -> None:
    version = run_build(scrape, repo, tmp_path)

    assert (version.manifest.dataset, version.manifest.kind) == ("coralnet", "points")
    assert version.images.to_pylist() == [image_row(IMAGE_101, 8, 6), image_row(IMAGE_201, 5, 5)]
    assert version.points.to_pylist() == [
        {"image_id": "101", "row": 1, "col": 2, "label_id": 10, "annotator": "default"},
        {"image_id": "101", "row": 3, "col": 4, "label_id": 20, "annotator": "default"},
        {"image_id": "201", "row": 0, "col": 0, "label_id": 10, "annotator": "default"},
    ]
    assert version.copies == [copy_entry(IMAGE_101), copy_entry(IMAGE_201)]
    assert version.label_counts.to_pylist() == [
        {"image_id": "101", "label_id": 10, "n": 1},
        {"image_id": "101", "label_id": 20, "n": 1},
        {"image_id": "201", "label_id": 10, "n": 1},
    ]
    source = version.manifest.source
    assert (source.type, source.uri) == ("coralnet-scrape", f"s3://{SCRAPE}/{PREFIX}/")
    assert (source.citation, source.license) == (None, None)


IMAGE_301 = ScrapedImage(3, "301", "c.jpg", _jpeg(4, 4), ((2, 2, 20),))


def _groups(version: Version) -> set[str]:
    return set(version.images.column("group").to_pylist())


def test_left_out_kinds_are_absent_and_a_listed_private_source_with_data_is_kept(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for sid, image in ((1, IMAGE_101), (2, IMAGE_201), (3, IMAGE_301)):
        put_source(s3, sid, [image])
    known = {
        1: KnownExclusion(1, "private", "r"),
        2: KnownExclusion(2, "rejected", "r"),
        3: KnownExclusion(3, "content_error", "r"),
    }
    monkeypatch.setattr(build, "load_known_exclusions", lambda: known)

    version = run_build(s3, repo, tmp_path)

    assert _groups(version) == {"s1"}
    assert set(version.points.column("image_id").to_pylist()) == {"101"}


def _write_parquet(path: Path, frame: pd.DataFrame) -> Path:
    frame.to_parquet(path, index=False)
    return path


def test_a_blacklisted_image_is_dropped_with_its_points_and_counted(
    scrape: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blacklist = _write_parquet(tmp_path / "blacklist.parquet", pd.DataFrame({"image_id": ["201"]}))
    monkeypatch.setattr(build, "BLACKLIST_PATH", blacklist)

    version = run_build(scrape, repo, tmp_path)

    assert version.images.column("image_id").to_pylist() == ["101"]
    assert set(version.points.column("image_id").to_pylist()) == {"101"}
    assert version.manifest.stats.dropped["blacklisted_images"] == 1
    assert version.label_counts.to_pylist() == [
        {"image_id": "101", "label_id": 10, "n": 1},
        {"image_id": "101", "label_id": 20, "n": 1},
    ]


def test_an_annotation_override_replaces_the_points_of_its_image(
    scrape: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    overrides = pd.DataFrame(
        {
            "image_id": ["101"],
            "row": pd.array([1], dtype="int16"),
            "col": pd.array([2], dtype="int16"),
            "coralnet_id": pd.array([20], dtype="int32"),
        }
    )
    monkeypatch.setattr(
        build, "OVERRIDES_PATH", _write_parquet(tmp_path / "overrides.parquet", overrides)
    )

    version = run_build(scrape, repo, tmp_path)

    assert [p for p in version.points.to_pylist() if p["image_id"] == "101"] == [
        {"image_id": "101", "row": 1, "col": 2, "label_id": 20, "annotator": "default"}
    ]


def test_labels_carry_the_api_mapping_and_the_fetched_mapping_is_staged(
    scrape: FakeS3, repo: Path, tmp_path: Path
) -> None:
    version = run_build(scrape, repo, tmp_path)

    assert version.labels.to_pylist() == [
        {
            "label_id": 10,
            "name": "Acropora",
            "mermaid_benthic_attribute_id": "ba-acro",
            "mermaid_benthic_attribute": "Acropora",
            "mermaid_growth_form": "Branching",
            "mermaid_growth_form_id": "g1",
            "mapping_source": "mermaid_api",
        },
        {
            "label_id": 20,
            "name": "Sand",
            "mermaid_benthic_attribute_id": "ba-sand",
            "mermaid_benthic_attribute": "Sand",
            "mermaid_growth_form": None,
            "mermaid_growth_form_id": "",
            "mapping_source": "mermaid_api",
        },
    ]
    staged = json.loads((version.path / "label_mappings.json").read_bytes())
    assert staged == {
        "fetched_at": FETCHED_AT,
        "sha256": MAPPINGS.sha256,
        "records": [MAPPINGS.records[10], MAPPINGS.records[20]],
    }
    assert "label_mappings.json" in version.manifest.files
    mapping = version.manifest.label_mapping
    assert mapping is not None
    assert (mapping.source, mapping.sha256) == ("mermaid_api", MAPPINGS.sha256)
    assert mapping.fetched_at == datetime.fromisoformat(FETCHED_AT)
    assert (mapping.path, mapping.git_ref) == (None, None)


def test_a_mapped_attribute_absent_from_the_taxonomy_stages_nothing(
    scrape: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = {**MAPPINGS.records, 20: _mapping(20, "ba-gone", "Gone", None)}
    monkeypatch.setattr(
        build, "fetch_coralnet_label_mappings", lambda: replace(MAPPINGS, records=records)
    )
    stage = tmp_path / "stage"
    args = build_args(stage, publish_fixture_taxonomy(scrape, repo))

    with pytest.raises(ValueError, match="ba-gone"):
        args.run(args, scrape)

    assert not (stage / DATASET_BUCKET / "datasets").exists()


IMAGE_102 = ScrapedImage(1, "102", "missing.jpg", _jpeg(4, 4), ((0, 1, 10),))
IMAGE_103 = ScrapedImage(1, "103", "broken.jpg", b"not an image" * 10, ((1, 0, 20),))


def test_an_image_missing_from_the_scrape_or_unreadable_is_dropped_and_counted(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    put_source(s3, 1, [IMAGE_101, IMAGE_102, IMAGE_103])
    del s3.objects[(SCRAPE, scrape_key(IMAGE_102))]

    version = run_build(s3, repo, tmp_path)

    assert version.images.column("image_id").to_pylist() == ["101"]
    assert set(version.points.column("image_id").to_pylist()) == {"101"}
    dropped = version.manifest.stats.dropped
    assert (dropped["source_missing"], dropped["image_unreadable_header"]) == (1, 1)


def _crc8(data: bytes) -> str:
    return base64.b64decode(crc64nvme(data)).hex()[:8]


def test_stored_identical_bytes_keep_the_key_uncopied_and_other_bytes_get_a_suffixed_copy(
    scrape: FakeS3, repo: Path, tmp_path: Path
) -> None:
    scrape.put(DATASET_BUCKET, "images/coralnet/s1/101.jpg", IMAGE_101.data)
    scrape.put(DATASET_BUCKET, "images/coralnet/s2/201.jpg", _jpeg(9, 9))

    version = run_build(scrape, repo, tmp_path)

    suffixed = f"s2/201~{_crc8(IMAGE_201.data)}.jpg"
    assert version.images.column("key").to_pylist() == ["s1/101.jpg", suffixed]
    assert version.copies == [copy_entry(IMAGE_201, suffixed)]


def test_source_ids_builds_only_the_named_source(s3: FakeS3, repo: Path, tmp_path: Path) -> None:
    for sid, image in ((1, IMAGE_101), (2, IMAGE_201), (3, IMAGE_301)):
        put_source(s3, sid, [image])

    version = run_build(s3, repo, tmp_path, source_ids="3")

    assert _groups(version) == {"s3"}
    assert version.manifest.taxonomy is not None
    assert version.manifest.etl.command == (
        f"segdata build coralnet --stage-dir {tmp_path / 'stage'} --source-ids 3 "
        f"--taxonomy-version {TAXONOMY_VERSION} "
        f"--taxonomy-manifest-sha256 {version.manifest.taxonomy.manifest_sha256}"
    )


def test_each_image_is_read_once_by_one_head_and_one_header_get(
    scrape: FakeS3, repo: Path, tmp_path: Path
) -> None:
    run_build(scrape, repo, tmp_path)

    reads = Counter(
        (op, key)
        for op, bucket, key, _ in scrape.calls
        if bucket == SCRAPE and "/images/" in key and op in ("head", "get")
    )
    keys = [scrape_key(IMAGE_101), scrape_key(IMAGE_201)]
    assert reads == Counter({(op, key): 1 for op in ("head", "get") for key in keys})


def _scrape_without_201(s3: FakeS3) -> FakeS3:
    """The two sources, with image 201 listed in its image_list but absent from the scrape."""
    put_source(s3, 1, [IMAGE_101])
    put_source(s3, 2, [IMAGE_201], objects=False)
    return s3


def test_an_image_absent_from_the_scrape_but_stored_is_kept_under_its_stored_key_uncopied(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    stored = _jpeg(7, 3)
    _scrape_without_201(s3).put(DATASET_BUCKET, "images/coralnet/s2/201~abcdef01.jpg", stored)

    version = run_build(s3, repo, tmp_path)

    (row,) = [r for r in version.images.to_pylist() if r["image_id"] == "201"]
    assert (row["key"], row["width"], row["height"]) == ("s2/201~abcdef01.jpg", 7, 3)
    assert (row["etag"], row["size"]) == (_md5(stored), len(stored))
    assert version.copies == [copy_entry(IMAGE_101)]
    assert version.manifest.stats.dropped["source_missing"] == 0


def test_a_stored_image_absent_from_the_scrape_is_read_once_by_one_head_and_one_header_get(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    store_key = "images/coralnet/s2/201.jpg"
    _scrape_without_201(s3).put(DATASET_BUCKET, store_key, IMAGE_201.data)

    run_build(s3, repo, tmp_path)

    reads = Counter(
        (op, key)
        for op, bucket, key, _ in s3.calls
        if (bucket, key) in s3.objects and key.endswith(".jpg") and op in ("head", "get")
    )
    keys = [scrape_key(IMAGE_101), store_key]
    assert reads == Counter({(op, key): 1 for op in ("head", "get") for key in keys})


def test_an_unpublished_taxonomy_pin_is_refused_before_the_scrape_is_read(
    scrape: FakeS3, repo: Path, tmp_path: Path
) -> None:
    args = build_args(tmp_path / "stage", "0" * 64)

    with pytest.raises(PublishRefused):
        args.run(args, scrape)

    assert not [call for call in scrape.calls if call[1] == SCRAPE]


def _override_of(
    image_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label_id: int = 20
) -> None:
    overrides = pd.DataFrame(
        {
            "image_id": [image_id],
            "row": pd.array([0], dtype="int16"),
            "col": pd.array([0], dtype="int16"),
            "coralnet_id": pd.array([label_id], dtype="int32"),
        }
    )
    monkeypatch.setattr(
        build, "OVERRIDES_PATH", _write_parquet(tmp_path / "overrides.parquet", overrides)
    )


def _image_reads(s3: FakeS3) -> list[tuple[str, str, str]]:
    """The HEAD and GET calls on image objects of any bucket."""
    return [
        (op, bucket, key)
        for op, bucket, key, _ in s3.calls
        if key.endswith(".jpg") and op in ("head", "get")
    ]


def test_an_override_of_an_image_held_only_under_a_suffixed_key_is_refused_before_any_probe(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _scrape_without_201(s3).put(
        DATASET_BUCKET, "images/coralnet/s2/201~abcdef01.jpg", IMAGE_201.data
    )
    _override_of("201", tmp_path, monkeypatch)
    args = build_args(tmp_path / "stage", publish_fixture_taxonomy(s3, repo))

    with pytest.raises(ValueError, match="201~abcdef01"):
        args.run(args, s3)

    assert _image_reads(s3) == []


def test_an_override_label_no_included_labelset_names_is_refused_before_any_probe(
    scrape: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _override_of("101", tmp_path, monkeypatch, label_id=99)
    args = build_args(tmp_path / "stage", publish_fixture_taxonomy(scrape, repo))

    with pytest.raises(ValueError, match=r"label_ids \[99\].*101"):
        args.run(args, scrape)

    assert _image_reads(scrape) == []


def test_an_override_of_a_scraped_image_whose_bytes_differ_from_the_store_is_refused(
    scrape: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scrape.put(DATASET_BUCKET, "images/coralnet/s2/201.jpg", _jpeg(9, 9))
    _override_of("201", tmp_path, monkeypatch)
    args = build_args(tmp_path / "stage", publish_fixture_taxonomy(scrape, repo))

    with pytest.raises(ValueError, match="bytes changed"):
        args.run(args, scrape)


def test_more_than_one_stored_key_for_an_absent_image_is_refused(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    _scrape_without_201(s3)
    s3.put(DATASET_BUCKET, "images/coralnet/s2/201.jpg", IMAGE_201.data)
    s3.put(DATASET_BUCKET, "images/coralnet/s2/201~abcdef01.jpg", IMAGE_201.data)
    args = build_args(tmp_path / "stage", publish_fixture_taxonomy(s3, repo))

    with pytest.raises(ValueError, match="more than one key"):
        args.run(args, s3)


@pytest.mark.parametrize(
    ("first", "second"),
    [("2026-12-02T00:00:00+00:00", COMPLETED), (COMPLETED, "2026-12-02T00:00:00+00:00")],
)
def test_the_source_revision_is_the_latest_completion_time(
    s3: FakeS3, repo: Path, tmp_path: Path, first: str, second: str
) -> None:
    put_source(s3, 1, [IMAGE_101], completed_at=first)
    put_source(s3, 2, [IMAGE_201], completed_at=second)

    version = run_build(s3, repo, tmp_path)

    assert version.manifest.source.revision == "2026-12-02T00:00:00+00:00"


def test_an_absent_image_its_marker_lists_as_skipped_is_counted_apart_from_missing(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    put_source(s3, 1, [IMAGE_101])
    put_source(s3, 2, [IMAGE_201], objects=False, skipped=(201,))

    version = run_build(s3, repo, tmp_path)

    dropped = version.manifest.stats.dropped
    assert (dropped["skipped_by_scraper"], dropped["source_missing"]) == (1, 0)


def test_a_source_excluded_without_a_known_exclusions_row_fails_the_build(
    scrape: FakeS3, repo: Path, tmp_path: Path
) -> None:
    del scrape.objects[(SCRAPE, f"{PREFIX}/s2/_complete.json")]
    args = build_args(tmp_path / "stage", publish_fixture_taxonomy(scrape, repo))

    with pytest.raises(RuntimeError, match="not listed in known_exclusions.csv"):
        args.run(args, scrape)


def test_a_build_with_no_annotation_rows_fails(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    put_source(s3, 1, [IMAGE_101])
    del s3.objects[(SCRAPE, f"{PREFIX}/s1/_complete.json")]
    monkeypatch.setattr(
        build, "load_known_exclusions", lambda: {1: KnownExclusion(1, "private", "r")}
    )
    args = build_args(tmp_path / "stage", publish_fixture_taxonomy(s3, repo))

    with pytest.raises(RuntimeError, match="no annotation rows"):
        args.run(args, s3)


def test_points_outside_their_image_and_images_left_with_none_are_dropped_and_counted(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    straddling = replace(IMAGE_101, points=((1, 2, 10), (50, 50, 10)))
    outside = ScrapedImage(1, "104", "oob.jpg", _jpeg(4, 4), ((9, 9, 10),))
    put_source(s3, 1, [straddling, outside])

    version = run_build(s3, repo, tmp_path)

    assert version.images.column("image_id").to_pylist() == ["101"]
    assert version.points.num_rows == 1
    dropped = version.manifest.stats.dropped
    assert (dropped["points_out_of_bounds"], dropped["all_points_out_of_bounds"]) == (2, 1)
