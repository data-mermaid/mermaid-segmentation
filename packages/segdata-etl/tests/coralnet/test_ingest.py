"""``segdata pool ingest coralnet``: one pool part per changed CoralNet source, and the label registry."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from pool.test_seed import labels_of, publish_pool
from pool.test_stage import REPO, SOURCE
from s3_fake import FakeS3, crc64nvme, md5_hex, quoted_etag

from segdata_etl import cli
from segdata_etl.datasets.coralnet import ingest
from segdata_etl.pool.index import pool_index
from segdata_etl.pool.stage import family_snapshot
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.git import GitState
from segdata_spec.pool import IngestPart, LabelRegistry
from segdata_spec.schema import IMAGES_SCHEMA
from segdata_spec.stage import stage_registry as spec_stage_registry

from .conftest import _make_jpeg_bytes

SRC = "src"
PREFIX = "coralnet-public-images"
GIT = GitState(sha="abcdef1234567", dirty=False, pushed=True)
JPEG = _make_jpeg_bytes(3000, 2000)
JPEG_12 = _make_jpeg_bytes(10, 10) + b"twelve"
COMPLETED = {1: "2026-12-01T10:00:00+00:00", 2: "2026-12-02T10:00:00+00:00"}


def _png(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height)).save(buf, format="PNG")
    return buf.getvalue()


PNG = _png(640, 480)


class RecordingS3(FakeS3):
    """The test FakeS3, recording every HEAD and GET key and every put.

    ``fail_on_head`` makes the HEAD of that source-image ordinal (1-based) raise, as a crash does.
    """

    def __init__(self, objects: dict[tuple[str, str], bytes] | None = None):
        super().__init__(objects=objects if objects is not None else {})
        self.heads: list[str] = []
        self.gets: list[str] = []
        self.fail_on_head: int | None = None

    def head_object(self, *, Bucket: str, Key: str, ChecksumMode: str | None = None) -> Any:
        if "/images/" in Key:
            self.heads.append(Key)
            if self.fail_on_head == len(self.heads):
                raise RuntimeError("interrupted")
        return super().head_object(Bucket=Bucket, Key=Key, ChecksumMode=ChecksumMode)

    def get_object(self, *, Bucket: str, Key: str, Range: str | None = None, **kw: Any) -> Any:
        self.gets.append(Key)
        return super().get_object(Bucket=Bucket, Key=Key, Range=Range, **kw)

    def list_objects_v2(self, *, MaxKeys: int | None = None, **kw: Any) -> dict[str, Any]:
        del MaxKeys
        return super().list_objects_v2(**kw)

    def image_heads(self) -> list[str]:
        return sorted(self.heads)

    def image_gets(self) -> list[str]:
        return sorted(key for key in self.gets if "/images/" in key)


def _key(sid: int, image_id: str, ext: str = "jpg") -> str:
    return f"{PREFIX}/s{sid}/images/{image_id}.{ext}"


_FIXTURE_OBJECTS = {(1, "10"): JPEG, (2, "20"): PNG, (1, "12"): JPEG_12}


def _images(rows: list[tuple[int, str, str, int | None, int | None]]) -> pd.DataFrame:
    """Build rows as the build scan records them: ``file_size`` is the fixture object's length."""
    frame = pd.DataFrame(
        [
            {
                "source_id": sid,
                "image_id": image_id,
                "s3_key": _key(sid, image_id),
                "width": width,
                "height": height,
                "file_size": len(_FIXTURE_OBJECTS[sid, image_id]) if width is not None else None,
                "header_status": status,
            }
            for sid, image_id, status, width, height in rows
        ]
    )
    frame["file_size"] = frame["file_size"].astype("Int64")
    return frame


def _annotations(rows: list[tuple[int, str, int, int, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source_id": sid,
                "image_id": image_id,
                "row": row,
                "col": col,
                "coralnet_id": label,
                "status": "Confirmed",
            }
            for sid, image_id, row, col, label in rows
        ]
    )


ID2NAME = {"100": "Acropora", "200": "Sand", "300": "Unused", "2474": math.nan}
_IMAGE_ROWS: list[tuple[int, str, str, int | None, int | None]] = [
    (1, "10", "ok", 3000, 2000),
    (2, "20", "pil_fallback", 640, 480),
    (2, "21", "not_found", None, None),
    (1, "12", "ok", 10, 10),
]
_ANNOTATION_ROWS = [
    (1, "10", 5, 7, 100),
    (1, "10", 8, 9, 100),
    (1, "10", 1500, 2900, 200),
    (2, "20", 1, 2, 200),
    (2, "21", 3, 4, 100),
]


def _fixture_build(*, annotate_12: bool = False) -> ingest.BuildTables:
    """Source 1 holds 10 (annotated) and 12 (unannotated unless ``annotate_12``); source 2 holds 20
    and the headerless 21."""
    extra = [(1, "12", 4, 4, 100)] if annotate_12 else []
    return ingest.BuildTables(
        annotations=_annotations([*_ANNOTATION_ROWS, *extra]),
        images=_images(_IMAGE_ROWS),
        id2name=ID2NAME,
    )


def _image_list(rows: list[tuple[str, str]]) -> bytes:
    lines = ["Name,Image Page", *(f"{name},/image/{image_id}/view/" for name, image_id in rows)]
    return ("\n".join(lines) + "\n").encode()


@pytest.fixture
def source() -> RecordingS3:
    s3 = RecordingS3()
    s3.put(SRC, _key(1, "10"), JPEG)
    s3.put(SRC, _key(2, "20"), PNG)
    s3.put(SRC, _key(1, "12"), JPEG_12)
    s3.put(SRC, f"{PREFIX}/s1/image_list.csv", _image_list([("a.jpg - Confirmed", "10")]))
    s3.put(
        SRC,
        f"{PREFIX}/s2/image_list.csv",
        _image_list([("b.png - Unconfirmed", "20"), ("c.jpg", "21")]),
    )
    for sid, completed in COMPLETED.items():
        s3.put(
            SRC, f"{PREFIX}/s{sid}/_complete.json", json.dumps({"completed_at": completed}).encode()
        )
    return s3


def _source(
    source: FakeS3,
    checkpoint_dir: Path,
    source_id: int,
    *,
    build: ingest.BuildTables | None = None,
    pool: pa.Table | None = None,
) -> ingest._SourcePart:
    keys = frozenset() if pool is None else frozenset(pool.column("key").to_pylist())
    return ingest._ingest_source(
        source,
        build or _fixture_build(),
        source_id,
        pool=pool_index(IMAGES_SCHEMA.empty_table() if pool is None else pool, keys),
        source_bucket=SRC,
        prefix=PREFIX,
        workers=1,
        checkpoint=checkpoint_dir / "checkpoint.parquet",
        skipped=frozenset(),
    )


def _crc8(data: bytes) -> str:
    return base64.b64decode(crc64nvme(data)).hex()[:8]


# --- one source's part --------------------------------------------------------------------------


def test_images_keep_annotated_images_with_dimensions(source: RecordingS3, tmp_path: Path) -> None:
    s1 = _source(source, tmp_path, 1)
    s2 = _source(source, tmp_path, 2)

    images = [*s1.images.to_pylist(), *s2.images.to_pylist()]
    assert [
        {k: row[k] for k in ("image_id", "group", "key", "media_type", "width", "height")}
        for row in images
    ] == [
        {
            "image_id": "10",
            "group": "s1",
            "key": "s1/10.jpg",
            "media_type": "image/jpeg",
            "width": 3000,
            "height": 2000,
        },
        {
            "image_id": "20",
            "group": "s2",
            "key": "s2/20.png",
            "media_type": "image/png",
            "width": 640,
            "height": 480,
        },
    ]
    assert [row["source_fingerprint"] for row in images] == [md5_hex(JPEG), md5_hex(PNG)]
    assert [(row["etag"], row["size"], row["crc64nvme"]) for row in images] == [
        (md5_hex(JPEG), len(JPEG), crc64nvme(JPEG)),
        (md5_hex(PNG), len(PNG), crc64nvme(PNG)),
    ]
    assert [row["source_name"] for row in images] == ["a.jpg", "b.png"]
    assert images[0]["attrs"] == (
        '{"source_id": 1, "source_key": "coralnet-public-images/s1/images/10.jpg"}'
    )
    assert all(row["mask_key"] is None for row in images)
    assert (s1.dropped["no_annotations"], s2.dropped["no_dimensions"]) == (1, 1)


def test_a_multipart_original_is_read_whole_for_its_single_part_copy_values(
    source: RecordingS3, tmp_path: Path
) -> None:
    source.multipart.add((SRC, _key(1, "10")))

    row = _source(source, tmp_path, 1).images.to_pylist()[0]

    assert (row["etag"], row["crc64nvme"], row["source_fingerprint"]) == (
        md5_hex(JPEG),
        crc64nvme(JPEG),
        f"{md5_hex(JPEG)}-2",
    )
    assert _key(1, "10") in source.full_reads


def test_points_keep_original_row_col_of_kept_images(source: RecordingS3, tmp_path: Path) -> None:
    part = _source(source, tmp_path, 1)

    assert part.points.to_pylist() == [
        {"image_id": "10", "row": 5, "col": 7, "label_id": 100, "annotator": "default"},
        {"image_id": "10", "row": 8, "col": 9, "label_id": 100, "annotator": "default"},
        {"image_id": "10", "row": 1500, "col": 2900, "label_id": 200, "annotator": "default"},
    ]


def test_labels_hold_every_id2name_id_and_name_none_for_2474() -> None:
    id2name = json.loads('{"2474": NaN, "300": "Unused", "100": "Acropora"}')

    assert ingest.labels_table(id2name).to_pylist() == [
        {
            "label_id": label_id,
            "name": name,
            "mermaid_benthic_attribute_id": None,
            "mermaid_benthic_attribute": None,
            "mermaid_growth_form": None,
            "mapping_source": "identity",
        }
        for label_id, name in ((100, "Acropora"), (300, "Unused"), (2474, "None"))
    ]


def test_annotations_without_an_image_row_are_counted_and_dropped(
    source: RecordingS3, tmp_path: Path
) -> None:
    build = _fixture_build()
    build = ingest.BuildTables(
        annotations=pd.concat([build.annotations, _annotations([(1, "99", 0, 0, 100)])]),
        images=build.images,
        id2name=ID2NAME,
    )

    part = _source(source, tmp_path, 1, build=build)

    assert "99" not in part.points.column("image_id").to_pylist()
    assert part.dropped["annotations_without_image"] == 1


NO_SOF_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64


def _scanned_as_pil_fallback(build: ingest.BuildTables, image_id: str, data: bytes) -> None:
    """Record the build scan of ``image_id`` as ``pil_fallback`` over ``data``, the size it holds now."""
    scanned = build.images["image_id"] == image_id
    build.images.loc[scanned, "header_status"] = "pil_fallback"
    build.images.loc[scanned, "file_size"] = len(data)


def test_a_pil_fallback_jpeg_without_a_sof_is_kept_with_the_build_runs_dimensions(
    source: RecordingS3, tmp_path: Path
) -> None:
    build = _fixture_build()
    _scanned_as_pil_fallback(build, "10", NO_SOF_JPEG)
    source.put(SRC, _key(1, "10"), NO_SOF_JPEG)

    row = _source(source, tmp_path, 1, build=build).images.to_pylist()[0]

    assert (row["image_id"], row["media_type"], row["width"], row["height"]) == (
        "10",
        "image/jpeg",
        3000,
        2000,
    )
    assert (row["etag"], row["size"]) == (md5_hex(NO_SOF_JPEG), len(NO_SOF_JPEG))


@pytest.mark.parametrize("fault", ["multipart", "no_crc"])
def test_a_whole_read_pil_fallback_jpeg_without_a_sof_is_kept_with_facts_from_its_bytes(
    source: RecordingS3, tmp_path: Path, fault: str
) -> None:
    build = _fixture_build()
    _scanned_as_pil_fallback(build, "10", NO_SOF_JPEG)
    source.put(SRC, _key(1, "10"), NO_SOF_JPEG)
    getattr(source, fault).add((SRC, _key(1, "10")))

    part = _source(source, tmp_path, 1, build=build)

    row = part.images.to_pylist()[0]
    assert (row["image_id"], row["width"], row["height"]) == ("10", 3000, 2000)
    assert (row["etag"], row["size"], row["crc64nvme"]) == (
        md5_hex(NO_SOF_JPEG),
        len(NO_SOF_JPEG),
        crc64nvme(NO_SOF_JPEG),
    )
    assert _key(1, "10") in source.full_reads


def test_a_missing_image_list_raises(source: RecordingS3, tmp_path: Path) -> None:
    del source.objects[(SRC, f"{PREFIX}/s2/image_list.csv")]

    with pytest.raises(RuntimeError, match="image_list.csv is missing"):
        _source(source, tmp_path, 2)


def test_an_image_absent_from_its_image_list_keeps_a_null_name_and_is_counted(
    source: RecordingS3, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source.put(SRC, f"{PREFIX}/s2/image_list.csv", _image_list([("c.jpg", "21")]))

    with caplog.at_level("WARNING", logger=ingest.__name__):
        part = _source(source, tmp_path, 2)

    assert part.images.column("source_name").to_pylist() == [None]
    assert part.dropped["source_name_missing"] == 1
    assert any("['20']" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")


def test_an_original_neither_jpeg_nor_png_drops_the_image_and_its_points(
    source: RecordingS3, tmp_path: Path
) -> None:
    build = _fixture_build(annotate_12=True)
    _scanned_as_pil_fallback(build, "10", b"GIF89a\x01\x00")
    source.put(SRC, _key(1, "10"), b"GIF89a\x01\x00")

    part = _source(source, tmp_path, 1, build=build)

    assert part.images.column("image_id").to_pylist() == ["12"]
    assert set(part.points.column("image_id").to_pylist()) == {"12"}
    assert part.dropped["unsupported_format"] == 1


def test_an_ok_header_status_is_taken_as_jpeg_without_a_sniff(
    source: RecordingS3, tmp_path: Path
) -> None:
    _source(source, tmp_path, 1)

    assert source.image_gets() == []


def test_an_interrupted_probe_resumes_from_its_checkpoint(
    source: RecordingS3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest, "_CHECKPOINT_BATCH", 1)
    monkeypatch.setattr(ingest, "_CHECKPOINT_EVERY", 1)
    build = _fixture_build(annotate_12=True)
    uninterrupted = _source(RecordingS3(dict(source.objects)), tmp_path / "clean", 1, build=build)
    source.fail_on_head = 2

    with pytest.raises(RuntimeError, match="interrupted"):
        _source(source, tmp_path, 1, build=build)
    source.fail_on_head = None
    source.heads.clear()
    rerun = _source(source, tmp_path, 1, build=build)

    assert source.image_heads() == [_key(1, "12")]
    assert rerun.images.to_pylist() == uninterrupted.images.to_pylist()


def test_a_checkpointed_row_whose_source_changed_is_probed_again(
    source: RecordingS3, tmp_path: Path
) -> None:
    _source(source, tmp_path, 1)
    changed = _make_jpeg_bytes(3000, 2000) + b"changed"
    source.put(SRC, _key(1, "10"), changed)
    source.heads.clear()

    part = _source(source, tmp_path, 1)

    assert source.image_heads() == [_key(1, "10")]
    row = part.images.to_pylist()[0]
    assert (row["etag"], row["crc64nvme"]) == (md5_hex(changed), crc64nvme(changed))


@pytest.mark.parametrize("listed_prefix", [PREFIX, f"/{PREFIX}/"])
def test_source_listings_follow_continuation_tokens_across_pages(listed_prefix: str) -> None:
    s3 = FakeS3(page_size=2)
    source_keys = [_key(1, str(n)) for n in range(5)]
    for key in source_keys:
        s3.put(SRC, key, PNG)
    s3.put(SRC, f"{PREFIX}/s1/image_list.csv", _image_list([("a.jpg", "0")]))

    etags = ingest._read_source(s3, ingest._string_csv_reader(s3), SRC, listed_prefix, 1)[0]

    assert etags == dict.fromkeys(source_keys, quoted_etag(PNG))


def test_image_list_names_parse_as_exact_strings(source: RecordingS3) -> None:
    source.put(
        SRC,
        f"{PREFIX}/s9/image_list.csv",
        (
            b"Name,Image Page\n"
            b'"a, b.jpg - Confirmed",/image/1/view/\n'
            b"NaN,/image/2/view/\n"
            b"None,/image/3/view/\n"
            b"0012.jpg,/image/4/view/\n"
            b"  padded.jpg  ,/image/5/view/\n"
            b"NA - Unconfirmed,/image/6/view/\n"
        ),
    )
    image_list = ingest._string_csv_reader(source)(SRC, f"{PREFIX}/s9/image_list.csv")
    assert image_list is not None

    names = ingest._source_names(image_list, 9)

    assert dict(zip(names["image_id"], names["source_name"], strict=True)) == {
        "1": "a, b.jpg",
        "2": "NaN",
        "3": "None",
        "4": "0012.jpg",
        "5": "  padded.jpg  ",
        "6": "NA",
    }


def test_trailing_commas_on_every_row_do_not_shift_the_names_into_the_index(
    source: RecordingS3,
) -> None:
    source.put(
        SRC,
        f"{PREFIX}/s8/image_list.csv",
        b"Name,Image Page\nx.jpg,/image/1/view/,\ny.jpg,/image/2/view/,\n",
    )
    image_list = ingest._string_csv_reader(source)(SRC, f"{PREFIX}/s8/image_list.csv")
    assert image_list is not None

    names = ingest._source_names(image_list, 8)

    assert dict(zip(names["image_id"], names["source_name"], strict=True)) == {
        "1": "x.jpg",
        "2": "y.jpg",
    }


def test_an_unparseable_image_page_in_the_image_list_raises() -> None:
    image_list = pd.DataFrame(
        {"Name": ["x.jpg", "y.jpg"], "Image Page": ["/image/1/view/", "oops"]}
    )

    with pytest.raises(ValueError, match="source 7: image_list has unparseable Image Page.*oops"):
        ingest._source_names(image_list, 7)


# --- classification against the pool -----------------------------------------------------------


def _with_fingerprint(images: pa.Table, fingerprint: str) -> pa.Table:
    column = images.schema.get_field_index("source_fingerprint")
    return images.set_column(
        column, "source_fingerprint", pa.array([fingerprint] * images.num_rows)
    )


@pytest.mark.parametrize("quoted", [False, True], ids=["bare", "quoted"])
def test_a_pool_row_matching_the_scrape_etag_is_reused_without_any_request(
    source: RecordingS3, tmp_path: Path, quoted: bool
) -> None:
    pool = _source(source, tmp_path / "first", 1).images
    fingerprint = f'"{md5_hex(JPEG)}"' if quoted else md5_hex(JPEG)
    pool = _with_fingerprint(pool, fingerprint)
    source.calls.clear()

    part = _source(source, tmp_path / "second", 1, pool=pool)

    assert part.images.to_pylist() == pool.to_pylist()
    assert part.copies == []
    touched = [key for op, _, key, _ in source.calls if op in ("head", "get")]
    assert _key(1, "10") not in touched


def test_a_pool_only_image_is_reused_with_the_pool_rows_size_and_no_probe(
    source: RecordingS3, tmp_path: Path
) -> None:
    pool = _source(source, tmp_path / "first", 1).images
    del source.objects[(SRC, _key(1, "10"))]
    build = _fixture_build()
    gone = build.images["image_id"] == "10"
    build.images.loc[gone, ["header_status", "width", "height"]] = ["not_found", None, None]
    source.heads.clear()

    part = _source(source, tmp_path / "second", 1, build=build, pool=pool)

    row = part.images.to_pylist()[0]
    assert (row["image_id"], row["width"], row["height"]) == ("10", 3000, 2000)
    assert len(part.points) == 3
    assert source.image_heads() == []
    assert "no_dimensions" not in {k for k, v in part.dropped.items() if v}


@pytest.mark.parametrize("status", ["not_found", "s3_error", "worker_exception"])
def test_an_unscanned_image_the_pool_holds_keeps_the_pool_rows_size(
    source: RecordingS3, tmp_path: Path, status: str
) -> None:
    pool = _source(source, tmp_path / "first", 1).images
    build = _fixture_build()
    failed = build.images["image_id"] == "10"
    build.images.loc[failed, ["header_status", "width", "height"]] = [status, None, None]

    part = _source(source, tmp_path / "second", 1, build=build, pool=pool)

    assert part.images.to_pylist() == pool.to_pylist()
    assert part.dropped["no_dimensions"] == 0


def _mark_failed(build: ingest.BuildTables, image_id: str, status: str) -> ingest.BuildTables:
    failed = build.images["image_id"] == image_id
    build.images.loc[failed, ["header_status", "width", "height"]] = [status, None, None]
    return build


def test_a_replaced_unscanned_image_the_pool_holds_takes_the_size_of_its_new_bytes(
    source: RecordingS3, tmp_path: Path
) -> None:
    pool = _source(source, tmp_path / "first", 1).images
    replaced = _make_jpeg_bytes(800, 600)
    source.put(SRC, _key(1, "10"), replaced)
    build = _mark_failed(_fixture_build(), "10", "s3_error")

    part = _source(source, tmp_path / "second", 1, build=build, pool=pool)

    row = part.images.to_pylist()[0]
    assert (row["key"], row["width"], row["height"]) == (f"s1/10~{_crc8(replaced)}.jpg", 800, 600)


def test_a_replaced_scanned_image_takes_the_size_of_its_new_bytes_not_the_builds(
    source: RecordingS3, tmp_path: Path
) -> None:
    pool = _source(source, tmp_path / "first", 1).images
    source.put(SRC, _key(1, "10"), _make_jpeg_bytes(800, 600, padding=16))

    part = _source(source, tmp_path / "second", 1, build=_fixture_build(), pool=pool)

    row = part.images.to_pylist()[0]
    assert (row["width"], row["height"]) == (800, 600)
    assert part.points.select(["row", "col"]).to_pylist() == [
        {"row": 5, "col": 7},
        {"row": 8, "col": 9},
    ]
    assert part.dropped["points_out_of_bounds"] == 1


def test_a_replaced_unscanned_image_with_an_unreadable_header_is_dropped_as_no_dimensions(
    source: RecordingS3, tmp_path: Path
) -> None:
    pool = _source(source, tmp_path / "first", 1).images
    source.put(SRC, _key(1, "10"), NO_SOF_JPEG)
    build = _mark_failed(_fixture_build(), "10", "s3_error")

    part = _source(source, tmp_path / "second", 1, build=build, pool=pool)

    assert part.images.num_rows == 0
    assert part.dropped["no_dimensions"] == 1


def test_a_corrupt_image_the_pool_holds_is_dropped_as_no_dimensions(
    source: RecordingS3, tmp_path: Path
) -> None:
    pool = _source(source, tmp_path / "first", 1).images
    build = _fixture_build()
    corrupt = build.images["image_id"] == "10"
    build.images.loc[corrupt, ["header_status", "width", "height"]] = ["corrupt", None, None]

    part = _source(source, tmp_path / "second", 1, build=build, pool=pool)

    assert part.images.num_rows == 0
    assert part.dropped["no_dimensions"] == 1


def test_a_changed_etag_over_the_same_bytes_keeps_the_key_and_updates_the_fingerprint(
    source: RecordingS3, tmp_path: Path
) -> None:
    pool = _source(source, tmp_path / "first", 1).images
    source.multipart.add((SRC, _key(1, "10")))

    part = _source(source, tmp_path / "second", 1, pool=pool)

    row = part.images.to_pylist()[0]
    assert (row["key"], row["source_fingerprint"]) == ("s1/10.jpg", f"{md5_hex(JPEG)}-2")
    assert part.copies == []


def test_changed_bytes_get_a_crc_suffixed_key_and_a_copy(
    source: RecordingS3, tmp_path: Path
) -> None:
    pool = _source(source, tmp_path / "first", 1).images
    changed = JPEG[:-3] + bytes([JPEG[-3] ^ 0xFF]) + JPEG[-2:]
    source.put(SRC, _key(1, "10"), changed)

    part = _source(source, tmp_path / "second", 1, pool=pool)

    assert len(changed) == len(JPEG)

    key = f"s1/10~{_crc8(changed)}.jpg"
    assert part.images.column("key").to_pylist() == [key]
    assert [entry["dst_key"] for entry in part.copies] == [f"images/coralnet/{key}"]


def test_an_image_back_with_its_stored_bytes_after_a_drop_keeps_its_key_and_needs_no_copy(
    source: RecordingS3, tmp_path: Path
) -> None:
    source.put(DATASET_BUCKET, "images/coralnet/s1/12.jpg", JPEG_12)
    pool = _source(source, tmp_path / "first", 1).images

    part = _source(
        source, tmp_path / "second", 1, build=_fixture_build(annotate_12=True), pool=pool
    )

    assert part.images.column("key").to_pylist() == ["s1/10.jpg", "s1/12.jpg"]
    assert part.copies == []


def test_an_image_back_with_new_bytes_after_a_drop_gets_a_crc_suffixed_key_and_a_copy(
    source: RecordingS3, tmp_path: Path
) -> None:
    source.put(DATASET_BUCKET, "images/coralnet/s1/12.jpg", JPEG_12)
    pool = _source(source, tmp_path / "first", 1).images
    back = JPEG_12[:-1] + bytes([JPEG_12[-1] ^ 0xFF])
    source.put(SRC, _key(1, "12"), back)

    part = _source(
        source, tmp_path / "second", 1, build=_fixture_build(annotate_12=True), pool=pool
    )

    key = f"s1/12~{_crc8(back)}.jpg"
    assert part.images.column("key").to_pylist() == ["s1/10.jpg", key]
    assert [entry["dst_key"] for entry in part.copies] == [f"images/coralnet/{key}"]


def test_an_image_the_store_holds_but_no_part_describes_is_dropped_as_pooled_unindexed(
    source: RecordingS3, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source.put(DATASET_BUCKET, "images/coralnet/s1/12.jpg", JPEG_12)
    del source.objects[(SRC, _key(1, "12"))]
    build = _mark_failed(_fixture_build(annotate_12=True), "12", "not_found")

    with caplog.at_level("WARNING", logger=ingest.__name__):
        part = _source(source, tmp_path, 1, build=build)

    assert part.images.column("image_id").to_pylist() == ["10"]
    assert (part.dropped["pooled_unindexed"], part.dropped["no_dimensions"]) == (1, 0)
    assert any("rerun promote" in r.getMessage() for r in caplog.records)


def test_points_outside_a_reused_pool_row_are_dropped_and_counted_and_the_image_kept(
    source: RecordingS3, tmp_path: Path
) -> None:
    pool = _source(source, tmp_path / "first", 1).images
    build = _fixture_build()
    build = ingest.BuildTables(
        annotations=pd.concat([build.annotations, _annotations([(1, "10", 2000, 7, 100)])]),
        images=build.images,
        id2name=ID2NAME,
    )

    part = _source(source, tmp_path / "second", 1, build=build, pool=pool)

    assert part.images.column("image_id").to_pylist() == ["10"]
    assert part.points.select(["row", "col"]).to_pylist() == [
        {"row": 5, "col": 7},
        {"row": 8, "col": 9},
        {"row": 1500, "col": 2900},
    ]
    assert part.dropped["points_out_of_bounds"] == 1


def test_points_outside_a_probed_images_header_size_are_dropped_and_counted_and_the_image_kept(
    source: RecordingS3, tmp_path: Path
) -> None:
    source.put(SRC, _key(1, "12"), _make_jpeg_bytes(100, 50))
    build = _fixture_build(annotate_12=True)
    build = ingest.BuildTables(
        annotations=pd.concat([build.annotations, _annotations([(1, "12", 60, 4, 100)])]),
        images=build.images,
        id2name=ID2NAME,
    )

    part = _source(source, tmp_path, 1, build=build)

    assert part.images.column("image_id").to_pylist() == ["10", "12"]
    assert [(p["row"], p["col"]) for p in part.points.to_pylist() if p["image_id"] == "12"] == [
        (4, 4)
    ]
    assert part.dropped["points_out_of_bounds"] == 1


def test_an_image_whose_every_point_is_outside_its_size_is_dropped_and_not_copied(
    source: RecordingS3, tmp_path: Path
) -> None:
    build = _fixture_build()
    build = ingest.BuildTables(
        annotations=pd.concat([build.annotations, _annotations([(1, "12", 60, 4, 100)])]),
        images=build.images,
        id2name=ID2NAME,
    )

    part = _source(source, tmp_path, 1, build=build)

    assert part.images.column("image_id").to_pylist() == ["10"]
    assert "12" not in part.points.column("image_id").to_pylist()
    assert not [c for c in part.copies if c["dst_key"].endswith("/12.jpg")]
    assert (part.dropped["points_out_of_bounds"], part.dropped["all_points_out_of_bounds"]) == (
        1,
        1,
    )


def test_a_reused_pool_row_whose_build_size_differs_is_dropped_as_size_changed(
    source: RecordingS3, tmp_path: Path
) -> None:
    pool = _source(source, tmp_path / "first", 1).images
    build = _fixture_build()
    build.images.loc[build.images["image_id"] == "10", "width"] = 3001

    part = _source(source, tmp_path / "second", 1, build=build, pool=pool)

    assert (part.images.num_rows, part.points.num_rows) == (0, 0)
    assert part.dropped["size_changed"] == 1


@pytest.mark.parametrize(
    ("previous", "id2name", "expected"),
    [
        ({1: "a"}, {"1": "a", "9": "x"}, [(1, "a"), (9, "x")]),
        ({1: "a"}, {"1": "b"}, [(1, "b")]),
        ({1: "a", 5: "c"}, {"5": "c"}, [(1, "a"), (5, "c")]),
        (None, {"9": "x", "1": "a"}, [(1, "a"), (9, "x")]),
    ],
    ids=["new_id_appended", "renamed_in_place", "absent_id_stays", "first_ingest"],
)
def test_the_registry_extends_the_previous_one_with_the_builds_names(
    previous: dict[int, str] | None, id2name: dict[str, str], expected: list[tuple[int, str]]
) -> None:
    prev = None if previous is None else labels_of(previous)

    merged = ingest._merge_registry(prev, id2name)

    assert [(row["label_id"], row["name"]) for row in merged.to_pylist()] == expected
    assert set(merged.column("mapping_source").to_pylist()) == {"identity"}


def test_a_new_id_between_earlier_ids_joins_the_registry_in_id_order(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    spec_stage_registry(
        stage,
        bucket=DATASET_BUCKET,
        family="coralnet",
        labels=labels_of({1: "a", 5: "c"}),
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        created_at=datetime.now(UTC),
        repo=REPO,
    )

    labels = ingest._merge_registry(
        family_snapshot(FakeS3(), stage, tmp_path / "cache", "coralnet").previous_labels,
        {"3": "b", "5": "c"},
    )

    assert [(row["label_id"], row["name"]) for row in labels.to_pylist()] == [
        (1, "a"),
        (3, "b"),
        (5, "c"),
    ]


# --- the staging command ------------------------------------------------------------------------


def _put_build(source: FakeS3, run: str, build: ingest.BuildTables | None = None) -> None:
    build = build or _fixture_build()
    base = f"etl-outputs/coralnet/{run}/coralnet_"
    for kind, frame in (("annotations", build.annotations), ("images", build.images)):
        source.put(SRC, f"{base}{kind}_{run}.parquet", frame.to_parquet(index=False))
    source.put(SRC, f"{base}id2name_{run}.json", b'{"100": "Acropora", "200": "Sand"}')


@pytest.fixture
def staging(source: RecordingS3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RecordingS3:
    """Point the command at ``source`` with a clean, pushed repo holding ``uv.lock``."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "uv.lock").write_text("lock")
    monkeypatch.setenv("MERMAID_CORALNET_BUCKET", SRC)
    monkeypatch.delenv("MERMAID_CORALNET_PREFIX", raising=False)
    monkeypatch.setattr(cli, "make_s3_client", lambda **_kw: source)
    monkeypatch.setitem(sys.modules, "ibis", None)
    monkeypatch.setitem(sys.modules, "duckdb", None)
    monkeypatch.setattr("segdata_spec.git.find_repo_root", lambda _start: repo)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: GIT)
    _put_build(source, "run1")
    return source


def _ingest(tmp_path: Path, *extra: str) -> int:
    argv = ["pool", "ingest", "coralnet", "--stage-dir", str(tmp_path / "stage")]
    argv += ["--cache-dir", str(tmp_path / "cache"), "--build-run", "run1", "--workers", "1"]
    return cli.main([*argv, *extra])


def _group_dirs(tmp_path: Path, group: str) -> list[Path]:
    root = tmp_path / "stage" / DATASET_BUCKET / "pool" / "coralnet" / group
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def _only_part(tmp_path: Path, group: str) -> Path:
    (part_dir,) = _group_dirs(tmp_path, group)
    return part_dir


def _part_json(part_dir: Path) -> IngestPart:
    return IngestPart.model_validate_json((part_dir / "ingest.json").read_bytes())


def test_a_new_source_stages_one_part_with_its_copies_and_writes_nothing_to_s3(
    staging: RecordingS3, tmp_path: Path
) -> None:
    before = dict(staging.objects)

    assert _ingest(tmp_path) == 0

    s1 = _only_part(tmp_path, "s1")
    assert pq.read_table(s1 / "images.parquet").column("image_id").to_pylist() == ["10"]
    assert pq.read_table(s1 / "points.parquet").num_rows == 3
    part = _part_json(s1)
    assert (part.source.type, part.source.uri, part.source.revision) == (
        "coralnet-scrape",
        f"s3://{SRC}/{PREFIX}/",
        COMPLETED[1],
    )
    copies = [json.loads(line) for line in (s1 / "copies.jsonl").read_text().splitlines()]
    assert copies == [
        {
            "src_bucket": SRC,
            "src_key": _key(1, "10"),
            "src_etag": md5_hex(JPEG),
            "dst_bucket": DATASET_BUCKET,
            "dst_key": "images/coralnet/s1/10.jpg",
            "etag": md5_hex(JPEG),
            "size": len(JPEG),
            "crc64nvme": crc64nvme(JPEG),
        }
    ]
    s2_copies = (_only_part(tmp_path, "s2") / "copies.jsonl").read_text().splitlines()
    assert [json.loads(line)["dst_key"] for line in s2_copies] == ["images/coralnet/s2/20.png"]
    assert staging.copy_calls == [] and staging.puts == []
    assert staging.objects == before


def test_a_run_loads_the_family_snapshot_once(
    staging: RecordingS3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loads: list[str] = []

    def counted(*args: Any) -> Any:
        loads.append(args[-1])
        return family_snapshot(*args)

    monkeypatch.setattr(ingest, "family_snapshot", counted)

    assert _ingest(tmp_path) == 0

    assert loads == ["coralnet"]


def test_the_label_registry_holds_the_builds_labels(staging: RecordingS3, tmp_path: Path) -> None:
    assert _ingest(tmp_path) == 0

    (registry_dir,) = _group_dirs(tmp_path, "_labels")
    LabelRegistry.model_validate_json((registry_dir / "ingest.json").read_bytes())
    labels = pq.read_table(registry_dir / "labels.parquet").to_pylist()
    assert [(row["label_id"], row["name"]) for row in labels] == [(100, "Acropora"), (200, "Sand")]


def test_an_unchanged_source_stages_no_new_part(staging: RecordingS3, tmp_path: Path) -> None:
    assert _ingest(tmp_path) == 0
    publish_pool(staging, tmp_path / "stage")
    first = {group: _group_dirs(tmp_path, group) for group in ("s1", "s2", "_labels")}

    assert _ingest(tmp_path) == 0

    assert {group: _group_dirs(tmp_path, group) for group in first} == first


def test_a_rerun_rewrites_the_copy_plan_of_a_staged_part(
    staging: RecordingS3, tmp_path: Path
) -> None:
    assert _ingest(tmp_path) == 0
    copies = _only_part(tmp_path, "s1") / "copies.jsonl"
    written = copies.read_text()
    copies.unlink()

    assert _ingest(tmp_path) == 0

    assert copies.read_text() == written


class _Clock:
    """Sets the day the stage writers read as now."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.day = datetime(2026, 12, 1, 9, tzinfo=UTC)
        clock = self

        class _Now(datetime):
            @classmethod
            def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
                return clock.day

        monkeypatch.setattr("segdata_spec.stage.datetime", _Now)
        monkeypatch.setattr("segdata_etl.pool.stage.datetime", _Now)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    return _Clock(monkeypatch)


def _ingest_and_publish(staging: RecordingS3, tmp_path: Path, build: ingest.BuildTables) -> None:
    _put_build(staging, "run1", build)
    assert _ingest(tmp_path) == 0
    publish_pool(staging, tmp_path / "stage")


def test_changed_original_bytes_stage_a_new_part_with_a_crc_suffixed_copy(
    staging: RecordingS3, tmp_path: Path, clock: _Clock
) -> None:
    _ingest_and_publish(staging, tmp_path, _fixture_build())
    changed = JPEG[:-3] + bytes([JPEG[-3] ^ 0xFF]) + JPEG[-2:]
    staging.put(SRC, _key(1, "10"), changed)
    clock.day = datetime(2026, 12, 2, 9, tzinfo=UTC)

    assert _ingest(tmp_path) == 0

    _, second = sorted(_group_dirs(tmp_path, "s1"), key=lambda d: _part_json(d).created_at)
    copies = [json.loads(line) for line in (second / "copies.jsonl").read_text().splitlines()]
    assert [entry["dst_key"] for entry in copies] == [f"images/coralnet/s1/10~{_crc8(changed)}.jpg"]


def test_an_original_deleted_after_publish_stages_no_new_part_and_no_head(
    staging: RecordingS3, tmp_path: Path, clock: _Clock
) -> None:
    _ingest_and_publish(staging, tmp_path, _fixture_build())
    del staging.objects[(SRC, _key(1, "10"))]
    staging.heads.clear()
    clock.day = datetime(2026, 12, 2, 9, tzinfo=UTC)

    assert _ingest(tmp_path) == 0

    assert len(_group_dirs(tmp_path, "s1")) == 1
    assert staging.image_heads() == []


def test_an_image_only_an_older_part_holds_is_reused_from_that_part(
    staging: RecordingS3, tmp_path: Path, clock: _Clock
) -> None:
    _ingest_and_publish(staging, tmp_path, _fixture_build(annotate_12=True))
    clock.day = datetime(2026, 12, 2, 9, tzinfo=UTC)
    _ingest_and_publish(staging, tmp_path, _fixture_build())
    del staging.objects[(SRC, _key(1, "12"))]
    clock.day = datetime(2026, 12, 3, 9, tzinfo=UTC)

    _put_build(staging, "run1", _mark_failed(_fixture_build(annotate_12=True), "12", "not_found"))

    assert _ingest(tmp_path) == 0

    newest = max(_group_dirs(tmp_path, "s1"), key=lambda d: _part_json(d).created_at)
    rows = pq.read_table(newest / "images.parquet").to_pylist()
    assert [(row["image_id"], row["key"], row["width"]) for row in rows] == [
        ("10", "s1/10.jpg", 3000),
        ("12", "s1/12.jpg", 10),
    ]
    assert _part_json(newest).stats.dropped["no_dimensions"] == 0


def test_a_source_left_with_no_point_stages_no_part_and_exits_one(
    staging: RecordingS3, tmp_path: Path, clock: _Clock
) -> None:
    _ingest_and_publish(staging, tmp_path, _fixture_build())
    clock.day = datetime(2026, 12, 2, 9, tzinfo=UTC)
    build = _fixture_build()
    build.annotations.loc[build.annotations["image_id"] == "20", "row"] = 480

    _put_build(staging, "run1", build)

    assert _ingest(tmp_path) == 1

    assert len(_group_dirs(tmp_path, "s2")) == 1
    assert len(_group_dirs(tmp_path, "s1")) == 1


def test_an_image_in_neither_the_scrape_nor_the_pool_is_dropped_as_source_missing(
    staging: RecordingS3, tmp_path: Path
) -> None:
    _put_build(staging, "run1", _fixture_build(annotate_12=True))
    del staging.objects[(SRC, _key(1, "12"))]

    assert _ingest(tmp_path) == 0

    part = _part_json(_only_part(tmp_path, "s1"))
    assert part.stats.dropped["source_missing"] == 1
    assert part.stats.n_images == 1


def test_a_source_whose_images_are_all_dropped_stages_no_part_and_exits_one(
    staging: RecordingS3, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    del staging.objects[(SRC, _key(2, "20"))]

    with caplog.at_level("ERROR", logger=ingest.__name__):
        assert _ingest(tmp_path) == 1

    assert _group_dirs(tmp_path, "s2") == []
    assert len(_group_dirs(tmp_path, "s1")) == 1
    assert any("s2" in r.getMessage() for r in caplog.records if r.levelname == "ERROR")


def test_a_run_that_stops_on_its_second_source_has_staged_the_registry(
    staging: RecordingS3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = ingest._ingest_source

    def stop_on_s2(client: Any, build: ingest.BuildTables, source_id: int, **kwargs: Any) -> Any:
        if source_id == 2:
            raise RuntimeError("stopped")
        return real(client, build, source_id, **kwargs)

    monkeypatch.setattr(ingest, "_ingest_source", stop_on_s2)

    with pytest.raises(RuntimeError, match="stopped"):
        _ingest(tmp_path)

    assert len(_group_dirs(tmp_path, "s1")) == 1
    assert len(_group_dirs(tmp_path, "_labels")) == 1


def test_the_recorded_command_names_the_stage_dir(staging: RecordingS3, tmp_path: Path) -> None:
    assert _ingest(tmp_path, "--source-ids", "1,2") == 0

    assert _part_json(_only_part(tmp_path, "s1")).etl.command == (
        f"segdata pool ingest coralnet --stage-dir {tmp_path / 'stage'} --build-run run1 "
        "--source-ids 1,2"
    )


def test_source_ids_narrow_the_ingest_to_those_sources(
    staging: RecordingS3, tmp_path: Path
) -> None:
    assert _ingest(tmp_path, "--source-ids", "2") == 0

    assert (_group_dirs(tmp_path, "s1"), len(_group_dirs(tmp_path, "s2"))) == ([], 1)


def test_a_rerun_reads_its_checkpoint_under_the_stage_dir(
    staging: RecordingS3, tmp_path: Path
) -> None:
    assert _ingest(tmp_path) == 0
    staging.heads.clear()

    assert _ingest(tmp_path) == 0

    run = tmp_path / "stage" / "checkpoints" / "coralnet-run1-abcdef1"
    assert sorted(path.name for path in run.iterdir()) == ["s1.parquet", "s2.parquet"]
    assert staging.image_heads() == []


def test_a_source_without_a_completion_time_is_refused_before_any_probe(
    staging: RecordingS3, tmp_path: Path
) -> None:
    del staging.objects[(SRC, f"{PREFIX}/s2/_complete.json")]

    with pytest.raises(RuntimeError, match="s2"):
        _ingest(tmp_path)

    assert staging.image_heads() == []


def test_an_unpublishable_tree_is_refused_before_any_s3_call(
    staging: RecordingS3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirty = GitState(sha="abcdef1234567", dirty=True, pushed=True)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: dirty)

    with pytest.raises(PublishRefused, match="uncommitted changes"):
        _ingest(tmp_path)

    assert staging.calls == []


def test_a_missing_bucket_env_var_refuses_before_any_s3_call(
    staging: RecordingS3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MERMAID_CORALNET_BUCKET")
    args = argparse.Namespace(
        stage_dir=tmp_path / "stage",
        cache_dir=tmp_path / "cache",
        build_run="run1",
        source_ids=[1],
        workers=1,
    )

    with pytest.raises(ValueError, match="MERMAID_CORALNET_BUCKET"):
        ingest.run_ingest(args, client=staging)

    assert staging.calls == []
