from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from segdata_etl.common.manifest import IngestSource, build_manifest
from segdata_etl.common.release import (
    RawBuild,
    S3Target,
    list_keys,
    plan_uploads,
    preflight,
    put_json,
    put_parquet,
    put_raw_release,
    upload_files,
)

B = "bkt"


def _target() -> S3Target:
    return S3Target(bucket=B, prefix="ds")


def _put_json(client, target, overwrite):
    return put_json(client, target, "x.json", {"a": 1}, overwrite=overwrite)


def _put_parquet(client, target, overwrite):
    df = pd.DataFrame({"k": [1]})
    return put_parquet(client, target, "x.parquet", df, sort_by=["k"], overwrite=overwrite)


PUTTERS = pytest.mark.parametrize(
    ("putter", "key"), [(_put_json, "ds/x.json"), (_put_parquet, "ds/x.parquet")]
)


@PUTTERS
def test_existing_key_without_overwrite_raises_and_keeps_object(fake_s3, putter, key):
    fake_s3.put(B, key, b"old")
    with pytest.raises(FileExistsError, match=f"s3://bkt/{key}.*overwrite=true"):
        putter(fake_s3, _target(), overwrite=False)
    assert fake_s3.objects[(B, key)] == b"old"


@PUTTERS
def test_existing_key_with_overwrite_replaces_object(fake_s3, putter, key):
    fake_s3.put(B, key, b"old")
    uri = putter(fake_s3, _target(), overwrite=True)
    assert uri == f"s3://bkt/{key}"
    assert fake_s3.objects[(B, key)] != b"old"


def test_preflight_raises_when_a_name_exists(fake_s3):
    fake_s3.put(B, "ds/classes.json", b"old")
    with pytest.raises(FileExistsError, match="s3://bkt/ds/classes.json.*overwrite=true"):
        preflight(fake_s3, _target(), "demo", overwrite=False)


def test_preflight_passes_when_none_exist_or_overwrite(fake_s3):
    preflight(fake_s3, _target(), "demo", overwrite=False)
    fake_s3.put(B, "ds/classes.json", b"old")
    preflight(fake_s3, _target(), "demo", overwrite=True)


def test_put_parquet_sorts_rows_and_keeps_columns_and_dtypes(fake_s3):
    df = pd.DataFrame({"name": ["b", "a", "c"], "n": pd.Series([2, 1, 3], dtype="int32")})
    put_parquet(fake_s3, _target(), "x.parquet", df, sort_by=["name"], overwrite=False)
    got = pd.read_parquet(io.BytesIO(fake_s3.objects[(B, "ds/x.parquet")]))
    assert got.to_dict("list") == {"name": ["a", "b", "c"], "n": [1, 2, 3]}
    assert got["n"].dtype == "int32"


def _files(tmp_path: Path) -> list[tuple[Path, str]]:
    out = []
    for name in ("a.bin", "b.bin"):
        p = tmp_path / name
        p.write_bytes(name.encode())
        out.append((p, f"ds/images/{name}"))
    return out


def test_upload_files_skip_existing_uploads_only_missing(fake_s3, tmp_path):
    fake_s3.put(B, "ds/images/a.bin", b"old")
    n = upload_files(fake_s3, _target(), _files(tmp_path), workers=2, skip_existing=True)
    assert n == 1
    assert fake_s3.objects == {(B, "ds/images/a.bin"): b"old", (B, "ds/images/b.bin"): b"b.bin"}


def test_upload_files_without_skip_uploads_all(fake_s3, tmp_path):
    fake_s3.put(B, "ds/images/a.bin", b"old")
    n = upload_files(fake_s3, _target(), _files(tmp_path), workers=2, skip_existing=False)
    assert n == 2
    assert fake_s3.objects[(B, "ds/images/a.bin")] == b"a.bin"


def test_list_keys_returns_keys_under_prefix(fake_s3):
    fake_s3.put(B, "ds/a", b"")
    fake_s3.put(B, "other/b", b"")
    assert list_keys(fake_s3, B, "ds/") == {"ds/a"}


def test_put_raw_release_writes_parquet_then_classes_colors_manifest_last(fake_s3):
    put_raw_release(
        fake_s3,
        _target(),
        dataset_name="demo",
        annotations=pd.DataFrame({"k": [1]}),
        sort_by=["k"],
        classes={"c": 1},
        colors={"c": [0, 0, 0]},
        manifest=build_manifest(
            "demo",
            IngestSource(citation="c", raw_data_url="u", license="l"),
            _target(),
            image_key_template="ds/{image_id}",
            parquet_columns={},
            dropped={},
            images_uploaded=0,
            details={},
        ),
        overwrite=False,
    )
    assert list(fake_s3.objects) == [
        (B, "ds/demo_annotations.parquet"),
        (B, "ds/classes.json"),
        (B, "ds/colors.json"),
        (B, "ds/manifest.json"),
    ]


@pytest.mark.parametrize("key", ["ds/manifest.json"])
def test_preflight_raises_when_any_published_name_exists(fake_s3, key):
    fake_s3.put(B, key, b"old")
    with pytest.raises(FileExistsError, match=key):
        preflight(fake_s3, _target(), "demo", overwrite=False)


@pytest.mark.parametrize(
    ("skip_existing", "overwrite", "images", "labels"),
    [(True, False, True, True), (True, True, True, False), (False, False, False, False)],
    ids=["skip", "skip-and-overwrite", "no-skip"],
)
def test_plan_uploads_overwrite_refreshes_only_the_refreshed_groups(
    tmp_path, skip_existing, overwrite, images, labels
):
    build = RawBuild(
        annotations=pd.DataFrame(),
        classes={},
        colors={},
        uploads={
            "images": [(tmp_path / "a.jpg", "images/a.jpg")],
            "labels": [(tmp_path / "a.png", "labels/a.png")],
        },
        dropped={},
        details_inputs={},
    )

    batches = plan_uploads(
        build,
        "ds",
        skip_existing=skip_existing,
        overwrite=overwrite,
        refreshed_on_overwrite={"labels"},
    )

    assert {b.group: b.skip_existing for b in batches} == {"images": images, "labels": labels}
