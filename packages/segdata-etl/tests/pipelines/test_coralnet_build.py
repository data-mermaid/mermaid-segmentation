"""Tests for ``kedro run --pipelines=coralnet_build``: the CoralNet annotations and images parquets."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterator
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from coralnet.conftest import populate_source, sample_csv_factory  # noqa: F401
from kedro_run import run_pipeline, unwrapped
from PIL import Image
from s3_fake import FakeS3

from coralnet_scraper.s3_io import read_csv_s3
from segdata_etl.datasets.coralnet.known_exclusions import KnownExclusion
from segdata_etl.datasets.coralnet.schemas import ANNOTATIONS_SCHEMA
from segdata_etl.pipelines.coralnet_build import nodes
from segdata_etl.pipelines.coralnet_build.pipeline import create_pipeline
from segdata_spec import DATASET_BUCKET

BUCKET = "b"
PREFIX = "coralnet-public-images"
TAG = "v1"
UPLOAD_PREFIX = f"etl-outputs/coralnet/{TAG}/"
ANNOTATIONS_ONLY = ["coralnet_build.annotations"]
IMAGES_ONLY = ["coralnet_build.images"]
NODES_LOGGER = "segdata_etl.pipelines.coralnet_build.nodes"
UNACCOUNTED = "have no dimensions and are neither pooled nor skipped"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, fake_s3: FakeS3) -> FakeS3:
    """One fake: the S3 client of every dataset and of the build helpers, with no known exclusions."""
    monkeypatch.setenv("MERMAID_CORALNET_BUCKET", BUCKET)
    monkeypatch.delenv("MERMAID_CORALNET_PREFIX", raising=False)
    for target in (
        "segdata_etl.catalog_datasets.make_s3_client",
        "segdata_etl.datasets.coralnet.annotations.make_s3_client",
    ):
        monkeypatch.setattr(target, lambda *_a, **_kw: fake_s3)
    monkeypatch.setattr(
        "segdata_etl.datasets.coralnet.annotations.make_ibis_connection", lambda: object()
    )
    monkeypatch.setattr(
        "segdata_etl.datasets.coralnet.annotations.make_csv_reader_ibis",
        lambda _con, _client: partial(read_csv_s3, fake_s3),
    )
    monkeypatch.setattr("segdata_etl.datasets.coralnet.images._get_thread_client", lambda: fake_s3)
    _known(monkeypatch, {})
    return fake_s3


def _known(monkeypatch: pytest.MonkeyPatch, known: dict[int, KnownExclusion]) -> None:
    monkeypatch.setattr("segdata_etl.catalog_datasets.load_known_exclusions", lambda: known)


def _real_jpeg(width: int, height: int) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(0, 128, 0)).save(buf, format="JPEG")
    return buf.getvalue()


def _run(tmp_path: Path, namespaces: list[str] | None = None, **extra: Any) -> None:
    """Run ``coralnet_build`` into ``tmp_path``; a None param is left unset."""
    params = {
        "version_tag": TAG,
        "source_ids": "all",
        "output_dir": str(tmp_path),
        "workers": 1,
        **extra,
    }
    run_pipeline("coralnet_build", {k: v for k, v in params.items() if v is not None}, namespaces)


def _refusal(
    error_type: type[BaseException],
    pattern: str,
    tmp_path: Path,
    namespaces: list[str] | None = None,
    **extra: Any,
) -> None:
    """Run ``coralnet_build``; assert it raised ``error_type`` with ``pattern`` in its text."""
    with pytest.raises(Exception) as caught:
        _run(tmp_path, namespaces, **extra)
    error = unwrapped(caught.value)
    assert isinstance(error, error_type)
    assert re.search(pattern, str(error)), str(error)


def _out(tmp_path: Path, kind: str, suffix: str = "parquet", tag: str = TAG) -> Path:
    return tmp_path / tag / f"coralnet_{kind}_{tag}.{suffix}"


def _files(tag: str) -> list[str]:
    return [
        f"coralnet_annotations_{tag}.parquet",
        f"coralnet_id2name_{tag}.json",
        f"coralnet_images_{tag}.parquet",
    ]


def _uploads(client: FakeS3) -> dict[str, bytes]:
    return {
        key: body
        for (bucket, key), body in client.objects.items()
        if bucket == BUCKET and key.startswith("etl-outputs/")
    }


def _source(
    client: FakeS3,
    factory: Callable[..., dict[str, bytes]],
    sid: int,
    *,
    labelset: bool = True,
) -> None:
    """Put source ``sid`` with two annotated images, one over the resize threshold."""
    files = factory(source_id=sid, n_images=2, n_points_per_image=2, labelset=labelset)
    populate_source(client, BUCKET, PREFIX, sid, files)
    client.put(BUCKET, f"{PREFIX}/s{sid}/images/{10_000 * sid}.jpg", _real_jpeg(4096, 3000))
    client.put(BUCKET, f"{PREFIX}/s{sid}/images/{10_000 * sid + 1}.jpg", _real_jpeg(800, 600))


def _one_point_sources(
    client: FakeS3, factory: Callable[..., dict[str, bytes]], missing: dict[int, str | None]
) -> None:
    """Put a one-point source per key of ``missing``, without the CSV its value names."""
    for sid, name in missing.items():
        files = factory(source_id=sid, n_images=1, n_points_per_image=1)
        if name:
            files.pop(name)
        populate_source(client, BUCKET, PREFIX, sid, files)


def _exclude_sources_2_and_3(client: FakeS3, factory: Callable[..., dict[str, bytes]]) -> None:
    _one_point_sources(client, factory, {1: None, 2: "labelset.csv", 3: "labelset.csv"})


def _logged(caplog: pytest.LogCaptureFixture, *levels: str) -> list[str]:
    """The messages segdata_etl logged at ``levels``; Kedro's own catalog warnings are left out."""
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelname in levels and r.name.startswith("segdata_etl")
    ]


def _errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return _logged(caplog, "ERROR")


def test_a_full_run_writes_every_file(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
) -> None:
    _source(client, sample_csv_factory, 1)

    _run(tmp_path)

    ann_df = pd.read_parquet(_out(tmp_path, "annotations"))
    img_df = pd.read_parquet(_out(tmp_path, "images"))
    assert len(ann_df) == 4  # 2 imgs * 2 pts
    assert {f.name for f in ANNOTATIONS_SCHEMA}.issubset(set(ann_df.columns))
    assert (img_df["header_status"] == "ok").all()
    assert json.loads(_out(tmp_path, "id2name", "json").read_text()) == {
        "1000": "label_0",
        "1001": "label_1",
        "1002": "label_2",
        "1003": "label_3",
        "1004": "label_4",
        "1005": "label_5",
        "1006": "label_6",
    }
    assert sorted(p.name for p in (tmp_path / TAG).iterdir()) == _files(TAG)
    assert not any(bucket == BUCKET and "resized" in key for bucket, key in client.objects)


def test_a_null_version_tag_puts_every_upload_under_one_default_tag(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _source(client, sample_csv_factory, 1)
    tags: Iterator[str] = iter(["auto", "second"])
    monkeypatch.setattr(
        "segdata_etl.catalog_datasets.compute_version_tag", lambda _override: next(tags)
    )

    _run(tmp_path, version_tag=None)

    assert _uploads(client) == {
        f"etl-outputs/coralnet/auto/{name}": (tmp_path / "auto" / name).read_bytes()
        for name in _files("auto")
    }


def test_annotations_restrict_to_source_ids(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
) -> None:
    _one_point_sources(client, sample_csv_factory, {3: None, 7: None, 12: None})

    _run(tmp_path, ANNOTATIONS_ONLY, source_ids="3;12")

    ann = pd.read_parquet(_out(tmp_path, "annotations"))
    assert sorted(ann["source_id"].unique().tolist()) == [3, 12]


def test_annotations_with_no_rows_raise_after_the_local_write(
    client: FakeS3, tmp_path: Path
) -> None:
    _refusal(
        ValueError,
        re.escape(f"no annotation rows built from s3://{BUCKET}/{PREFIX}/"),
        tmp_path,
        ANNOTATIONS_ONLY,
    )

    assert _out(tmp_path, "annotations").exists()


def test_annotations_log_the_exclusion_summary_and_raise(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _one_point_sources(
        client,
        sample_csv_factory,
        {1: None, 2: "image_list.csv", 3: "labelset.csv", 4: "labelset.csv"},
    )

    _refusal(ValueError, re.escape("3 source(s) excluded"), tmp_path, ANNOTATIONS_ONLY)

    assert "3 source(s) excluded" in _errors(caplog)
    assert "labelset_missing: [3, 4]" in _errors(caplog)


def test_annotations_pass_when_every_exclusion_is_listed(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _exclude_sources_2_and_3(client, sample_csv_factory)
    _known(monkeypatch, {sid: KnownExclusion(sid, "content_error", "r") for sid in (2, 3)})

    with caplog.at_level(logging.INFO, logger=NODES_LOGGER):
        _run(tmp_path, ANNOTATIONS_ONLY)

    assert "2 source(s) excluded as listed in known_exclusions.csv" in caplog.text
    assert not _errors(caplog)


def test_annotations_raise_and_log_rows_for_an_unlisted_exclusion(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _exclude_sources_2_and_3(client, sample_csv_factory)
    _known(monkeypatch, {2: KnownExclusion(2, "content_error", "r")})

    _refusal(ValueError, re.escape("labelset_missing: [3]"), tmp_path, ANNOTATIONS_ONLY)

    errors = _errors(caplog)
    assert "labelset_missing: [3]" in errors
    assert "3,<kind>,labelset_missing" in errors
    assert "2,<kind>,labelset_missing" not in errors


def test_annotations_drop_a_rejected_source(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _one_point_sources(client, sample_csv_factory, {1: None, 2: None})
    _known(monkeypatch, {2: KnownExclusion(2, "rejected", "r")})

    with caplog.at_level(logging.INFO, logger=NODES_LOGGER):
        _run(tmp_path, ANNOTATIONS_ONLY)

    written = pd.read_parquet(_out(tmp_path, "annotations"))
    assert set(written["source_id"]) == {1}
    assert "rejected: [2]" in caplog.text
    assert not _logged(caplog, "WARNING", "ERROR")


def test_annotations_warn_about_a_listed_source_they_included(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _exclude_sources_2_and_3(client, sample_csv_factory)
    _known(monkeypatch, {sid: KnownExclusion(sid, "private", "r") for sid in (1, 2, 3)})

    _run(tmp_path, ANNOTATIONS_ONLY)

    assert "known_exclusions.csv lists sources the build included: [1]" in _logged(
        caplog, "WARNING"
    )


def test_an_unlisted_exclusion_writes_the_annotations_uploads_nothing_and_raises(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
) -> None:
    _source(client, sample_csv_factory, 1)
    _source(client, sample_csv_factory, 2, labelset=False)

    _refusal(ValueError, re.escape("labelset_missing: [2]"), tmp_path)

    assert sorted(p.name for p in (tmp_path / TAG).iterdir()) == _files(TAG)[:2]
    assert _uploads(client) == {}


ANNOTATIONS_KEY = f"{UPLOAD_PREFIX}coralnet_annotations_{TAG}.parquet"


def test_upload_refuses_to_overwrite_an_existing_key(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
) -> None:
    _one_point_sources(client, sample_csv_factory, {1: None})
    client.put(BUCKET, ANNOTATIONS_KEY, b"old")

    _refusal(
        RuntimeError,
        re.escape(f"s3://{BUCKET}/{ANNOTATIONS_KEY} already exists; pass --params overwrite=true"),
        tmp_path,
        ANNOTATIONS_ONLY,
    )

    assert client.objects[(BUCKET, ANNOTATIONS_KEY)] == b"old"


def test_upload_with_overwrite_replaces_an_existing_key(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
) -> None:
    _one_point_sources(client, sample_csv_factory, {1: None})
    client.put(BUCKET, ANNOTATIONS_KEY, b"old")

    _run(tmp_path, ANNOTATIONS_ONLY, overwrite=True)

    assert client.objects[(BUCKET, ANNOTATIONS_KEY)] == _out(tmp_path, "annotations").read_bytes()


@pytest.mark.parametrize(
    ("params", "pattern"),
    [
        (
            {"source_ids": 12},
            re.escape("as in \"--params=source_ids='12',version_tag=<run>\""),
        ),
        ({"source_ids": None}, re.escape("source_ids=all")),
        (
            {"version_tag": 20261207},
            re.escape("as in \"--params=source_ids='12',version_tag='20261207_1234567'\""),
        ),
        ({"overwrite": "flase"}, r"overwrite must be a YAML boolean .*'flase'"),
        ({"workers": 0}, r"workers must be an integer >= 1, got 0"),
    ],
    ids=["source-ids-int", "source-ids-null", "version-tag-int", "overwrite-str", "workers-0"],
)
def test_resolve_run_refuses_a_bad_param(params: dict[str, Any], pattern: str) -> None:
    args = {
        "version_tag": TAG,
        "source_ids": "all",
        "output_dir": "out",
        "overwrite": False,
        "workers": 1,
        **params,
    }
    with pytest.raises(ValueError, match=pattern):
        nodes.resolve_run(**args, default_version="default")


def _annotated(client: FakeS3, tmp_path: Path, image_ids: list[str]) -> None:
    """Write source 1's annotations parquet for ``image_ids`` and mark it uploaded."""
    path = _out(tmp_path, "annotations")
    path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "source_id": [1] * len(image_ids),
            "image_id": image_ids,
            "row": [0] * len(image_ids),
            "col": [0] * len(image_ids),
            "coralnet_id": [1] * len(image_ids),
            "status": ["Confirmed"] * len(image_ids),
        }
    ).to_parquet(path, index=False)
    client.put(BUCKET, ANNOTATIONS_KEY, path.read_bytes())


def _scraped(client: FakeS3, image_id: int, body: bytes | None = None) -> None:
    client.put(BUCKET, f"{PREFIX}/s1/images/{image_id}.jpg", body or _real_jpeg(800, 600))


def _pool_image(client: FakeS3, image_id: int) -> None:
    client.put(DATASET_BUCKET, f"images/coralnet/s1/{image_id}~0a1b2c3d.jpg", b"x")


def _skip_in_source_1(client: FakeS3, *image_ids: int) -> None:
    marker = {"skipped_image_ids": list(image_ids), "skip_reason": "404 on CoralNet"}
    client.put(BUCKET, f"{PREFIX}/s1/_complete.json", json.dumps(marker).encode())


def test_images_with_a_missing_object_raise_after_the_local_write(
    client: FakeS3, tmp_path: Path
) -> None:
    _annotated(client, tmp_path, ["10", "11"])
    _scraped(client, 10)

    _refusal(
        ValueError,
        re.escape(f"1 image(s) {UNACCOUNTED} (not_found: 1) in source(s) [1]"),
        tmp_path,
        IMAGES_ONLY,
    )

    images = pd.read_parquet(_out(tmp_path, "images"))
    assert images["image_id"].tolist() == ["10", "11"]


def test_images_pass_when_a_not_found_image_is_in_the_pool(
    client: FakeS3, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _annotated(client, tmp_path, ["10", "11"])
    _scraped(client, 10)
    _pool_image(client, 11)

    with caplog.at_level(logging.INFO, logger=NODES_LOGGER):
        _run(tmp_path, IMAGES_ONLY)

    assert "not_found in the scrape bucket but pooled: 1" in caplog.text
    images = pd.read_parquet(_out(tmp_path, "images"))
    assert images["header_status"].tolist() == ["ok", "not_found"]


def test_images_raise_when_a_not_found_image_is_neither_pooled_nor_skipped(
    client: FakeS3, tmp_path: Path
) -> None:
    _annotated(client, tmp_path, ["10", "11", "12"])
    _scraped(client, 10)
    _pool_image(client, 11)

    _refusal(ValueError, UNACCOUNTED, tmp_path, IMAGES_ONLY)


def test_images_list_the_pool_only_for_sources_with_not_found_images(
    client: FakeS3, tmp_path: Path
) -> None:
    _annotated(client, tmp_path, ["10"])
    _scraped(client, 10)

    _run(tmp_path, IMAGES_ONLY)

    assert not [c for c in client.ops("list") if c[1] == DATASET_BUCKET]


def test_images_raise_on_a_corrupt_image_that_is_also_pooled(
    client: FakeS3, tmp_path: Path
) -> None:
    _annotated(client, tmp_path, ["10", "11"])
    _scraped(client, 10)
    _scraped(client, 11, b"not an image at all")
    _pool_image(client, 11)

    _refusal(ValueError, UNACCOUNTED, tmp_path, IMAGES_ONLY)


def test_images_pass_when_only_skipped_images_lack_objects(
    client: FakeS3, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _annotated(client, tmp_path, ["10", "11"])
    _scraped(client, 10)
    _skip_in_source_1(client, 11)

    with caplog.at_level(logging.INFO, logger=NODES_LOGGER):
        _run(tmp_path, IMAGES_ONLY)

    assert "not_found and skipped by the scraper: 1" in caplog.text


def test_images_raise_when_an_image_beside_the_skipped_one_lacks_its_object(
    client: FakeS3, tmp_path: Path
) -> None:
    _annotated(client, tmp_path, ["10", "11", "12"])
    _scraped(client, 10)
    _skip_in_source_1(client, 11)

    _refusal(ValueError, UNACCOUNTED, tmp_path, IMAGES_ONLY)


def test_images_raise_on_a_corrupt_skipped_image(client: FakeS3, tmp_path: Path) -> None:
    _annotated(client, tmp_path, ["10", "11"])
    _scraped(client, 10)
    _scraped(client, 11, b"not an image at all")
    _skip_in_source_1(client, 11)

    _refusal(ValueError, UNACCOUNTED, tmp_path, IMAGES_ONLY)


def test_images_alone_are_refused_until_the_annotations_are_uploaded(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
) -> None:
    _source(client, sample_csv_factory, 1)
    _run(tmp_path)
    del client.objects[(BUCKET, ANNOTATIONS_KEY)]

    _refusal(
        ValueError,
        re.escape(f"s3://{BUCKET}/{ANNOTATIONS_KEY} does not exist; the annotations stage"),
        tmp_path,
        IMAGES_ONLY,
        overwrite=True,
    )


@pytest.mark.parametrize("local", ["differs", "absent"])
def test_images_alone_read_the_uploaded_annotations(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
    local: str,
) -> None:
    _source(client, sample_csv_factory, 1)
    _run(tmp_path)
    path = _out(tmp_path, "annotations")
    if local == "differs":
        pd.read_parquet(path).head(1).to_parquet(path, index=False)
    else:
        path.unlink()

    _run(tmp_path, IMAGES_ONLY, overwrite=True)

    images = pd.read_parquet(_out(tmp_path, "images"))
    assert images["image_id"].tolist() == ["10000", "10001"]


def test_images_alone_with_overwrite_upload_identical_bytes_again(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
) -> None:
    _source(client, sample_csv_factory, 1)
    _run(tmp_path)
    key = f"{UPLOAD_PREFIX}coralnet_images_{TAG}.parquet"
    first = client.objects[(BUCKET, key)]
    client.calls.clear()

    _run(tmp_path, IMAGES_ONLY, overwrite=True)

    assert client.puts == [key]
    assert client.objects[(BUCKET, key)] == first == _out(tmp_path, "images").read_bytes()


def _upstream(output: str) -> set[str]:
    """The function names of the nodes ``output`` depends on."""
    return {n.func.__name__ for n in create_pipeline().to_outputs(output).nodes}


def _namespace_upstream(output: str, namespace: str) -> set[str]:
    nodes_ = create_pipeline().to_outputs(output).nodes
    return {n.func.__name__ for n in nodes_ if n.namespace == namespace}


def test_each_stage_uploads_only_after_its_check() -> None:
    assert "check_annotations" in _upstream("coralnet_build.annotations.uploaded")
    assert "check_images" in _upstream("coralnet_build.images.uploaded")


def test_the_images_stage_reads_the_annotations_only_after_their_upload() -> None:
    upstream = _namespace_upstream(
        "coralnet_build.checked_annotations", "coralnet_build.annotations"
    )
    assert "upload_files" in upstream
