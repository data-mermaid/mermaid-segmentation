"""``kedro run --pipelines=coralnet_build`` writes and uploads what ``segdata build coralnet all`` does.

Both run on one ``FakeS3`` with one version tag, each into its own output dir. The old run's uploads
are taken out of the fake before the Kedro run, so both upload to empty keys; the local files and
the uploaded objects must match byte for byte.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from coralnet.conftest import populate_source, sample_csv_factory  # noqa: F401
from coralnet.test_cli import _BUCKET, _PREFIX, _patch_to_fake_s3, _real_jpeg
from kedro_run import run_pipeline, unwrapped
from s3_fake import FakeS3

from segdata_etl import cli
from segdata_etl.datasets.coralnet import build
from segdata_etl.datasets.coralnet.known_exclusions import KnownExclusion
from segdata_etl.pipelines.coralnet_build import nodes
from segdata_etl.pipelines.coralnet_build.pipeline import create_pipeline

TAG = "v1"
UPLOAD_PREFIX = f"etl-outputs/coralnet/{TAG}/"
FILES = [
    f"coralnet_annotations_{TAG}.parquet",
    f"coralnet_id2name_{TAG}.json",
    f"coralnet_images_{TAG}.parquet",
]


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, fake_s3: FakeS3) -> FakeS3:
    """One fake: the S3 client of the old command, of the build helpers and of every dataset."""
    monkeypatch.setenv("MERMAID_CORALNET_BUCKET", _BUCKET)
    monkeypatch.delenv("MERMAID_CORALNET_PREFIX", raising=False)
    monkeypatch.delenv("MERMAID_CORALNET_ETL_WORKERS", raising=False)
    _patch_to_fake_s3(monkeypatch, fake_s3)
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda *_a, **_kw: fake_s3)
    _known(monkeypatch, {})
    return fake_s3


def _known(monkeypatch: pytest.MonkeyPatch, known: dict[int, KnownExclusion]) -> None:
    """Give both runs ``known`` as the known exclusions."""
    monkeypatch.setattr(build, "load_known_exclusions", lambda: known)
    monkeypatch.setattr("segdata_etl.catalog_datasets.load_known_exclusions", lambda: known)


def _source(
    client: FakeS3,
    factory: Callable[..., dict[str, bytes]],
    sid: int,
    *,
    labelset: bool = True,
) -> None:
    """Put source ``sid`` with two annotated images, one over the resize threshold."""
    files = factory(source_id=sid, n_images=2, n_points_per_image=2, labelset=labelset)
    populate_source(client, _BUCKET, _PREFIX, sid, files)
    client.put(_BUCKET, f"{_PREFIX}/s{sid}/images/{10_000 * sid}.jpg", _real_jpeg(4096, 3000))
    client.put(_BUCKET, f"{_PREFIX}/s{sid}/images/{10_000 * sid + 1}.jpg", _real_jpeg(800, 600))


def _uploads(client: FakeS3) -> dict[str, bytes]:
    return {
        key: body
        for (bucket, key), body in client.objects.items()
        if bucket == _BUCKET and key.startswith("etl-outputs/")
    }


def _local(out_dir: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted((out_dir / TAG).iterdir())}


def _old(client: FakeS3, tmp_path: Path, *extra: str) -> dict[str, bytes]:
    """Run ``segdata build coralnet all --upload-to-s3``; take its uploads out of the fake."""
    argv = ["build", "coralnet", "all", "--upload-to-s3", "--output-dir", str(tmp_path / "old")]
    assert cli.main([*argv, "--workers", "1", "--version-tag", TAG, *extra]) == 0
    uploads = _uploads(client)
    for key in uploads:
        del client.objects[(_BUCKET, key)]
    return uploads


def _kedro(tmp_path: Path, namespaces: list[str] | None = None, **extra: Any) -> None:
    params = {
        "version_tag": TAG,
        "source_ids": "all",
        "output_dir": str(tmp_path / "new"),
        "workers": 1,
        **extra,
    }
    run_pipeline("coralnet_build", params, namespaces)


def _assert_same(client: FakeS3, tmp_path: Path, old_uploads: dict[str, bytes]) -> None:
    old_local = _local(tmp_path / "old")
    assert sorted(old_local) == FILES
    assert sorted(old_uploads) == [UPLOAD_PREFIX + name for name in FILES]
    assert _local(tmp_path / "new") == old_local
    assert _uploads(client) == old_uploads


def test_a_clean_build_writes_and_uploads_the_same_files(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
) -> None:
    for sid in (1, 2):
        _source(client, sample_csv_factory, sid)

    old_uploads = _old(client, tmp_path)
    _kedro(tmp_path)

    _assert_same(client, tmp_path, old_uploads)


def test_a_build_with_a_rejected_source_writes_and_uploads_the_same_files(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for sid in (1, 2):
        _source(client, sample_csv_factory, sid)
    _known(monkeypatch, {2: KnownExclusion(2, "rejected", "r")})

    old_uploads = _old(client, tmp_path)
    _kedro(tmp_path)

    _assert_same(client, tmp_path, old_uploads)


@pytest.mark.parametrize(
    ("flag", "param", "built"),
    [("3,12", "3;12", [3, 12]), ("12", "12", [12])],
    ids=["two-ids", "one-id"],
)
def test_source_ids_build_the_same_files(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
    flag: str,
    param: str,
    built: list[int],
) -> None:
    for sid in (3, 7, 12):
        _source(client, sample_csv_factory, sid)

    old_uploads = _old(client, tmp_path, "--source-ids", flag)
    _kedro(tmp_path, source_ids=param)

    _assert_same(client, tmp_path, old_uploads)
    annotations = pd.read_parquet(tmp_path / "new" / TAG / f"coralnet_annotations_{TAG}.parquet")
    assert sorted(annotations["source_id"].unique().tolist()) == built


def test_an_unlisted_exclusion_writes_the_annotations_uploads_nothing_and_raises(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
) -> None:
    _source(client, sample_csv_factory, 1)
    _source(client, sample_csv_factory, 2, labelset=False)

    with pytest.raises(Exception) as caught:
        _kedro(tmp_path)

    error = unwrapped(caught.value)
    assert isinstance(error, ValueError)
    assert "labelset_missing: [2]" in str(error)
    assert sorted(_local(tmp_path / "new")) == [
        f"coralnet_annotations_{TAG}.parquet",
        f"coralnet_id2name_{TAG}.json",
    ]
    assert _uploads(client) == {}


@pytest.mark.parametrize(
    ("raw", "hint"),
    [(12, "source_ids='12'"), (None, "source_ids=all")],
    ids=["int", "null"],
)
def test_resolve_run_refuses_source_ids_that_are_not_a_string(raw: Any, hint: str) -> None:
    with pytest.raises(ValueError, match=re.escape(hint)):
        nodes.resolve_run(TAG, raw, "out", False, 1, "default")


def test_images_alone_are_refused_until_the_annotations_are_uploaded(
    client: FakeS3,
    sample_csv_factory: Callable[..., dict[str, bytes]],  # noqa: F811
    tmp_path: Path,
) -> None:
    _source(client, sample_csv_factory, 1)
    _kedro(tmp_path)
    key = f"{UPLOAD_PREFIX}coralnet_annotations_{TAG}.parquet"
    del client.objects[(_BUCKET, key)]

    with pytest.raises(Exception) as caught:
        _kedro(tmp_path, namespaces=["coralnet_build.images"], overwrite=True)

    error = unwrapped(caught.value)
    assert isinstance(error, ValueError)
    assert f"s3://{_BUCKET}/{key}" in str(error) and "annotations stage" in str(error)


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
