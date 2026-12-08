"""``kedro run --pipelines=features_attach`` stages what ``segdata features attach`` stages.

Both run on one ``FakeS3``, each into its own stage dir and cache, from the same published version;
the staged feature sets must match file for file, ``copies.jsonl`` included, the recorded command
and wall-clock stamp aside.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from kedro_run import run_pipeline, unwrapped
from s3_fake import FakeS3
from test_features_attach import (  # noqa: F401
    EXTRACTOR,
    IMAGES,
    SET_PREFIX,
    TEMPLATE,
    VERSION,
    attach,
    publish_version,
    put_family_file,
    repo,
    seed_vector,
    source_calls,
)

from segdata_spec import DATASET_BUCKET


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> FakeS3:
    """One fake, the S3 client of both the old command and every catalog dataset."""
    fake = FakeS3()
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: fake)
    return fake


def _segdata(
    client: FakeS3, tmp_path: Path, sha: str, *extra: str, template: str | None = TEMPLATE
) -> None:
    """Run ``segdata features attach`` into the ``old`` stage dir; it writes ``extractor.json``."""
    stage = ["--stage-dir", str(tmp_path / "old")]
    assert attach(client, tmp_path, sha, *stage, *extra, template=template) == 0


def _kedro(tmp_path: Path, sha: str, **extra: Any) -> None:
    params = {
        "dataset": "ds",
        "dataset_version": VERSION,
        "manifest_sha256": sha,
        "feature_family": "effnet",
        "extractor_spec": str(tmp_path / "extractor.json"),
        "stage_dir": str(tmp_path / "new"),
        "cache_dir": str(tmp_path / "new-cache"),
        "workers": 2,
        **extra,
    }
    run_pipeline("features_attach", params)


def _normalised(path: Path) -> bytes | dict[str, Any]:
    """A file's bytes; the set manifest parsed, less the command and the stamp."""
    if path.name != "manifest.json":
        return path.read_bytes()
    record: dict[str, Any] = json.loads(path.read_bytes())
    del record["etl"]["command"]
    del record["created_at"]
    return record


def _tree(stage: Path) -> dict[str, bytes | dict[str, Any]]:
    root = stage / DATASET_BUCKET / SET_PREFIX
    return {
        path.relative_to(root).as_posix(): _normalised(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _assert_same_set(tmp_path: Path) -> list[dict[str, Any]]:
    """Assert both stage dirs hold the same set; return its staged copies."""
    old, new = _tree(tmp_path / "old"), _tree(tmp_path / "new")
    assert sorted(old) == ["copies.jsonl", "index.parquet", "manifest.json"]
    assert new == old
    copies = new["copies.jsonl"]
    assert isinstance(copies, bytes)
    return [json.loads(line) for line in copies.decode().splitlines()]


def test_a_template_copy_stages_the_same_set(
    repo: Path,  # noqa: F811
    client: FakeS3,
    tmp_path: Path,
) -> None:
    sha = publish_version(client, repo)
    for image_id, (_, pts) in IMAGES.items():
        seed_vector(client, image_id, pts)

    _segdata(client, tmp_path, sha)
    _kedro(tmp_path, sha, source_template=TEMPLATE)

    assert len(_assert_same_set(tmp_path)) == 2


def test_adoption_without_a_template_stages_the_same_set(
    repo: Path,  # noqa: F811
    client: FakeS3,
    tmp_path: Path,
) -> None:
    sha = publish_version(client, repo)
    for image_id, (_, pts) in IMAGES.items():
        put_family_file(client, image_id, pts)

    _segdata(client, tmp_path, sha, template=None)
    _kedro(tmp_path, sha)

    assert _assert_same_set(tmp_path) == []


def test_allow_missing_with_an_absent_source_stages_the_same_set(
    repo: Path,  # noqa: F811
    client: FakeS3,
    tmp_path: Path,
) -> None:
    sha = publish_version(client, repo)
    seed_vector(client, "a", IMAGES["a"][1])

    _segdata(client, tmp_path, sha, "--allow-missing")
    _kedro(tmp_path, sha, source_template=TEMPLATE, allow_missing=True)

    assert len(_assert_same_set(tmp_path)) == 1


def test_an_image_that_gained_points_stages_the_same_point_hashed_copy(
    repo: Path,  # noqa: F811
    client: FakeS3,
    tmp_path: Path,
) -> None:
    sha = publish_version(client, repo)
    put_family_file(client, "a", [(1, 3)])
    for image_id, (_, pts) in IMAGES.items():
        seed_vector(client, image_id, pts)

    _segdata(client, tmp_path, sha)
    _kedro(tmp_path, sha, source_template=TEMPLATE)

    destinations = sorted(copy["dst_key"] for copy in _assert_same_set(tmp_path))
    assert destinations == [
        "features/ds/effnet/a~pd9606869.featurevector",
        "features/ds/effnet/b.featurevector",
    ]


def test_a_non_bool_allow_missing_is_refused_before_any_source_call(
    repo: Path,  # noqa: F811
    client: FakeS3,
    tmp_path: Path,
) -> None:
    sha = publish_version(client, repo)
    seed_vector(client, "a", IMAGES["a"][1])
    (tmp_path / "extractor.json").write_text(json.dumps(EXTRACTOR))

    with pytest.raises(Exception) as caught:
        _kedro(tmp_path, sha, source_template=TEMPLATE, allow_missing="flase")

    error = unwrapped(caught.value)
    assert isinstance(error, ValueError)
    assert "allow_missing" in str(error) and "'flase'" in str(error)
    assert source_calls(client) == []
    assert not (tmp_path / "new").exists()
