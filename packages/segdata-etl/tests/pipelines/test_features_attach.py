"""Tests for ``kedro run --pipelines=features_attach``: existing vectors copied into a published version."""

from __future__ import annotations

import io
import json
import logging
import re
import shlex
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from common.test_featurevector import featurevector_bytes
from kedro_run import run_pipeline, unwrapped
from s3_fake import FakeS3, client_error, crc64nvme, md5_hex
from v1_fixture import stage_v1_version

from segdata_etl import cli
from segdata_etl.common.featurevector import FeatureVectorsInvalid, FeatureVectorsMissing
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import ExtractorMismatch, PinMismatch, PublishRefused
from segdata_spec.git import GitState, Publishable
from segdata_spec.manifest import ImageStore, SourceInfo
from segdata_spec.schema import DatasetTables

VERSION = "20261120-abcdef1"
SRC_BUCKET = "vectors"
TEMPLATE = "s3://vectors/{source_id}/{image_id}.featurevector"
SET_PREFIX = f"datasets/ds/{VERSION}/features/effnet/"
EXTRACTOR = {
    "class_path": "spacer.EfficientNet",
    "crop_size": 224,
    "feature_dim": 2,
    "weights_uri": "s3://w/effnet.pt",
    "weights_sha256": "0" * 64,
}
CLEAN_GIT = GitState(sha="abcdef1234567", dirty=False, pushed=True)
# image_id -> (attrs source_id, points)
IMAGES: dict[str, tuple[str, list[tuple[int, int]]]] = {
    "a": ("s1", [(1, 3), (2, 4)]),
    "b": ("s2", [(5, 6)]),
}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "uv.lock").write_bytes(b"lock")
    monkeypatch.setattr("segdata_spec.git.find_repo_root", lambda _start: root)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: CLEAN_GIT)
    return root


def publish_version(
    fake: FakeS3,
    repo: Path,
    groups: dict[str, str] | None = None,
    keys: dict[str, str] | None = None,
    dense: bool = False,
) -> str:
    """Publish dataset ``ds`` with IMAGES and their points; return its manifest sha; clear calls.

    ``groups`` maps image ids to their group (default ``g``); ``keys`` to their key (default
    ``<id>.jpg``). ``dense`` publishes masks in place of points.
    """
    groups = groups or {}
    keys = keys or {}
    ids = list(IMAGES)
    points = [(i, r, c) for i, (_, pts) in IMAGES.items() for r, c in pts]
    images = pa.table(
        {
            "image_id": ids,
            "key": [keys.get(i, f"{i}.jpg") for i in ids],
            "etag": ["e"] * len(ids),
            "size": [1] * len(ids),
            "crc64nvme": pa.nulls(len(ids), pa.string()),
            "media_type": ["image/jpeg"] * len(ids),
            "width": [8] * len(ids),
            "height": [8] * len(ids),
            "group": [groups.get(i, "g") for i in ids],
            "mask_key": [f"{i}_mask.png" for i in ids]
            if dense
            else pa.nulls(len(ids), pa.string()),
            "mask_etag": ["m"] * len(ids) if dense else pa.nulls(len(ids), pa.string()),
            "mask_size": [1] * len(ids) if dense else pa.nulls(len(ids), pa.int64()),
            "mask_crc64nvme": pa.nulls(len(ids), pa.string()),
            "source_fingerprint": ["fp"] * len(ids),
            "source_name": pa.nulls(len(ids), pa.string()),
            "attrs": [json.dumps({"source_id": IMAGES[i][0]}) for i in ids],
        }
    )
    tables = DatasetTables(
        images=images,
        points=None
        if dense
        else pa.table(
            {
                "image_id": [p[0] for p in points],
                "row": [p[1] for p in points],
                "col": [p[2] for p in points],
                "label_id": [1] * len(points),
                "annotator": ["default"] * len(points),
            }
        ),
        labels=pa.table(
            {
                "label_id": [1],
                "name": ["x"],
                "mermaid_benthic_attribute_id": pa.nulls(1, pa.string()),
                "mermaid_benthic_attribute": pa.nulls(1, pa.string()),
                "mermaid_growth_form": pa.nulls(1, pa.string()),
                "mapping_source": ["identity"],
            }
        ),
        label_counts=pa.table({"image_id": ["a"], "label_id": [1], "n": [2]}),
    )
    stage_dir = repo.parent / "fixture-stage"
    _, sha = stage_v1_version(
        stage_dir,
        bucket=DATASET_BUCKET,
        dataset="ds",
        version=VERSION,
        kind="dense" if dense else "points",
        tables=tables,
        image_store=ImageStore(bucket=DATASET_BUCKET, prefix="images/ds/", owner="segdata"),
        etl_package="segdata-etl",
        etl_command="segdata build ds",
        source=SourceInfo(type="test", uri="s3://src/", revision="r1"),
        repo=Publishable(git=CLEAN_GIT, uv_lock_sha256="0" * 64),
    )
    root = stage_dir / DATASET_BUCKET
    for path in sorted(root.rglob("*")):
        if path.is_file():
            fake.put(DATASET_BUCKET, path.relative_to(root).as_posix(), path.read_bytes())
    fake.calls.clear()
    return sha


def seed_vector(fake: FakeS3, image_id: str, points: list[tuple[int, int]]) -> bytes:
    data = featurevector_bytes(points)
    fake.put(SRC_BUCKET, f"{IMAGES[image_id][0]}/{image_id}.featurevector", data)
    return data


def attach(
    fake: FakeS3,
    tmp_path: Path,
    sha: str,
    *,
    template: str | None = TEMPLATE,
    allow_missing: bool | str = False,
    **params: Any,
) -> None:
    """Run ``features_attach`` on ``fake``; ``template=None`` leaves ``source_template`` unset."""
    spec = tmp_path / "extractor.json"
    spec.write_text(json.dumps(EXTRACTOR))
    runtime: dict[str, Any] = {
        "dataset": "ds",
        "dataset_version": VERSION,
        "manifest_sha256": sha,
        "feature_family": "effnet",
        "extractor_spec": str(spec),
        "stage_dir": str(tmp_path / "stage"),
        "cache_dir": str(tmp_path / "cache"),
        "workers": 2,
        **params,
    }
    if template is not None:
        runtime["source_template"] = template
    if allow_missing is not False:
        runtime["allow_missing"] = allow_missing
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: fake)
        run_pipeline("features_attach", runtime)


def promote(fake: FakeS3, tmp_path: Path) -> int:
    argv = ["promote", "--stage-dir", str(tmp_path / "stage"), "--dataset", "ds"]
    args = cli.build_parser().parse_args([*argv, "--version", VERSION, "--workers", "2"])
    return int(args.run(args, fake))


def attach_and_promote(fake: FakeS3, tmp_path: Path, sha: str, **kwargs: Any) -> int:
    """Stage the set with ``features_attach``, then publish it with ``segdata promote``."""
    attach(fake, tmp_path, sha, **kwargs)
    return promote(fake, tmp_path)


def _refusal(
    error_type: type[BaseException],
    pattern: str,
    fake: FakeS3,
    tmp_path: Path,
    sha: str,
    **kwargs: Any,
) -> None:
    """Run ``features_attach``; assert it raised ``error_type`` with ``pattern`` in its text."""
    with pytest.raises(Exception) as caught:
        attach(fake, tmp_path, sha, **kwargs)
    error = unwrapped(caught.value)
    assert isinstance(error, error_type)
    assert re.search(pattern, str(error))


def _recorded_params(command: str) -> dict[str, str]:
    """The ``--params`` of a recorded ``kedro run`` command, parsed back into a dict."""
    (params,) = [t for t in shlex.split(command) if t.startswith("--params=")]
    return dict(pair.partition("=")[::2] for pair in params.removeprefix("--params=").split(","))


def published_index(fake: FakeS3) -> list[dict[str, Any]]:
    data = fake.objects[(DATASET_BUCKET, SET_PREFIX + "index.parquet")]
    return pq.read_table(io.BytesIO(data)).to_pylist()


def test_unknown_template_field_fails_before_any_source_call(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)

    _refusal(
        ValueError,
        "nope",
        fake,
        tmp_path,
        sha,
        template="s3://vectors/{nope}/{image_id}.featurevector",
    )

    assert {bucket for _, bucket, _, _ in fake.calls} == {DATASET_BUCKET}
    assert fake.copy_calls == []


def test_covering_vectors_are_copied_conditionally_and_published_as_a_set(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    blobs = {i: seed_vector(fake, i, pts) for i, (_, pts) in IMAGES.items()}

    assert attach_and_promote(fake, tmp_path, sha) == 0

    destinations = sorted(call["Key"] for call in fake.copy_calls)
    assert destinations == [
        "features/ds/effnet/a.featurevector",
        "features/ds/effnet/b.featurevector",
    ]
    assert all(c["IfNoneMatch"] == "*" and c["CopySourceIfMatch"] for c in fake.copy_calls)
    sources = sorted(call["CopySource"]["Key"] for call in fake.copy_calls)
    assert sources == ["s1/a.featurevector", "s2/b.featurevector"]
    assert {call["CopySource"]["Bucket"] for call in fake.copy_calls} == {SRC_BUCKET}
    assert sorted(published_index(fake), key=lambda r: r["image_id"]) == [
        {
            "image_id": "a",
            "key": "features/ds/effnet/a.featurevector",
            "etag": md5_hex(blobs["a"]),
            "size": len(blobs["a"]),
            "crc64nvme": crc64nvme(blobs["a"]),
            "n_points": 2,
        },
        {
            "image_id": "b",
            "key": "features/ds/effnet/b.featurevector",
            "etag": md5_hex(blobs["b"]),
            "size": len(blobs["b"]),
            "crc64nvme": crc64nvme(blobs["b"]),
            "n_points": 1,
        },
    ]
    manifest = json.loads(fake.objects[(DATASET_BUCKET, SET_PREFIX + "manifest.json")])
    assert manifest["stats"] == {"n_images": 2, "n_missing": 0}


def test_a_crc_suffixed_image_key_gives_its_vector_the_same_suffix(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo, keys={"b": "b~0a1b2c3d.jpg"})
    for i, (_, pts) in IMAGES.items():
        seed_vector(fake, i, pts)

    assert attach_and_promote(fake, tmp_path, sha) == 0

    assert sorted(row["key"] for row in published_index(fake)) == [
        "features/ds/effnet/a.featurevector",
        "features/ds/effnet/b~0a1b2c3d.featurevector",
    ]


def test_absent_source_fails_with_no_copy_and_no_set(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    seed_vector(fake, "a", IMAGES["a"][1])

    _refusal(FeatureVectorsMissing, r"1 image.*\['b'\]", fake, tmp_path, sha)

    assert fake.copy_calls == []
    assert (DATASET_BUCKET, SET_PREFIX + "manifest.json") not in fake.objects


def test_absent_source_with_allow_missing_publishes_the_rest(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    seed_vector(fake, "a", IMAGES["a"][1])

    attach_and_promote(fake, tmp_path, sha, allow_missing=True)

    assert [call["Key"] for call in fake.copy_calls] == ["features/ds/effnet/a.featurevector"]
    manifest = json.loads(fake.objects[(DATASET_BUCKET, SET_PREFIX + "manifest.json")])
    assert manifest["stats"] == {"n_images": 1, "n_missing": 1}


def test_vector_missing_one_point_fails_with_no_copy_and_no_set(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    seed_vector(fake, "a", [(1, 3)])
    seed_vector(fake, "b", IMAGES["b"][1])

    _refusal(FeatureVectorsInvalid, "s3://vectors/s1/a.featurevector", fake, tmp_path, sha)

    assert fake.copy_calls == []
    assert (DATASET_BUCKET, SET_PREFIX + "manifest.json") not in fake.objects


def test_wrong_manifest_sha_fails_before_any_source_head(repo, tmp_path):
    fake = FakeS3()
    publish_version(fake, repo)
    for image_id, (_, pts) in IMAGES.items():
        seed_vector(fake, image_id, pts)

    _refusal(PinMismatch, "", fake, tmp_path, "f" * 64)

    assert fake.ops("head") == [] and fake.copy_calls == []


def test_template_naming_one_source_for_two_images_fails_before_any_source_call(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo, groups={"a": "g1", "b": "g1"})

    _refusal(
        ValueError,
        r"same source.*\['a', 'b'\]",
        fake,
        tmp_path,
        sha,
        template="s3://v/{group}/{group}.featurevector",
    )

    assert {bucket for _, bucket, _, _ in fake.calls} == {DATASET_BUCKET}


def put_family_file(
    fake: FakeS3, image_id: str, points: list[tuple[int, int]], *, dim: int = 2
) -> bytes:
    """Put a family file at ``image_id`` (a stem, so ``b~0a1b2c3d`` and ``a~pd9606869`` work)."""
    data = featurevector_bytes(points, dim)
    fake.put(DATASET_BUCKET, f"features/ds/effnet/{image_id}.featurevector", data)
    return data


def source_calls(fake: FakeS3) -> list[tuple[str, str]]:
    return [(op, key) for op, bucket, key, _ in fake.calls if bucket != DATASET_BUCKET]


def test_existing_family_file_is_adopted_and_only_the_template_source_copied(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    adopted = put_family_file(fake, "a", IMAGES["a"][1])
    seed_vector(fake, "a", IMAGES["a"][1])
    copied = seed_vector(fake, "b", IMAGES["b"][1])

    attach_and_promote(fake, tmp_path, sha)

    assert [c["CopySource"]["Key"] for c in fake.copy_calls] == ["s2/b.featurevector"]
    assert [key for _, key in source_calls(fake)] == ["s2/b.featurevector"] * 2
    index = sorted(published_index(fake), key=lambda r: r["image_id"])
    assert [(r["image_id"], r["key"], r["etag"], r["n_points"]) for r in index] == [
        ("a", "features/ds/effnet/a.featurevector", md5_hex(adopted), 2),
        ("b", "features/ds/effnet/b.featurevector", md5_hex(copied), 1),
    ]


def test_adopted_file_of_the_wrong_width_is_refused_by_its_key(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    put_family_file(fake, "a", IMAGES["a"][1], dim=3)
    seed_vector(fake, "a", IMAGES["a"][1])
    seed_vector(fake, "b", IMAGES["b"][1])

    _refusal(
        FeatureVectorsInvalid,
        f"s3://{DATASET_BUCKET}/features/ds/effnet/a.featurevector",
        fake,
        tmp_path,
        sha,
    )

    assert fake.copy_calls == []
    assert (DATASET_BUCKET, SET_PREFIX + "manifest.json") not in fake.objects


@pytest.mark.parametrize(
    "points", [[(1, 3), (2, 4)], [(2, 4), (1, 3), (2, 4)]], ids=["sorted", "unsorted-duplicate"]
)
def test_an_image_that_gained_points_gets_a_point_hashed_copy_beside_its_old_vector(
    repo, tmp_path, monkeypatch, points
):
    monkeypatch.setitem(IMAGES, "a", ("s1", points))
    fake = FakeS3()
    sha = publish_version(fake, repo)
    old = put_family_file(fake, "a", [(1, 3)])
    seed_vector(fake, "a", IMAGES["a"][1])
    seed_vector(fake, "b", IMAGES["b"][1])

    attach_and_promote(fake, tmp_path, sha)

    assert sorted(c["Key"] for c in fake.copy_calls) == [
        "features/ds/effnet/a~pd9606869.featurevector",
        "features/ds/effnet/b.featurevector",
    ]
    assert fake.objects[(DATASET_BUCKET, "features/ds/effnet/a.featurevector")] == old
    assert sorted(r["key"] for r in published_index(fake)) == [
        "features/ds/effnet/a~pd9606869.featurevector",
        "features/ds/effnet/b.featurevector",
    ]


def test_a_point_hashed_file_that_covers_the_points_is_adopted(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    put_family_file(fake, "a", [(1, 3)])
    adopted = put_family_file(fake, "a~pd9606869", IMAGES["a"][1])
    seed_vector(fake, "b", IMAGES["b"][1])

    attach_and_promote(fake, tmp_path, sha)

    assert [c["CopySource"]["Key"] for c in fake.copy_calls] == ["s2/b.featurevector"]
    index = {r["image_id"]: r for r in published_index(fake)}
    assert index["a"]["key"] == "features/ds/effnet/a~pd9606869.featurevector"
    assert index["a"]["etag"] == md5_hex(adopted)


def test_a_point_hashed_file_that_lacks_points_is_refused_by_its_key(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    put_family_file(fake, "a", [(1, 3)])
    put_family_file(fake, "a~pd9606869", [(2, 4)])
    seed_vector(fake, "a", IMAGES["a"][1])
    seed_vector(fake, "b", IMAGES["b"][1])

    _refusal(FeatureVectorsInvalid, "a~pd9606869.featurevector: lacks 1 of 2", fake, tmp_path, sha)


def test_a_crc_suffixed_image_that_gained_points_gets_both_suffixes(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo, keys={"b": "b~0a1b2c3d.jpg"})
    seed_vector(fake, "a", IMAGES["a"][1])
    put_family_file(fake, "a", IMAGES["a"][1])
    put_family_file(fake, "b~0a1b2c3d", [(9, 9)])
    seed_vector(fake, "b", IMAGES["b"][1])

    attach_and_promote(fake, tmp_path, sha)

    assert sorted(r["key"] for r in published_index(fake)) == [
        "features/ds/effnet/a.featurevector",
        "features/ds/effnet/b~0a1b2c3d~p3b2ecf95.featurevector",
    ]


def test_family_claimed_by_another_extractor_refuses_before_any_source_call(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    stored = {**EXTRACTOR, "weights_sha256": "1" * 64}
    fake.put(DATASET_BUCKET, "features/ds/effnet/_extractor_spec.json", json.dumps(stored).encode())
    for image_id, (_, pts) in IMAGES.items():
        seed_vector(fake, image_id, pts)

    _refusal(ExtractorMismatch, "weights_sha256", fake, tmp_path, sha)

    assert fake.copy_calls == []
    assert source_calls(fake) == []
    assert (DATASET_BUCKET, SET_PREFIX + "manifest.json") not in fake.objects


@pytest.mark.parametrize(
    ("seed_kwargs", "reason"),
    [({"crc": False}, "lacks a CRC64NVME")],
)
def test_adopted_file_whose_metadata_disagrees_with_its_bytes_is_refused(
    repo, tmp_path, seed_kwargs, reason
):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    key = "features/ds/effnet/a.featurevector"
    fake.put(DATASET_BUCKET, key, featurevector_bytes(IMAGES["a"][1]), **seed_kwargs)
    seed_vector(fake, "b", IMAGES["b"][1])

    _refusal(FeatureVectorsInvalid, f"s3://{DATASET_BUCKET}/{key}: .*{reason}", fake, tmp_path, sha)

    assert fake.copy_calls == []
    assert (DATASET_BUCKET, SET_PREFIX + "manifest.json") not in fake.objects


def test_a_base_file_lacking_points_with_a_crc_mismatch_is_refused_naming_the_mismatch(
    repo, tmp_path
):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    put_family_file(fake, "a", [(1, 3)])
    fake.crcs[(DATASET_BUCKET, "features/ds/effnet/a.featurevector")] = "AAAAAAAAAAA="
    seed_vector(fake, "a", IMAGES["a"][1])
    seed_vector(fake, "b", IMAGES["b"][1])

    _refusal(FeatureVectorsInvalid, "a.featurevector: lacks 1 of 2.*not the", fake, tmp_path, sha)

    assert fake.copy_calls == []


def test_promote_rerun_after_a_copy_stop_completes_the_set(repo, tmp_path):
    class FailsCopyOfB(FakeS3):
        failed = False

        def copy_object(self, **kwargs: Any) -> dict[str, Any]:
            if kwargs["Key"].endswith("/b.featurevector") and not self.failed:
                self.failed = True
                raise client_error("InternalError", 500, "CopyObject")
            return super().copy_object(**kwargs)

    fake = FailsCopyOfB()
    sha = publish_version(fake, repo)
    for image_id, (_, pts) in IMAGES.items():
        seed_vector(fake, image_id, pts)
    with pytest.raises(Exception, match="InternalError"):
        attach_and_promote(fake, tmp_path, sha)
    assert (DATASET_BUCKET, "features/ds/effnet/a.featurevector") in fake.objects
    assert (DATASET_BUCKET, SET_PREFIX + "manifest.json") not in fake.objects

    promote(fake, tmp_path)

    assert (DATASET_BUCKET, "features/ds/effnet/b.featurevector") in fake.objects
    assert [r["image_id"] for r in published_index(fake)] == ["a", "b"]


def test_rerun_after_a_published_set_refuses_as_already_published(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    for image_id, (_, pts) in IMAGES.items():
        seed_vector(fake, image_id, pts)
    attach_and_promote(fake, tmp_path, sha)
    fake.calls.clear()

    _refusal(PublishRefused, "already published", fake, tmp_path, sha)

    assert [c for c in fake.calls if c[2].endswith(".featurevector")] == []

    assert [c for c in fake.calls if c[0] in ("put", "copy")] == []


def test_rerun_after_a_staged_set_refuses_before_any_vector_read(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    for image_id, (_, pts) in IMAGES.items():
        seed_vector(fake, image_id, pts)
    attach(fake, tmp_path, sha)
    fake.calls.clear()

    _refusal(PublishRefused, "already staged", fake, tmp_path, sha)

    assert source_calls(fake) == []
    assert [c for c in fake.calls if c[2].endswith(".featurevector")] == []


def test_missing_uv_lock_refuses_before_any_s3_call(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    (repo / "uv.lock").unlink()

    _refusal(PublishRefused, "uv.lock", fake, tmp_path, sha)

    assert fake.calls == []


def test_recorded_command_with_a_spaced_stage_dir_parses_back_to_it(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    for image_id, (_, pts) in IMAGES.items():
        seed_vector(fake, image_id, pts)
    stage = tmp_path / "my stage"

    attach(fake, tmp_path, sha, stage_dir=str(stage))

    manifest_path = stage / DATASET_BUCKET / SET_PREFIX / "manifest.json"
    command = json.loads(manifest_path.read_text())["etl"]["command"]
    assert command == shlex.join(
        [
            "kedro",
            "run",
            "--pipelines=features_attach",
            "--params=dataset=ds,"
            f"dataset_version={VERSION},"
            f"extractor_spec={tmp_path / 'extractor.json'},"
            "feature_family=effnet,"
            f"manifest_sha256={sha},"
            f"source_template={TEMPLATE},"
            f"stage_dir={stage}",
        ]
    )
    params = _recorded_params(command)
    assert Path(params["stage_dir"]) == stage
    assert params["source_template"] == TEMPLATE


def test_attach_stages_the_set_and_its_copy_plan_and_writes_nothing(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    for image_id, (_, pts) in IMAGES.items():
        seed_vector(fake, image_id, pts)

    attach(fake, tmp_path, sha)

    assert [c for c in fake.calls if c[0] in ("put", "copy")] == []
    staged = tmp_path / "stage" / DATASET_BUCKET / SET_PREFIX
    assert sorted(p.name for p in staged.iterdir()) == [
        "copies.jsonl",
        "index.parquet",
        "manifest.json",
    ]
    assert not (staged.parent.parent / "manifest.json").exists()
    manifest = json.loads((staged / "manifest.json").read_text())
    assert manifest["dataset"] == {"name": "ds", "version": VERSION, "manifest_sha256": sha}


def test_without_a_template_every_image_adopts_its_family_file_and_nothing_is_copied(
    repo, tmp_path, caplog
):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    for image_id, (_, pts) in IMAGES.items():
        put_family_file(fake, image_id, pts)

    with caplog.at_level(logging.INFO, logger="segdata_etl.catalog_datasets"):
        attach(fake, tmp_path, sha, template=None)

    assert "0 to copy, 2 adopted, 0 missing" in caplog.text
    staged = tmp_path / "stage" / DATASET_BUCKET / SET_PREFIX
    assert (staged / "copies.jsonl").read_text() == ""
    index = pq.read_table(staged / "index.parquet").to_pylist()
    assert sorted(r["key"] for r in index) == [
        "features/ds/effnet/a.featurevector",
        "features/ds/effnet/b.featurevector",
    ]
    assert source_calls(fake) == []


def test_without_a_template_the_recorded_command_omits_the_param(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    for image_id, (_, pts) in IMAGES.items():
        put_family_file(fake, image_id, pts)

    attach(fake, tmp_path, sha, template=None)

    staged = tmp_path / "stage" / DATASET_BUCKET / SET_PREFIX
    command = json.loads((staged / "manifest.json").read_text())["etl"]["command"]
    assert "source_template" not in _recorded_params(command)


def test_without_a_template_a_point_hashed_family_file_is_adopted(repo, tmp_path, caplog):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    put_family_file(fake, "a", [(1, 3)])
    put_family_file(fake, "a~pd9606869", IMAGES["a"][1])
    put_family_file(fake, "b", IMAGES["b"][1])

    with caplog.at_level(logging.INFO, logger="segdata_etl.catalog_datasets"):
        attach(fake, tmp_path, sha, template=None)

    assert "0 to copy, 2 adopted, 0 missing" in caplog.text
    staged = tmp_path / "stage" / DATASET_BUCKET / SET_PREFIX
    index = pq.read_table(staged / "index.parquet").to_pylist()
    assert sorted(r["key"] for r in index) == [
        "features/ds/effnet/a~pd9606869.featurevector",
        "features/ds/effnet/b.featurevector",
    ]
    assert source_calls(fake) == []


def test_without_a_template_an_image_lacking_its_point_hashed_file_fails_as_missing(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    put_family_file(fake, "a", [(1, 3)])
    put_family_file(fake, "b", IMAGES["b"][1])

    _refusal(FeatureVectorsMissing, r"1 image.*\['a'\]", fake, tmp_path, sha, template=None)

    assert source_calls(fake) == []


def test_without_a_template_an_image_with_no_family_file_fails_as_missing(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    put_family_file(fake, "a", IMAGES["a"][1])
    seed_vector(fake, "b", IMAGES["b"][1])

    _refusal(FeatureVectorsMissing, r"1 image.*\['b'\]", fake, tmp_path, sha, template=None)

    assert source_calls(fake) == []


def test_without_a_template_allow_missing_stages_the_set_without_the_uncovered_image(
    repo, tmp_path, caplog
):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    put_family_file(fake, "a", IMAGES["a"][1])

    with caplog.at_level(logging.INFO, logger="segdata_etl.catalog_datasets"):
        attach(fake, tmp_path, sha, allow_missing=True, template=None)

    assert "0 to copy, 1 adopted, 1 missing" in caplog.text
    staged = tmp_path / "stage" / DATASET_BUCKET / SET_PREFIX
    index = pq.read_table(staged / "index.parquet").to_pylist()
    assert [r["image_id"] for r in index] == ["a"]
    manifest = json.loads((staged / "manifest.json").read_text())
    assert manifest["stats"] == {"n_images": 1, "n_missing": 1}


def test_a_non_bool_allow_missing_is_refused_before_any_source_call(repo, tmp_path):
    fake = FakeS3()
    sha = publish_version(fake, repo)
    seed_vector(fake, "a", IMAGES["a"][1])

    _refusal(ValueError, r"allow_missing.*'flase'", fake, tmp_path, sha, allow_missing="flase")

    assert source_calls(fake) == []
    assert not (tmp_path / "stage").exists()


@pytest.mark.parametrize(
    ("params", "dense", "error_type", "pattern"),
    [
        ({"extractor_spec": "extractor.json"}, False, ValueError, "is not an absolute path"),
        ({"extractor_spec": None}, False, ValueError, "needs `extractor_spec`"),
        ({"feature_family": None}, False, ValueError, "needs `feature_family`"),
        ({}, True, ValueError, "has no points.parquet"),
    ],
    ids=["relative-spec", "null-spec", "null-family", "no-points"],
)
def test_a_bad_input_is_refused_before_any_source_call_and_stages_nothing(
    repo, tmp_path, params, dense, error_type, pattern
):
    fake = FakeS3()
    sha = publish_version(fake, repo, dense=dense)
    seed_vector(fake, "a", IMAGES["a"][1])

    _refusal(error_type, pattern, fake, tmp_path, sha, **params)

    assert source_calls(fake) == []
    assert not (tmp_path / "stage").exists()
