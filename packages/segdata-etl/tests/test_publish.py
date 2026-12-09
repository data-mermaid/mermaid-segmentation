"""Tests for ``segdata publish``: a staged version uploaded write-once, images then tables then manifest."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from common.test_featurevector import featurevector_bytes
from s3_fake import FakeS3, client_error, crc64nvme, quoted_etag
from uniform.conftest import jpeg_bytes, png_bytes

from segdata_etl import cli, publish
from segdata_etl.common import stage as stage_module
from segdata_etl.common.copy_plan import (
    StagedFile,
    copy_plan,
    stage_bytes,
    write_copies,
    write_plan_uploads,
)
from segdata_etl.common.featurevector import gather_features, stage_features
from segdata_etl.common.stage import StagedVersion, next_free_version, stage_version
from segdata_etl.datasets import mermaid
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import ChecksumMismatch, ExtractorMismatch, PublishRefused
from segdata_spec.git import GitState, RepoState, probe_repo
from segdata_spec.layout import dataset_prefix
from segdata_spec.manifest import (
    ImageStore,
    LabelMapping,
    Manifest,
    Pin,
    SourceInfo,
    dump_manifest,
)
from segdata_spec.schema import (
    IMAGES_SCHEMA,
    LABEL_COUNTS_SCHEMA,
    LABELS_SCHEMA,
    POINTS_SCHEMA,
    DatasetTables,
    count_labels,
)

SRC_BUCKET = "coral-reef-training"
BEFORE = datetime(2026, 8, 1, tzinfo=UTC)
FEATURE_TEMPLATE = f"s3://{SRC_BUCKET}/mermaid/{{image_id}}_featurevector"
FEATURE_FAMILY = "efficientnet-v1"
EXTRACTOR = {
    "class_path": "spacer.EfficientNet",
    "crop_size": 224,
    "feature_dim": 2,
    "weights_uri": "s3://w/effnet.pt",
    "weights_sha256": "0" * 64,
}
RUBBLE = ("aaa", "Rubble", None, None)
ENCRUSTING = ("bbb", "Hard coral", "g2", "Encrusting")
BLOBS = {"i1": png_bytes(8, 6), "i2": png_bytes(12, 9), "i3": jpeg_bytes(5, 5)}
_TABLES = ("images.parquet", "points.parquet", "labels.parquet", "stats/label_counts.parquet")
REPO = RepoState(git=GitState(sha="abcdef1234567", dirty=False), uv_lock_sha256="0" * 64)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "uv.lock").write_bytes(b"lock")
    monkeypatch.setattr("segdata_spec.git.find_repo_root", lambda _start: root)
    git = GitState(sha="abcdef1234567", dirty=False)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _: git)
    monkeypatch.setattr("segdata_spec.git.on_remote", lambda _repo, _sha: True)
    return root


def ann(
    image_id: str,
    point_id: str,
    row: int,
    col: int,
    label: tuple[str, str, str | None, str | None],
) -> dict[str, Any]:
    ba_id, ba_name, gf_id, gf_name = label
    return {
        "id": f"ann-{point_id}",
        "image_id": image_id,
        "point_id": point_id,
        "row": row,
        "col": col,
        "benthic_attribute_id": ba_id,
        "benthic_attribute_name": ba_name,
        "growth_form_id": gf_id,
        "growth_form_name": gf_name,
        "updated_on": BEFORE,
        "region_id": "r1",
        "region_name": "Caribbean",
    }


def seed(fake: FakeS3, rows: list[dict[str, Any]], images: dict[str, bytes]) -> None:
    """Seed the source images and a vector covering every annotated image's points."""
    for image_id, data in images.items():
        fake.put(SRC_BUCKET, f"mermaid/{image_id}.png", data)
    points: dict[str, list[tuple[int, int]]] = {}
    for row in rows:
        points.setdefault(row["image_id"], []).append((row["row"], row["col"]))
    for image_id, image_points in points.items():
        fake.put(SRC_BUCKET, f"mermaid/{image_id}_featurevector", featurevector_bytes(image_points))


def _mermaid_tables(fake: FakeS3, rows: list[dict[str, Any]]) -> DatasetTables:
    """Return the points version tables of ``rows`` over the seeded images."""
    annotations = pd.DataFrame(rows)
    regions = mermaid.first_regions(annotations)
    outcomes = [mermaid.probe_image(fake, i, regions[i]) for i in sorted(regions)]
    images = pa.Table.from_pylist([o.row for o in outcomes], schema=IMAGES_SCHEMA)
    labelled, pairs = mermaid.with_label_ids(annotations)
    points = mermaid.points_table(labelled)
    labels = pa.Table.from_pylist(mermaid._pair_rows(pairs), schema=LABELS_SCHEMA)
    return DatasetTables(
        images=images, points=points, labels=labels, label_counts=count_labels(points)
    )


def _stage_mermaid_version(
    fake: FakeS3, stage: Path, tables: DatasetTables, label_mappings: bytes | None = None
) -> StagedVersion:
    """Stage ``tables`` as a MERMAID points version with its images' copy plan."""
    labels = tables.labels
    staged = stage_version(
        stage,
        repo=probe_repo(Path(mermaid.__file__).resolve().parent),
        client=fake,
        dataset="mermaid",
        kind="points",
        tables=tables,
        image_store=mermaid.IMAGE_STORE,
        etl_command="stage_mermaid",
        source=SourceInfo(type="mermaid-confirmed-annotations", uri="s3://src/a", revision="r1"),
        label_mapping=LabelMapping(
            source="identity",
            sha256="0" * 64,
            n_labels=labels.num_rows,
            n_mapped=labels.num_rows,
        ),
        dropped=None,
        taxonomy=None,
        label_mappings=label_mappings,
    )
    plan = copy_plan(
        tables.images.to_pylist(),
        src_bucket=SRC_BUCKET,
        src_key=mermaid._source_key,
        dst_prefix=mermaid.IMAGE_PREFIX,
    )
    write_copies(stage, dataset_prefix("mermaid", staged.version), plan)
    return staged


def _stage_mermaid_features(
    fake: FakeS3, stage: Path, pin: Pin, tables: DatasetTables, *, allow_missing: bool
) -> None:
    """Stage feature set ``FEATURE_FAMILY`` of ``pin``, holding ``tables``, from the seeded vectors."""
    assert tables.points is not None
    gathered = gather_features(
        fake,
        tables.images,
        tables.points,
        FEATURE_TEMPLATE,
        image_store=mermaid.IMAGE_STORE,
        family=FEATURE_FAMILY,
        feature_dim=2,
        workers=2,
        allow_missing=allow_missing,
    )
    stage_features(
        stage,
        gathered,
        dataset_dirs=(stage,),
        dataset=pin,
        family=FEATURE_FAMILY,
        extractor=EXTRACTOR,
        allow_missing=allow_missing,
        command="stage_mermaid",
        repo=probe_repo(Path(mermaid.__file__).resolve().parent),
    )


def stage_mermaid(
    tmp_path: Path,
    *,
    features: bool = False,
    allow_missing: bool = False,
    drop_vector: str | None = None,
    label_mappings: bytes | None = None,
) -> tuple[FakeS3, Path, str]:
    """Stage a mermaid version; the returned fake holds the sources and nothing else.

    With ``features`` a feature set is staged with it. ``drop_vector`` names an image whose source
    vector is deleted first; ``allow_missing`` lets the set leave that image out.
    """
    fake = FakeS3()
    rows = [
        ann("i1", "p1", 10, 20, ENCRUSTING),
        ann("i2", "p2", 1, 2, RUBBLE),
        ann("i3", "p3", 7, 8, RUBBLE),
    ]
    seed(fake, rows, BLOBS)
    if drop_vector is not None:
        del fake.objects[(SRC_BUCKET, f"mermaid/{drop_vector}_featurevector")]
    stage = tmp_path / "stage"
    tables = _mermaid_tables(fake, rows)
    staged = _stage_mermaid_version(fake, stage, tables, label_mappings)
    if features:
        pin = Pin(name="mermaid", version=staged.version, manifest_sha256=staged.sha256)
        _stage_mermaid_features(fake, stage, pin, tables, allow_missing=allow_missing)
    fake.calls.clear()
    return fake, stage, staged.version


def version_dir(stage: Path, dataset: str, version: str) -> Path:
    return stage / DATASET_BUCKET / "datasets" / dataset / version


def run_publish(client: Any, stage: Path, version: str, dataset: str = "mermaid") -> None:
    publish.publish(client, stage_dir=stage, dataset=dataset, version=version, workers=2)


def writes(fake: FakeS3) -> list[tuple[str, str, str, dict[str, Any]]]:
    return [c for c in fake.calls if c[0] in ("put", "copy")]


def test_images_precede_tables_and_the_manifest_is_the_last_put(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)

    run_publish(fake, stage, version)

    log = writes(fake)
    prefix = f"datasets/mermaid/{version}/"
    kinds = [(op, key.startswith(prefix)) for op, _, key, _ in log]
    assert kinds == [("copy", False)] * 3 + [("put", True)] * 5
    assert log[-1][2] == prefix + "manifest.json"
    assert {k for _, _, k, _ in log[3:-1]} == {prefix + t for t in _TABLES}
    assert all(kwargs["IfNoneMatch"] == "*" for _, _, _, kwargs in log)
    assert all(b == DATASET_BUCKET for _, b, _, _ in log)
    assert {kw["StorageClass"] for op, _, _, kw in log if op == "copy"} == {"INTELLIGENT_TIERING"}
    published = fake.objects[(DATASET_BUCKET, prefix + "manifest.json")]
    assert published == (version_dir(stage, "mermaid", version) / "manifest.json").read_bytes()
    assert (DATASET_BUCKET, prefix + "copies.jsonl") not in fake.objects
    for image_id, data in BLOBS.items():
        (key,) = [k for b, k in fake.objects if k.startswith(f"images/mermaid/{image_id}.")]
        assert fake.objects[(DATASET_BUCKET, key)] == data


def test_a_staged_label_mappings_file_publishes_with_its_bytes_before_the_manifest(repo, tmp_path):  # noqa: F811
    payload = b'{"mapping": "bytes"}'
    fake, stage, version = stage_mermaid(tmp_path, label_mappings=payload)

    run_publish(fake, stage, version)

    prefix = f"datasets/mermaid/{version}/"
    keys = [key for _, _, key, _ in writes(fake)]
    assert fake.objects[(DATASET_BUCKET, prefix + "label_mappings.json")] == payload
    assert keys.index(prefix + "label_mappings.json") < keys.index(prefix + "manifest.json")
    assert keys[-1] == prefix + "manifest.json"


def test_rerun_with_label_mappings_already_present_and_identical_completes(repo, tmp_path):  # noqa: F811
    payload = b'{"mapping": "bytes"}'
    fake, stage, version = stage_mermaid(tmp_path, label_mappings=payload)
    key = f"datasets/mermaid/{version}/label_mappings.json"
    fake.put(DATASET_BUCKET, key, payload)

    run_publish(fake, stage, version)

    assert (DATASET_BUCKET, f"datasets/mermaid/{version}/manifest.json") in fake.objects
    assert fake.objects[(DATASET_BUCKET, key)] == payload


def test_staged_features_publish_after_the_dataset_manifest(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path, features=True)

    run_publish(fake, stage, version)

    prefix = f"datasets/mermaid/{version}/"
    set_prefix = f"{prefix}features/efficientnet-v1/"
    log = [(op, key) for op, _, key, _ in writes(fake)]
    assert [op for op, _ in log[:3]] == ["copy"] * 3
    assert all(key.startswith("images/mermaid/") for _, key in log[:3])
    assert {key for _, key in log[3:7]} == {prefix + t for t in _TABLES}
    assert log[7:9] == [
        ("put", prefix + "manifest.json"),
        ("put", "features/mermaid/efficientnet-v1/_extractor_spec.json"),
    ]
    assert sorted(key for _, key in log[9:12]) == [
        f"features/mermaid/efficientnet-v1/{i}.featurevector" for i in ("i1", "i2", "i3")
    ]
    assert log[12:] == [
        ("put", set_prefix + "index.parquet"),
        ("put", set_prefix + "manifest.json"),
    ]
    feature_copies = [c for c in fake.copy_calls if c["Key"].startswith("features/")]
    assert {c["StorageClass"] for c in feature_copies} == {"STANDARD"}
    set_manifest = json.loads(fake.objects[(DATASET_BUCKET, set_prefix + "manifest.json")])
    dataset_manifest = fake.objects[(DATASET_BUCKET, prefix + "manifest.json")]
    assert (
        set_manifest["dataset"]["manifest_sha256"] == hashlib.sha256(dataset_manifest).hexdigest()
    )
    assert set_manifest["stats"] == {"n_images": 3, "n_missing": 0}
    assert set_manifest == json.loads(
        (version_dir(stage, "mermaid", version) / FAMILY_DIR / "manifest.json").read_bytes()
    )
    spec = fake.objects[(DATASET_BUCKET, SPEC_KEY)]
    assert json.loads(spec) == set_manifest["extractor"]


SPEC_KEY = "features/mermaid/efficientnet-v1/_extractor_spec.json"
FAMILY_DIR = "features/efficientnet-v1"
FEATURE_PLAN = f"{FAMILY_DIR}/copies.jsonl"


def test_stored_extractor_spec_of_another_identity_refuses_before_any_write(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    staged = version_dir(stage, "mermaid", version) / FAMILY_DIR / "manifest.json"
    stored = {**json.loads(staged.read_text())["extractor"], "weights_sha256": "1" * 64}
    fake.put(DATASET_BUCKET, SPEC_KEY, json.dumps(stored).encode())

    with pytest.raises(ExtractorMismatch, match="weights_sha256"):
        run_publish(fake, stage, version)

    assert writes(fake) == []


def test_rerun_after_a_failed_feature_publish_completes_only_the_feature_set(repo, tmp_path):  # noqa: F811
    class FailsSetIndexPut(FakeS3):
        failed = False

        def put_object(self, **kwargs: Any) -> dict[str, Any]:
            set_index = kwargs["Key"].endswith("/features/efficientnet-v1/index.parquet")
            if set_index and not self.failed:
                self.failed = True
                raise client_error("InternalError", 500, "PutObject")
            return super().put_object(**kwargs)

    fake, stage, version = stage_mermaid(tmp_path, features=True)
    flaky = FailsSetIndexPut(**{k: getattr(fake, k) for k in ("objects", "crcs", "etags")})
    with pytest.raises(Exception, match="InternalError"):
        run_publish(flaky, stage, version)
    set_manifest = (
        DATASET_BUCKET,
        f"datasets/mermaid/{version}/features/efficientnet-v1/manifest.json",
    )
    assert set_manifest not in flaky.objects
    flaky.calls.clear()

    run_publish(flaky, stage, version)

    assert set_manifest in flaky.objects
    written = [key for _, _, key, _ in writes(flaky)]
    assert not [
        k
        for k in written
        if k.startswith(("images/", f"datasets/mermaid/{version}/")) and "/features/" not in k
    ]
    assert written[-1] == set_manifest[1]


def test_rerun_after_a_completed_feature_publish_refuses_as_already_published(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    run_publish(fake, stage, version)
    fake.calls.clear()

    with pytest.raises(PublishRefused, match="already published"):
        run_publish(fake, stage, version)

    assert writes(fake) == []


def test_published_set_manifest_with_other_bytes_refuses_before_any_write(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    fake.put(DATASET_BUCKET, f"datasets/mermaid/{version}/{FAMILY_DIR}/manifest.json", b"{}")

    with pytest.raises(PublishRefused, match="already published.*other bytes"):
        run_publish(fake, stage, version)

    assert writes(fake) == []


def test_family_folder_without_its_manifest_refuses_before_any_s3_call(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    (version_dir(stage, "mermaid", version) / FAMILY_DIR / "manifest.json").unlink()

    with pytest.raises(PublishRefused, match="not fully staged"):
        run_publish(fake, stage, version)

    assert fake.calls == []


def test_allow_missing_build_publishes_a_set_recording_the_missing_image(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(
        tmp_path, allow_missing=True, features=True, drop_vector="i2"
    )

    run_publish(fake, stage, version)

    key = f"datasets/mermaid/{version}/{FAMILY_DIR}/manifest.json"
    assert json.loads(fake.objects[(DATASET_BUCKET, key)])["stats"] == {
        "n_images": 2,
        "n_missing": 1,
    }


def test_staged_index_that_differs_from_its_set_manifest_refuses_before_any_write(
    repo,  # noqa: F811
    tmp_path,
):
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    index_path = version_dir(stage, "mermaid", version) / FAMILY_DIR / "index.parquet"
    index = pq.read_table(index_path)
    pq.write_table(index.filter(pc.not_equal(index["image_id"], "i2")), index_path)

    with pytest.raises(ChecksumMismatch, match="index.parquet"):
        run_publish(fake, stage, version)

    assert writes(fake) == []


def _drop_first_line(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return lines[1:]


def test_published_manifest_refuses_before_any_write(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    key = f"datasets/mermaid/{version}/manifest.json"
    fake.put(DATASET_BUCKET, key, b"{}")
    fake.calls.clear()

    with pytest.raises(PublishRefused, match="already published"):
        run_publish(fake, stage, version)

    assert [(op, k) for op, _, k, _ in fake.calls] == [("head", key), ("get", key)]


def test_staged_table_that_no_longer_matches_the_manifest_refuses_with_no_writes(
    repo,  # noqa: F811
    tmp_path,
):
    fake, stage, version = stage_mermaid(tmp_path)
    table = version_dir(stage, "mermaid", version) / "points.parquet"
    table.write_bytes(table.read_bytes() + b"x")

    with pytest.raises(ChecksumMismatch, match="points.parquet"):
        run_publish(fake, stage, version)

    assert fake.calls == []


def rewrite_plan(stage: Path, version: str, edit, name: str = "copies.jsonl") -> None:
    path = version_dir(stage, "mermaid", version) / name
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(line) + "\n" for line in edit(lines)))


def stage_uploads(fake: FakeS3, stage: Path, version: str) -> dict[str, bytes]:
    """Turn the staged copy plan into an upload plan of the same image bytes; return key to bytes."""
    uploads: dict[str, bytes] = {}
    for line in copy_destinations(stage, version):
        data = fake.objects[(line["src_bucket"], line["src_key"])]
        stage_bytes(stage, line["dst_key"], data)
        uploads[line["dst_key"]] = data
    files = [StagedFile(k, len(d), crc64nvme(d), "image/png") for k, d in uploads.items()]
    write_plan_uploads(stage, dataset_prefix("mermaid", version), files)
    (version_dir(stage, "mermaid", version) / "copies.jsonl").unlink()
    fake.calls.clear()
    return uploads


def test_staged_uploads_put_the_image_bytes_before_the_tables_and_the_manifest(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    uploads = stage_uploads(fake, stage, version)

    run_publish(fake, stage, version)

    log = writes(fake)
    prefix = f"datasets/mermaid/{version}/"
    assert [(op, key.startswith(prefix)) for op, _, key, _ in log] == (
        [("put", False)] * 3 + [("put", True)] * 5
    )
    assert log[-1][2] == prefix + "manifest.json"
    assert {kw["StorageClass"] for _, _, k, kw in log[:3]} == {"INTELLIGENT_TIERING"}
    for key, data in uploads.items():
        assert fake.objects[(DATASET_BUCKET, key)] == data
    assert (DATASET_BUCKET, prefix + "uploads.jsonl") not in fake.objects


def test_rerun_after_a_partial_upload_run_completes(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    uploads = stage_uploads(fake, stage, version)
    for key, data in list(uploads.items())[:2]:
        fake.put(DATASET_BUCKET, key, data)

    run_publish(fake, stage, version)

    assert (DATASET_BUCKET, f"datasets/mermaid/{version}/manifest.json") in fake.objects
    assert all(fake.objects[(DATASET_BUCKET, k)] == d for k, d in uploads.items())


def test_an_upload_destination_holding_other_bytes_refuses_before_any_write(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    taken = next(iter(stage_uploads(fake, stage, version)))
    fake.put(DATASET_BUCKET, taken, b"other bytes")
    fake.calls.clear()

    with pytest.raises(PublishRefused, match=taken):
        run_publish(fake, stage, version)

    assert writes(fake) == []


def test_an_upload_whose_bytes_do_not_hash_to_the_row_etag_refuses_before_any_write(
    repo,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    fake, stage, version = stage_mermaid(tmp_path)
    stage_uploads(fake, stage, version)
    real = publish._image_expectations

    def wrong_etags(images, prefix):
        return {
            key: publish._Expected('"' + "0" * 32 + '"', e.size, e.crc64nvme)
            for key, e in real(images, prefix).items()
        }

    monkeypatch.setattr(publish, "_image_expectations", wrong_etags)

    with pytest.raises(PublishRefused, match="does not match the plan"):
        run_publish(fake, stage, version)

    assert writes(fake) == []


def test_a_staged_file_changed_after_the_preflight_refuses_before_its_put(
    repo,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    fake, stage, version = stage_mermaid(tmp_path)
    uploads = stage_uploads(fake, stage, version)
    real = publish._plan_steps
    victim = next(iter(uploads))

    def plan_then_tamper(*args, **kwargs):
        steps = real(*args, **kwargs)
        for step in steps:
            if step.dst_key == victim:
                step.local_path.write_bytes(uploads[victim] + b"x")
        return steps

    monkeypatch.setattr(publish, "_plan_steps", plan_then_tamper)

    with pytest.raises(PublishRefused, match="changed since the preflight"):
        run_publish(fake, stage, version)

    assert (DATASET_BUCKET, victim) not in fake.objects
    assert (DATASET_BUCKET, f"datasets/mermaid/{version}/manifest.json") not in fake.objects


def test_a_staged_manifest_listing_an_unknown_file_refuses_before_any_s3_call(
    repo,  # noqa: F811
    tmp_path,
):
    fake, stage, version = stage_mermaid(tmp_path)
    path = version_dir(stage, "mermaid", version) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"]["extra.json"] = next(iter(manifest["files"].values()))
    path.write_text(json.dumps(manifest))

    with pytest.raises(PublishRefused, match="extra.json"):
        run_publish(fake, stage, version)

    assert fake.calls == []


def test_an_upload_key_absent_from_images_parquet_refuses_before_any_write(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    stage_uploads(fake, stage, version)

    def stray(lines):
        lines[0]["dst_key"] = "images/mermaid/not-in-the-table.png"
        return lines

    rewrite_plan(stage, version, stray, name="uploads.jsonl")

    with pytest.raises(PublishRefused, match="not in it"):
        run_publish(fake, stage, version)

    assert fake.calls == []


@pytest.mark.parametrize(
    ("field", "edit_value"),
    [("size", lambda v: v + 1)],
)
def test_plan_line_disagreeing_with_images_parquet_refuses_at_preflight(
    repo,  # noqa: F811
    tmp_path,
    field,
    edit_value,
):
    fake, stage, version = stage_mermaid(tmp_path)

    def edit(lines):
        lines[0][field] = edit_value(lines[0][field])
        return lines

    rewrite_plan(stage, version, edit)

    with pytest.raises(PublishRefused, match="images.parquet"):
        run_publish(fake, stage, version)

    assert fake.calls == []


def test_rerun_after_a_crash_finds_the_images_present_and_writes_the_manifest(repo, tmp_path):  # noqa: F811
    class FailsFirstTable(FakeS3):
        failed = False

        def put_object(self, **kwargs: Any) -> dict[str, Any]:
            if kwargs["Key"].endswith(".parquet") and not self.failed:
                self.failed = True
                raise client_error("InternalError", 500, "PutObject")
            return super().put_object(**kwargs)

    fake, stage, version = stage_mermaid(tmp_path)
    flaky = FailsFirstTable(**{k: getattr(fake, k) for k in ("objects", "crcs", "etags")})

    with pytest.raises(Exception, match="InternalError"):
        run_publish(flaky, stage, version)
    manifest_key = (DATASET_BUCKET, f"datasets/mermaid/{version}/manifest.json")
    assert manifest_key not in flaky.objects
    flaky.calls.clear()

    run_publish(flaky, stage, version)

    assert manifest_key in flaky.objects
    assert len(flaky.ops("copy")) == 3
    assert flaky.ops("put")[-1][2] == manifest_key[1]


def test_cli_dispatches_to_publish_with_its_flags(monkeypatch, tmp_path):
    seen: dict[str, Any] = {}

    def fake_publish(client: Any, **kwargs: Any) -> None:
        seen.update(kwargs, client=client)

    client = object()
    monkeypatch.setattr(publish, "publish", fake_publish)
    pool_workers: list[Any] = []

    def make_client(**kw: Any) -> object:
        pool_workers.append(kw.get("workers"))
        return client

    monkeypatch.setattr(cli, "make_s3_client", make_client)

    code = cli.main(
        [
            "publish",
            "--stage-dir",
            str(tmp_path),
            "--dataset",
            "d",
            "--version",
            "v",
            "--workers",
            "3",
        ]
    )

    assert code == 0
    assert seen == {
        "client": client,
        "stage_dir": tmp_path,
        "dataset": "d",
        "version": "v",
        "workers": 3,
    }
    assert pool_workers == [3]


def copy_destinations(stage: Path, version: str) -> list[dict[str, Any]]:
    path = version_dir(stage, "mermaid", version) / "copies.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def assert_only_heads(fake: FakeS3) -> None:
    """Preflight read nothing but HEADs."""
    assert {op for op, *_ in fake.calls} == {"head"}


def test_planned_copy_key_holding_other_bytes_refuses_with_only_heads(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    taken = copy_destinations(stage, version)[0]["dst_key"]
    fake.put(DATASET_BUCKET, taken, b"other bytes")
    fake.calls.clear()

    with pytest.raises(PublishRefused, match=taken):
        run_publish(fake, stage, version)

    assert_only_heads(fake)
    assert all(c[3].get("ChecksumMode") == "ENABLED" for c in fake.ops("head")[1:])


def plant_same_length(fake: FakeS3, key: str, data: bytes, differs: str) -> None:
    """Seed ``key`` with ``data`` minus a flipped byte, so the size matches the plan.

    ``differs`` names the fingerprint that catches it: ``etag`` keeps the planned CRC and
    ``crc`` keeps the planned ETag.
    """
    flipped = bytes([data[0] ^ 1]) + data[1:]
    fake.put(DATASET_BUCKET, key, flipped, etag=quoted_etag(data) if differs == "crc" else None)
    if differs == "etag":
        fake.crcs[(DATASET_BUCKET, key)] = crc64nvme(data)


@pytest.mark.parametrize("differs", ["etag", "crc"])
def test_planned_copy_key_holding_same_length_other_bytes_refuses_with_only_heads(
    repo,  # noqa: F811
    tmp_path,
    differs,
):
    fake, stage, version = stage_mermaid(tmp_path)
    line = copy_destinations(stage, version)[0]
    plant_same_length(
        fake, line["dst_key"], fake.objects[(line["src_bucket"], line["src_key"])], differs
    )
    fake.calls.clear()

    with pytest.raises(PublishRefused, match=line["dst_key"]):
        run_publish(fake, stage, version)

    assert_only_heads(fake)


def test_table_key_holding_other_bytes_refuses_with_only_heads(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    taken = f"datasets/mermaid/{version}/images.parquet"
    staged = (version_dir(stage, "mermaid", version) / "images.parquet").read_bytes()
    fake.put(DATASET_BUCKET, taken, staged[:-1] + bytes([staged[-1] ^ 1]))
    fake.calls.clear()

    with pytest.raises(PublishRefused, match=taken):
        run_publish(fake, stage, version)

    assert_only_heads(fake)
    assert all(c[3].get("ChecksumMode") == "ENABLED" for c in fake.ops("head")[1:])


def test_half_uploaded_version_counts_as_taken_yet_publish_resumes_it(repo, tmp_path, monkeypatch):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    prefix = f"datasets/mermaid/{version}/"
    staged_images = (version_dir(stage, "mermaid", version) / "images.parquet").read_bytes()
    fake.put(DATASET_BUCKET, prefix + "images.parquet", staged_images)

    day, sha = version.split("-", 1)
    staged_day = datetime.strptime(day, "%Y%m%d").replace(tzinfo=UTC)  # noqa: DTZ007
    monkeypatch.setattr(stage_module, "datetime", SimpleNamespace(now=lambda tz: staged_day))
    free = next_free_version(
        tmp_path / "empty",
        DATASET_BUCKET,
        partial(dataset_prefix, "mermaid"),
        git_sha=sha,
        client=fake,
    )
    assert free == f"{version}-2"
    run_publish(fake, stage, version)

    assert (DATASET_BUCKET, prefix + "manifest.json") in fake.objects


def test_zero_image_version_refuses_with_no_writes(tmp_path):
    fake = FakeS3()
    stage = tmp_path / "stage"
    staged = stage_version(
        stage,
        repo=REPO,
        client=fake,
        dataset="empty",
        kind="points",
        tables=DatasetTables(
            images=IMAGES_SCHEMA.empty_table(),
            points=POINTS_SCHEMA.empty_table(),
            labels=LABELS_SCHEMA.empty_table(),
            label_counts=LABEL_COUNTS_SCHEMA.empty_table(),
        ),
        image_store=ImageStore(bucket=DATASET_BUCKET, prefix="images/empty/", owner="segdata"),
        etl_command="test",
        source=SourceInfo(type="test", uri="s3://src/", revision="r1"),
        label_mapping=None,
        dropped=None,
        taxonomy=None,
    )
    fake.calls.clear()

    with pytest.raises(PublishRefused, match="no images"):
        run_publish(fake, stage, staged.version, dataset="empty")

    assert writes(fake) == []


def stage_tables_only(tmp_path: Path) -> tuple[FakeS3, Path, str, dict[str, Any]]:
    """Stage a mermaid version without plan files, its images already in its image store."""
    fake, stage, version = stage_mermaid(tmp_path)
    store = json.loads((version_dir(stage, "mermaid", version) / "manifest.json").read_bytes())[
        "image_store"
    ]
    for line in copy_destinations(stage, version):
        data = fake.objects[(line["src_bucket"], line["src_key"])]
        fake.put(store["bucket"], line["dst_key"], data)
    (version_dir(stage, "mermaid", version) / "copies.jsonl").unlink()
    fake.calls.clear()
    return fake, stage, version, store


def test_tables_only_version_writes_tables_then_the_manifest(
    repo,  # noqa: F811
    tmp_path,
):
    fake, stage, version, _ = stage_tables_only(tmp_path)

    run_publish(fake, stage, version)

    prefix = f"datasets/mermaid/{version}/"
    log = writes(fake)
    assert [op for op, *_ in log] == ["put"] * 5
    assert {k for _, _, k, _ in log[:-1]} == {prefix + t for t in _TABLES}
    assert log[-1][2] == prefix + "manifest.json"


TAXONOMY_KEY = "taxonomy/mermaid-benthic/20261124-e6abfad/manifest.json"
TAXONOMY_BYTES = b'{"published": "taxonomy"}'


def pin_taxonomy(stage: Path, version: str, sha: str) -> None:
    """Rewrite the staged manifest so it pins the taxonomy ``sha``."""
    path = version_dir(stage, "mermaid", version) / "manifest.json"
    pin = Pin(name="mermaid-benthic", version="20261124-e6abfad", manifest_sha256=sha)
    manifest = Manifest.model_validate_json(path.read_bytes())
    path.write_bytes(dump_manifest(manifest.model_copy(update={"taxonomy": pin})))


def test_a_pinned_taxonomy_absent_from_the_bucket_refuses_with_no_writes(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    pin_taxonomy(stage, version, hashlib.sha256(TAXONOMY_BYTES).hexdigest())

    with pytest.raises(PublishRefused, match="not published"):
        run_publish(fake, stage, version)

    assert writes(fake) == []


def test_a_pinned_taxonomy_published_with_its_sha_lets_the_publish_proceed(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    fake.put(DATASET_BUCKET, TAXONOMY_KEY, TAXONOMY_BYTES)
    pin_taxonomy(stage, version, hashlib.sha256(TAXONOMY_BYTES).hexdigest())
    fake.calls.clear()

    run_publish(fake, stage, version)

    assert (DATASET_BUCKET, f"datasets/mermaid/{version}/manifest.json") in fake.objects


def stage_carried(tmp_path: Path) -> tuple[FakeS3, Path, str, str]:
    """Stage a mermaid version whose plan omits image i2, which is already in its image store.

    Returns the fake, the stage dir, the version and the carried key.
    """
    fake, stage, version = stage_mermaid(tmp_path)
    store = json.loads((version_dir(stage, "mermaid", version) / "manifest.json").read_bytes())[
        "image_store"
    ]
    line = next(entry for entry in copy_destinations(stage, version) if "/i2." in entry["dst_key"])
    fake.put(store["bucket"], line["dst_key"], fake.objects[(line["src_bucket"], line["src_key"])])
    rewrite_plan(
        stage, version, lambda lines: [x for x in lines if x["dst_key"] != line["dst_key"]]
    )
    fake.calls.clear()
    return fake, stage, version, line["dst_key"]


def test_a_carried_key_is_headed_in_the_image_store_and_never_copied(repo, tmp_path):  # noqa: F811
    fake, stage, version, carried = stage_carried(tmp_path)

    run_publish(fake, stage, version)

    assert sorted(call["Key"] for call in fake.copy_calls) == sorted(
        line["dst_key"] for line in copy_destinations(stage, version)
    )
    assert carried not in {call["Key"] for call in fake.copy_calls}
    assert ("head", DATASET_BUCKET, carried) in [(op, b, k) for op, b, k, _ in fake.calls]
    assert fake.puts[-1] == f"datasets/mermaid/{version}/manifest.json"


@pytest.mark.parametrize("fault", ["missing", "etag"])
def test_a_carried_key_absent_or_changed_refuses_before_any_write(repo, tmp_path, fault):  # noqa: F811
    fake, stage, version, carried = stage_carried(tmp_path)
    location = (DATASET_BUCKET, carried)
    planned_etag = fake.etag(*location)
    if fault == "missing":
        del fake.objects[location]
    elif fault == "etag":
        fake.etags[location] = quoted_etag(b"other")
    elif fault == "size":
        planned_crc = fake.crc(*location)
        fake.objects[location] += b"x"
        fake.etags[location] = planned_etag
        fake.crcs[location] = planned_crc
    else:
        fake.crcs[location] = crc64nvme(b"other")

    with pytest.raises(PublishRefused, match=carried):
        run_publish(fake, stage, version)

    assert writes(fake) == []


def test_a_stage_holding_only_a_feature_set_publishes_it_against_the_published_dataset(
    repo,  # noqa: F811
    tmp_path,
):
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    run_publish(fake, stage, version)
    set_key = f"datasets/mermaid/{version}/{FAMILY_DIR}/manifest.json"
    del fake.objects[(DATASET_BUCKET, set_key)]
    folder = version_dir(stage, "mermaid", version)
    for name in ("manifest.json", "copies.jsonl", *_TABLES):
        (folder / name).unlink()
    fake.calls.clear()

    run_publish(fake, stage, version)

    assert [key for _, _, key, _ in writes(fake)][-1] == set_key
    assert not [k for _, _, k, _ in writes(fake) if k.startswith("images/")]


def test_a_stage_holding_only_a_feature_set_of_an_unpublished_dataset_refuses(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    (version_dir(stage, "mermaid", version) / "manifest.json").unlink()

    with pytest.raises(PublishRefused, match="is not published"):
        run_publish(fake, stage, version)

    assert writes(fake) == []


def test_an_index_key_no_copy_names_is_carried_when_the_family_holds_it(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    lines = [
        json.loads(line)
        for line in (version_dir(stage, "mermaid", version) / FEATURE_PLAN).read_text().splitlines()
    ]
    first = lines[0]
    fake.put(
        DATASET_BUCKET, first["dst_key"], fake.objects[(first["src_bucket"], first["src_key"])]
    )
    rewrite_plan(stage, version, _drop_first_line, name=FEATURE_PLAN)
    fake.calls.clear()

    run_publish(fake, stage, version)

    assert first["dst_key"] not in {c["Key"] for c in fake.copy_calls}
    set_key = f"datasets/mermaid/{version}/{FAMILY_DIR}/manifest.json"
    assert (DATASET_BUCKET, set_key) in fake.objects


def _as_v3(manifest: dict[str, Any]) -> None:
    manifest["schema_version"] = 3
    del manifest["parents"]
    manifest["pool"] = "mermaid"
    manifest["ingests"] = [{"group": "g", "ingest_id": "20261101-0000000", "sha256": "0" * 64}]
    manifest["labels_ingest"] = {"ingest_id": "20261101-0000000", "sha256": "0" * 64}
    manifest["selection"] = {
        "path": "configs/datasets/mermaid.yaml",
        "git_sha": "0",
        "sha256": "0" * 64,
        "policy": "latest",
    }


def _as_v2(manifest: dict[str, Any]) -> None:
    _as_v3(manifest)
    manifest["schema_version"] = 2
    manifest["labels_ingest"] = manifest["labels_ingest"]["ingest_id"]


@pytest.mark.parametrize(("schema_version", "rewrite"), [(2, _as_v2), (3, _as_v3)])
def test_a_version_other_than_schema_1_is_refused_before_any_write(
    repo,  # noqa: F811
    tmp_path,
    schema_version,
    rewrite,
):
    fake, stage, version = stage_mermaid(tmp_path)
    path = version_dir(stage, "mermaid", version) / "manifest.json"
    manifest = json.loads(path.read_bytes())
    rewrite(manifest)
    path.write_text(json.dumps(manifest))

    with pytest.raises(PublishRefused, match=f"schema_version {schema_version}"):
        run_publish(fake, stage, version)

    assert writes(fake) == []


@pytest.mark.parametrize(
    ("target", "message"),
    [
        (["--dataset", "d"], "--version is required with --dataset or --taxonomy"),
        (["--taxonomy", "t"], "--version is required with --dataset or --taxonomy"),
    ],
)
def test_cli_publish_version_misuse_is_a_usage_error(
    monkeypatch, tmp_path, capsys, target, message
):
    monkeypatch.setattr(cli, "make_s3_client", lambda **_kw: pytest.fail("no client is built"))

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["publish", *target, "--stage-dir", str(tmp_path)])

    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err


def set_etl(manifest_path: Path, **fields: Any) -> None:
    """Overwrite fields of a staged manifest's ``etl`` block."""
    manifest = json.loads(manifest_path.read_text())
    manifest["etl"].update(fields)
    manifest_path.write_text(json.dumps(manifest))


def _unit_manifest(stage: Path, version: str, unit: str) -> Path:
    base = version_dir(stage, "mermaid", version)
    return (
        base / "manifest.json"
        if unit == "dataset"
        else base / "features" / FEATURE_FAMILY / "manifest.json"
    )


@pytest.mark.parametrize("unit", ["dataset", "feature set"])
def test_a_unit_staged_from_a_dirty_tree_refuses_before_any_write(repo, tmp_path, unit):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path, features=unit == "feature set")
    set_etl(_unit_manifest(stage, version, unit), git_dirty=True)

    with pytest.raises(PublishRefused, match=f"{unit}.*{version}.*dirty"):
        run_publish(fake, stage, version)

    assert writes(fake) == []


@pytest.mark.parametrize("unit", ["dataset", "feature set"])
def test_a_unit_staged_at_a_sha_on_no_remote_branch_refuses_before_any_write(
    repo,  # noqa: F811
    tmp_path,
    monkeypatch,
    unit,
):
    fake, stage, version = stage_mermaid(tmp_path, features=unit == "feature set")
    set_etl(_unit_manifest(stage, version, unit), git_sha="deadbee")
    monkeypatch.setattr("segdata_spec.git.on_remote", lambda _repo, sha: sha != "deadbee")

    with pytest.raises(PublishRefused, match=f"{unit}.*deadbee.*remote"):
        run_publish(fake, stage, version)

    assert writes(fake) == []


def test_a_published_dataset_at_a_sha_on_no_remote_branch_does_not_block_its_feature_set(
    repo,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    family_dir = _unit_manifest(stage, version, "feature set").parent
    parked = family_dir.rename(tmp_path / "parked")
    run_publish(fake, stage, version)
    parked.rename(family_dir)
    set_etl(_unit_manifest(stage, version, "feature set"), git_sha="feedbee")
    monkeypatch.setattr("segdata_spec.git.on_remote", lambda _repo, sha: sha == "feedbee")

    run_publish(fake, stage, version)

    set_manifest = f"datasets/mermaid/{version}/features/{FEATURE_FAMILY}/manifest.json"
    assert (DATASET_BUCKET, set_manifest) in fake.objects
