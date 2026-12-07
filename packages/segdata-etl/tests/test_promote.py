"""Tests for ``segdata promote``: a staged version uploaded write-once, images then tables then manifest."""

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
from botocore.exceptions import ClientError
from common.test_featurevector import featurevector_bytes
from pool.test_seed import dense_images_table, label_counts_table, mask_bytes
from pool.test_stage import REPO as POOL_REPO
from pool.test_stage import SOURCE as POOL_SOURCE
from pool.test_stage import image_bytes, labels_table, part_tables, stage_spec_part
from s3_fake import FakeS3, client_error, crc64nvme, quoted_etag
from uniform.conftest import jpeg_bytes, png_bytes

from segdata_etl import cli, promote
from segdata_etl.common import stage as stage_module
from segdata_etl.common.copy_plan import StagedFile, copy_plan, stage_bytes, write_copies
from segdata_etl.common.featurevector import gather_features, stage_features
from segdata_etl.common.stage import StagedVersion, next_free_version, stage_version
from segdata_etl.datasets import mermaid
from segdata_etl.pool.ingest import split_by_group, stage_ingest
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import ChecksumMismatch, ExtractorMismatch, PublishRefused
from segdata_spec.git import GitState, publishable_repo
from segdata_spec.layout import dataset_prefix
from segdata_spec.manifest import (
    ImageStore,
    IngestRef,
    LabelMapping,
    Manifest,
    Pin,
    RegistryRef,
    Selection,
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
from segdata_spec.stage import stage_registry as spec_stage_registry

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


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "uv.lock").write_bytes(b"lock")
    monkeypatch.setattr("segdata_spec.git.find_repo_root", lambda _start: root)
    git = GitState(sha="abcdef1234567", dirty=False, pushed=True)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _: git)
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
    outcomes = [mermaid.probe_image(fake, i, regions[i], {}) for i in sorted(regions)]
    images = pa.Table.from_pylist([o.row for o in outcomes], schema=IMAGES_SCHEMA)
    labelled, pairs = mermaid.with_label_ids(annotations, {})
    points = mermaid.points_table(labelled)
    labels = mermaid.registry_labels(None, pairs)
    return DatasetTables(
        images=images, points=points, labels=labels, label_counts=count_labels(points)
    )


def _stage_mermaid_version(fake: FakeS3, stage: Path, tables: DatasetTables) -> StagedVersion:
    """Stage ``tables`` as a MERMAID points version, with the copy plan of its images."""
    labels = tables.labels
    staged = stage_version(
        stage,
        repo=publishable_repo(Path(mermaid.__file__).resolve().parent),
        client=fake,
        dataset="mermaid",
        kind="points",
        tables=tables,
        image_store=mermaid.IMAGE_STORE,
        etl_command="stage_mermaid",
        source=SourceInfo(type="mermaid-confirmed-annotations", uri="s3://src/a", revision="r1"),
        label_mapping=LabelMapping(
            source="identity",
            sha256=mermaid.registry_sha256(labels),
            n_labels=labels.num_rows,
            n_mapped=labels.num_rows,
        ),
        dropped=None,
        taxonomy=None,
        pool=None,
        ingests=(),
        labels_ingest=None,
        selection=None,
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
        repo=publishable_repo(Path(mermaid.__file__).resolve().parent),
    )


def stage_mermaid(
    tmp_path: Path,
    *,
    features: bool = False,
    allow_missing: bool = False,
    drop_vector: str | None = None,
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
    staged = _stage_mermaid_version(fake, stage, tables)
    if features:
        pin = Pin(name="mermaid", version=staged.version, manifest_sha256=staged.sha256)
        _stage_mermaid_features(fake, stage, pin, tables, allow_missing=allow_missing)
    fake.calls.clear()
    return fake, stage, staged.version


def version_dir(stage: Path, dataset: str, version: str) -> Path:
    return stage / DATASET_BUCKET / "datasets" / dataset / version


def run_promote(client: Any, stage: Path, version: str, dataset: str = "mermaid") -> None:
    promote.promote(client, stage_dir=stage, dataset=dataset, version=version, workers=2)


def writes(fake: FakeS3) -> list[tuple[str, str, str, dict[str, Any]]]:
    return [c for c in fake.calls if c[0] in ("put", "copy")]


def test_images_precede_tables_and_the_manifest_is_the_last_put(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)

    run_promote(fake, stage, version)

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


def test_staged_features_publish_after_the_dataset_manifest(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path, features=True)

    run_promote(fake, stage, version)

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
        run_promote(fake, stage, version)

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
        run_promote(flaky, stage, version)
    set_manifest = (
        DATASET_BUCKET,
        f"datasets/mermaid/{version}/features/efficientnet-v1/manifest.json",
    )
    assert set_manifest not in flaky.objects
    flaky.calls.clear()

    run_promote(flaky, stage, version)

    assert set_manifest in flaky.objects
    written = [key for _, _, key, _ in writes(flaky)]
    assert not [
        k
        for k in written
        if k.startswith(("images/", f"datasets/mermaid/{version}/")) and "/features/" not in k
    ]
    assert written[-1] == set_manifest[1]


def test_rerun_after_a_completed_feature_promote_refuses_as_already_published(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    run_promote(fake, stage, version)
    fake.calls.clear()

    with pytest.raises(PublishRefused, match="already published"):
        run_promote(fake, stage, version)

    assert writes(fake) == []


def test_published_set_manifest_with_other_bytes_refuses_before_any_write(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    fake.put(DATASET_BUCKET, f"datasets/mermaid/{version}/{FAMILY_DIR}/manifest.json", b"{}")

    with pytest.raises(PublishRefused, match="already published.*other bytes"):
        run_promote(fake, stage, version)

    assert writes(fake) == []


def test_family_folder_without_its_manifest_refuses_before_any_s3_call(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    (version_dir(stage, "mermaid", version) / FAMILY_DIR / "manifest.json").unlink()

    with pytest.raises(PublishRefused, match="not fully staged"):
        run_promote(fake, stage, version)

    assert fake.calls == []


def test_allow_missing_build_promotes_a_set_recording_the_missing_image(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(
        tmp_path, allow_missing=True, features=True, drop_vector="i2"
    )

    run_promote(fake, stage, version)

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
        run_promote(fake, stage, version)

    assert writes(fake) == []


def _drop_first_line(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return lines[1:]


def test_published_manifest_refuses_before_any_write(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    key = f"datasets/mermaid/{version}/manifest.json"
    fake.put(DATASET_BUCKET, key, b"{}")
    fake.calls.clear()

    with pytest.raises(PublishRefused, match="already published"):
        run_promote(fake, stage, version)

    assert [(op, k) for op, _, k, _ in fake.calls] == [("head", key), ("get", key)]


def test_staged_table_that_no_longer_matches_the_manifest_refuses_with_no_writes(
    repo,  # noqa: F811
    tmp_path,
):
    fake, stage, version = stage_mermaid(tmp_path)
    table = version_dir(stage, "mermaid", version) / "points.parquet"
    table.write_bytes(table.read_bytes() + b"x")

    with pytest.raises(ChecksumMismatch, match="points.parquet"):
        run_promote(fake, stage, version)

    assert fake.calls == []


def rewrite_plan(stage: Path, version: str, edit, name: str = "copies.jsonl") -> None:
    path = version_dir(stage, "mermaid", version) / name
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(line) + "\n" for line in edit(lines)))


def test_a_version_staging_uploads_refuses_with_no_s3_call(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    (version_dir(stage, "mermaid", version) / "uploads.jsonl").write_text("")
    fake.calls.clear()

    with pytest.raises(PublishRefused, match="uploads.jsonl"):
        run_promote(fake, stage, version)

    assert fake.calls == []


def test_plan_missing_a_line_without_a_parent_refuses_at_preflight(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    rewrite_plan(stage, version, lambda lines: lines[1:])

    with pytest.raises(PublishRefused, match="needs a published parent"):
        run_promote(fake, stage, version)

    assert writes(fake) == []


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
        run_promote(fake, stage, version)

    assert fake.calls == []


def test_tables_only_version_without_a_parent_refuses_with_no_writes(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    (version_dir(stage, "mermaid", version) / "copies.jsonl").unlink()
    with pytest.raises(PublishRefused, match="parent"):
        run_promote(fake, stage, version)
    assert writes(fake) == []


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
        run_promote(flaky, stage, version)
    manifest_key = (DATASET_BUCKET, f"datasets/mermaid/{version}/manifest.json")
    assert manifest_key not in flaky.objects
    flaky.calls.clear()

    run_promote(flaky, stage, version)

    assert manifest_key in flaky.objects
    assert len(flaky.ops("copy")) == 3
    assert flaky.ops("put")[-1][2] == manifest_key[1]


def test_cli_dispatches_to_promote_with_its_flags(monkeypatch, tmp_path):
    seen: dict[str, Any] = {}

    def fake_promote(client: Any, **kwargs: Any) -> None:
        seen.update(kwargs, client=client)

    client = object()
    monkeypatch.setattr(promote, "promote", fake_promote)
    pool_workers: list[Any] = []

    def make_client(**kw: Any) -> object:
        pool_workers.append(kw.get("workers"))
        return client

    monkeypatch.setattr(cli, "make_s3_client", make_client)

    code = cli.main(
        [
            "promote",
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


def test_planned_copy_key_holding_other_bytes_refuses_with_only_heads(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    taken = copy_destinations(stage, version)[0]["dst_key"]
    fake.put(DATASET_BUCKET, taken, b"other bytes")
    fake.calls.clear()

    with pytest.raises(PublishRefused, match=taken):
        run_promote(fake, stage, version)

    assert {op for op, *_ in fake.calls} == {"head"}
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
        run_promote(fake, stage, version)

    assert {op for op, *_ in fake.calls} == {"head"}


def test_table_key_holding_other_bytes_refuses_with_only_heads(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    taken = f"datasets/mermaid/{version}/images.parquet"
    staged = (version_dir(stage, "mermaid", version) / "images.parquet").read_bytes()
    fake.put(DATASET_BUCKET, taken, staged[:-1] + bytes([staged[-1] ^ 1]))
    fake.calls.clear()

    with pytest.raises(PublishRefused, match=taken):
        run_promote(fake, stage, version)

    assert {op for op, *_ in fake.calls} == {"head"}
    assert all(c[3].get("ChecksumMode") == "ENABLED" for c in fake.ops("head")[1:])


def test_half_uploaded_version_counts_as_taken_yet_promote_resumes_it(repo, tmp_path, monkeypatch):  # noqa: F811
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
    run_promote(fake, stage, version)

    assert (DATASET_BUCKET, prefix + "manifest.json") in fake.objects


def test_zero_image_version_refuses_with_no_writes(tmp_path):
    fake = FakeS3()
    stage = tmp_path / "stage"
    staged = stage_version(
        stage,
        repo=POOL_REPO,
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
        source=POOL_SOURCE,
        label_mapping=None,
        dropped=None,
        taxonomy=None,
        pool=None,
        ingests=(),
        labels_ingest=None,
        selection=None,
    )
    fake.calls.clear()

    with pytest.raises(PublishRefused, match="no images"):
        run_promote(fake, stage, staged.version, dataset="empty")

    assert writes(fake) == []


PARENT_VERSION = "20261101-1234567"
PARENT_KEY = f"datasets/parent/{PARENT_VERSION}/manifest.json"
PARENT_MANIFEST = b'{"dataset": "parent"}'


def pin_parent(stage: Path, version: str, pinned: bytes = PARENT_MANIFEST) -> None:
    """Add a parent pin on ``PARENT_MANIFEST`` to the staged mermaid manifest."""
    path = version_dir(stage, "mermaid", version) / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["parents"] = [
        {
            "dataset": "parent",
            "version": PARENT_VERSION,
            "manifest_sha256": hashlib.sha256(pinned).hexdigest(),
        }
    ]
    path.write_text(json.dumps(manifest))


def test_unpublished_parent_refuses_with_no_writes(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    pin_parent(stage, version)

    with pytest.raises(PublishRefused, match="parent"):
        run_promote(fake, stage, version)

    assert writes(fake) == []


def test_parent_manifest_with_other_bytes_than_the_pin_refuses_with_no_writes(
    repo,  # noqa: F811
    tmp_path,
):
    fake, stage, version = stage_mermaid(tmp_path)
    pin_parent(stage, version)
    fake.put(DATASET_BUCKET, PARENT_KEY, PARENT_MANIFEST + b" ")

    with pytest.raises(PublishRefused, match="parent"):
        run_promote(fake, stage, version)

    assert writes(fake) == []


def test_parent_manifest_read_denied_propagates_and_writes_nothing(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    pin_parent(stage, version)
    fake.put(DATASET_BUCKET, PARENT_KEY, PARENT_MANIFEST)
    real_get = fake.get_object

    def denied(*, Bucket, Key, **kwargs):
        if Key == PARENT_KEY:
            raise client_error("AccessDenied", 403, "GetObject")
        return real_get(Bucket=Bucket, Key=Key, **kwargs)

    fake.get_object = denied

    with pytest.raises(ClientError):
        run_promote(fake, stage, version)

    assert writes(fake) == []


def publish_parent(
    fake: FakeS3, stage: Path, version: str, parent_store: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Publish a parent of the staged mermaid version, on its image store or ``parent_store``, and pin it.

    Returns the version's image store.
    """
    parent = json.loads((version_dir(stage, "mermaid", version) / "manifest.json").read_bytes())
    store = parent["image_store"]
    parent.update(dataset="parent", version=PARENT_VERSION)
    if parent_store is not None:
        parent["image_store"] = parent_store
    parent_bytes = json.dumps(parent).encode()
    fake.put(DATASET_BUCKET, PARENT_KEY, parent_bytes)
    pin_parent(stage, version, parent_bytes)
    return store


def stage_tables_only(
    tmp_path: Path, parent_store: dict[str, Any] | None = None
) -> tuple[FakeS3, Path, str, dict[str, Any]]:
    """Stage a mermaid version without plan files, its images already in its image store.

    Its one parent is published with the same image store, or with ``parent_store``.
    """
    fake, stage, version = stage_mermaid(tmp_path)
    store = json.loads((version_dir(stage, "mermaid", version) / "manifest.json").read_bytes())[
        "image_store"
    ]
    for line in copy_destinations(stage, version):
        data = fake.objects[(line["src_bucket"], line["src_key"])]
        fake.put(store["bucket"], line["dst_key"], data)
    (version_dir(stage, "mermaid", version) / "copies.jsonl").unlink()
    publish_parent(fake, stage, version, parent_store)
    fake.calls.clear()
    return fake, stage, version, store


def test_tables_only_version_on_its_parents_image_store_writes_tables_then_the_manifest(
    repo,  # noqa: F811
    tmp_path,
):
    fake, stage, version, _ = stage_tables_only(tmp_path)

    run_promote(fake, stage, version)

    prefix = f"datasets/mermaid/{version}/"
    log = writes(fake)
    assert [op for op, *_ in log] == ["put"] * 5
    assert {k for _, _, k, _ in log[:-1]} == {prefix + t for t in _TABLES}
    assert log[-1][2] == prefix + "manifest.json"


def test_tables_only_version_whose_parent_has_another_image_store_refuses_with_no_writes(
    repo,  # noqa: F811
    tmp_path,
):
    other = {"bucket": "elsewhere", "prefix": "", "owner": "external"}
    fake, stage, version, _ = stage_tables_only(tmp_path, parent_store=other)

    with pytest.raises(PublishRefused, match="image store"):
        run_promote(fake, stage, version)

    assert writes(fake) == []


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
        run_promote(fake, stage, version)

    assert writes(fake) == []


def test_a_pinned_taxonomy_published_with_its_sha_lets_the_promote_proceed(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path)
    fake.put(DATASET_BUCKET, TAXONOMY_KEY, TAXONOMY_BYTES)
    pin_taxonomy(stage, version, hashlib.sha256(TAXONOMY_BYTES).hexdigest())
    fake.calls.clear()

    run_promote(fake, stage, version)

    assert (DATASET_BUCKET, f"datasets/mermaid/{version}/manifest.json") in fake.objects


def stage_carried(
    tmp_path: Path, parent_store: dict[str, Any] | None = None
) -> tuple[FakeS3, Path, str, str]:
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
    publish_parent(fake, stage, version, parent_store)
    fake.calls.clear()
    return fake, stage, version, line["dst_key"]


def test_a_carried_key_is_headed_in_the_image_store_and_never_copied(repo, tmp_path):  # noqa: F811
    fake, stage, version, carried = stage_carried(tmp_path)

    run_promote(fake, stage, version)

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
        run_promote(fake, stage, version)

    assert writes(fake) == []


def test_a_stage_holding_only_a_feature_set_publishes_it_against_the_published_dataset(
    repo,  # noqa: F811
    tmp_path,
):
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    run_promote(fake, stage, version)
    set_key = f"datasets/mermaid/{version}/{FAMILY_DIR}/manifest.json"
    del fake.objects[(DATASET_BUCKET, set_key)]
    folder = version_dir(stage, "mermaid", version)
    for name in ("manifest.json", "copies.jsonl", *_TABLES):
        (folder / name).unlink()
    fake.calls.clear()

    run_promote(fake, stage, version)

    assert [key for _, _, key, _ in writes(fake)][-1] == set_key
    assert not [k for _, _, k, _ in writes(fake) if k.startswith("images/")]


def test_a_stage_holding_only_a_feature_set_of_an_unpublished_dataset_refuses(repo, tmp_path):  # noqa: F811
    fake, stage, version = stage_mermaid(tmp_path, features=True)
    (version_dir(stage, "mermaid", version) / "manifest.json").unlink()

    with pytest.raises(PublishRefused, match="is not published"):
        run_promote(fake, stage, version)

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

    run_promote(fake, stage, version)

    assert first["dst_key"] not in {c["Key"] for c in fake.copy_calls}
    set_key = f"datasets/mermaid/{version}/{FAMILY_DIR}/manifest.json"
    assert (DATASET_BUCKET, set_key) in fake.objects


POOL = "coralnet"
POOL_STORE_PREFIX = "images/coralnet/"
POOL_IMAGES = {"s1": ["a", "b"], "s2": ["c"]}


def pool_fake() -> FakeS3:
    """A bucket holding every pooled image at its store key with the bytes its rows record."""
    fake = FakeS3()
    for ids in POOL_IMAGES.values():
        for image_id in ids:
            fake.put(DATASET_BUCKET, f"{POOL_STORE_PREFIX}{image_id}.jpg", image_bytes(image_id))
    return fake


def stage_pool(stage: Path) -> tuple[dict[str, IngestRef], str]:
    """Stage one part per group of ``POOL_IMAGES`` and a label registry.

    Returns the part refs by group and the registry's ingest_id.
    """
    refs = {group: stage_spec_part(stage, group, ids) for group, ids in POOL_IMAGES.items()}
    registry, _ = spec_stage_registry(
        stage,
        bucket=DATASET_BUCKET,
        family=POOL,
        labels=labels_table(),
        source=POOL_SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        created_at=datetime.now(UTC),
        repo=POOL_REPO,
    )
    return refs, registry.ingest_id


def part_key(ref: IngestRef, name: str) -> str:
    return f"pool/{POOL}/{ref.group}/{ref.ingest_id}/{name}"


def registry_key(ingest_id: str, name: str) -> str:
    return f"pool/{POOL}/_labels/{ingest_id}/{name}"


def run_promote_pool(client: Any, stage: Path) -> None:
    promote.promote_pool(client, stage_dir=stage, family=POOL, workers=2)


def test_pool_promote_puts_each_units_tables_before_its_ingest_json(tmp_path):
    stage = tmp_path / "stage"
    refs, labels_id = stage_pool(stage)
    fake = pool_fake()

    run_promote_pool(fake, stage)

    puts = [(op, key) for op, _, key, _ in writes(fake)]
    units = {
        **{
            part_key(ref, ""): [
                part_key(ref, "images.parquet"),
                part_key(ref, "points.parquet"),
                part_key(ref, "ingest.json"),
            ]
            for ref in refs.values()
        },
        registry_key(labels_id, ""): [
            registry_key(labels_id, "labels.parquet"),
            registry_key(labels_id, "ingest.json"),
        ],
    }
    assert {op for op, _ in puts} == {"put"}
    assert len(puts) == 8
    for prefix, keys in units.items():
        assert [key for _, key in puts if key.startswith(prefix)] == keys
        for key in keys:
            staged = (stage / DATASET_BUCKET / key).read_bytes()
            assert fake.objects[(DATASET_BUCKET, key)] == staged


def test_staged_pool_units_put_the_label_registry_before_an_uppercase_group(tmp_path):
    stage = tmp_path / "stage"
    stage_spec_part(stage, "ATL", ["a"])
    stage_spec_part(stage, "s1", ["b"])
    spec_stage_registry(
        stage,
        bucket=DATASET_BUCKET,
        family=POOL,
        labels=labels_table(),
        source=POOL_SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        created_at=datetime.now(UTC),
        repo=POOL_REPO,
    )

    units = promote._staged_pool_units(stage, POOL)

    assert [u.prefix.split("/")[2] for u in units] == ["_labels", "ATL", "s1"]


def test_pool_promote_rerun_skips_the_published_units_with_no_puts(tmp_path):
    stage = tmp_path / "stage"
    stage_pool(stage)
    fake = pool_fake()
    run_promote_pool(fake, stage)
    fake.calls.clear()

    run_promote_pool(fake, stage)

    assert writes(fake) == []


def test_pool_promote_refuses_an_ingest_json_published_with_other_bytes(tmp_path):
    stage = tmp_path / "stage"
    refs, _ = stage_pool(stage)
    fake = pool_fake()
    fake.put(DATASET_BUCKET, part_key(refs["s2"], "ingest.json"), b"{}")

    with pytest.raises(PublishRefused, match="other bytes"):
        run_promote_pool(fake, stage)

    assert writes(fake) == []


@pytest.mark.parametrize("fault", ["missing", "crc"])
def test_pool_promote_refuses_a_carried_image_absent_or_changed_before_any_write(tmp_path, fault):
    stage = tmp_path / "stage"
    stage_pool(stage)
    fake = pool_fake()
    location = (DATASET_BUCKET, f"{POOL_STORE_PREFIX}b.jpg")
    if fault == "missing":
        del fake.objects[location]
    else:
        fake.crcs[location] = crc64nvme(b"other")

    with pytest.raises(PublishRefused, match="images/coralnet/b.jpg"):
        run_promote_pool(fake, stage)

    assert writes(fake) == []


def test_pool_promote_runs_a_parts_copies_before_its_tables(tmp_path):
    stage = tmp_path / "stage"
    ref = stage_spec_part(stage, "s1", ["a", "b"])
    fake = pool_fake()
    data = fake.objects.pop((DATASET_BUCKET, f"{POOL_STORE_PREFIX}a.jpg"))
    fake.put("src", "raw/a.jpg", data)
    line = {
        "src_bucket": "src",
        "src_key": "raw/a.jpg",
        "src_etag": quoted_etag(data),
        "dst_bucket": DATASET_BUCKET,
        "dst_key": f"{POOL_STORE_PREFIX}a.jpg",
        "etag": quoted_etag(data),
        "size": len(data),
        "crc64nvme": crc64nvme(data),
    }
    (stage / DATASET_BUCKET / part_key(ref, "copies.jsonl")).write_text(json.dumps(line) + "\n")

    run_promote_pool(fake, stage)

    assert [(op, key) for op, _, key, _ in writes(fake)] == [
        ("copy", f"{POOL_STORE_PREFIX}a.jpg"),
        ("put", part_key(ref, "images.parquet")),
        ("put", part_key(ref, "points.parquet")),
        ("put", part_key(ref, "ingest.json")),
    ]


def test_pool_promote_refuses_a_staged_table_that_differs_from_ingest_json_with_no_s3_call(
    tmp_path,
):
    stage = tmp_path / "stage"
    refs, _ = stage_pool(stage)
    (stage / DATASET_BUCKET / part_key(refs["s1"], "points.parquet")).write_bytes(b"changed")
    fake = pool_fake()

    with pytest.raises(ChecksumMismatch):
        run_promote_pool(fake, stage)

    assert fake.calls == []


def test_pool_promote_refuses_a_table_key_holding_other_bytes_with_no_write(tmp_path):
    stage = tmp_path / "stage"
    refs, _ = stage_pool(stage)
    fake = pool_fake()
    fake.put(DATASET_BUCKET, part_key(refs["s2"], "points.parquet"), b"other bytes")

    with pytest.raises(PublishRefused, match="points.parquet"):
        run_promote_pool(fake, stage)

    assert writes(fake) == []


def _rename_in_ingest(path: Path, field: str, value: str) -> None:
    ingest = json.loads(path.read_text())
    ingest[field] = value
    path.write_text(json.dumps(ingest))


@pytest.mark.parametrize(
    ("unit", "field", "value"),
    [
        ("s1", "family", "other"),
        ("s1", "group", "s9"),
        ("s1", "ingest_id", "20200101-abcdef0"),
        ("_labels", "family", "other"),
        ("_labels", "ingest_id", "20200101-abcdef0"),
    ],
)
def test_pool_promote_refuses_an_ingest_json_that_disagrees_with_its_folder(
    tmp_path, unit, field, value
):
    stage = tmp_path / "stage"
    stage_pool(stage)
    (folder,) = (stage / DATASET_BUCKET / "pool" / POOL / unit).iterdir()
    _rename_in_ingest(folder / "ingest.json", field, value)
    fake = pool_fake()

    with pytest.raises(PublishRefused, match="describes"):
        run_promote_pool(fake, stage)

    assert writes(fake) == []


def stage_pooled_version(
    tmp_path: Path,
    label_mapping: LabelMapping | None = None,
    store_prefix: str = POOL_STORE_PREFIX,
) -> tuple[FakeS3, Path, str, dict[str, IngestRef]]:
    """Stage a v2 version of groups ``s1`` and ``s2``; publish its parts, registry and images.

    A ``label_mapping`` makes it a mapped version: its labels then carry a MERMAID attribute
    the registry's lack. ``store_prefix`` is the version's image store prefix.

    Returns the fake, the version's stage dir, the version and the part refs by group.
    """
    pool_stage = tmp_path / "pool-stage"
    refs, labels_id = stage_pool(pool_stage)
    registry_json = pool_stage / DATASET_BUCKET / registry_key(labels_id, "ingest.json")
    registry_ref = RegistryRef(
        ingest_id=labels_id, sha256=hashlib.sha256(registry_json.read_bytes()).hexdigest()
    )
    fake = pool_fake()
    for path in (pool_stage / DATASET_BUCKET).rglob("ingest.json"):
        key = path.relative_to(pool_stage / DATASET_BUCKET).as_posix()
        fake.put(DATASET_BUCKET, key, path.read_bytes())
    s1, s2 = part_tables("s1", POOL_IMAGES["s1"]), part_tables("s2", POOL_IMAGES["s2"])
    images = pa.concat_tables([s1["images.parquet"], s2["images.parquet"]])
    points = pa.concat_tables([s1["points.parquet"], s2["points.parquet"]])
    labels = labels_table()
    if label_mapping is not None:
        labels = labels.set_column(
            labels.schema.get_field_index("mermaid_benthic_attribute"),
            "mermaid_benthic_attribute",
            pa.array(["Acropora"]),
        )
    stage = tmp_path / "stage"
    staged = stage_version(
        stage,
        repo=POOL_REPO,
        client=fake,
        dataset="pooled",
        kind="points",
        tables=DatasetTables(
            images=images, points=points, labels=labels, label_counts=count_labels(points)
        ),
        image_store=ImageStore(bucket=DATASET_BUCKET, prefix=store_prefix, owner="segdata"),
        etl_command="segdata version build",
        source=POOL_SOURCE,
        label_mapping=label_mapping,
        dropped=None,
        taxonomy=None,
        pool=POOL,
        ingests=tuple(refs.values()),
        labels_ingest=registry_ref,
        selection=Selection(
            path="configs/datasets/pooled.yaml", git_sha="a" * 40, sha256="b" * 64, policy="pinned"
        ),
    )
    fake.calls.clear()
    return fake, stage, staged.version, refs


def test_v3_version_with_published_refs_and_present_images_promotes_manifest_last(tmp_path):
    fake, stage, version, _ = stage_pooled_version(tmp_path)

    run_promote(fake, stage, version, dataset="pooled")

    prefix = f"datasets/pooled/{version}/"
    log = writes(fake)
    assert [op for op, *_ in log] == ["put"] * 5
    assert {key for _, _, key, _ in log[:-1]} == {prefix + t for t in _TABLES}
    assert log[-1][2] == prefix + "manifest.json"


@pytest.mark.parametrize(
    "fault", ["unpublished", "other_bytes", "registry_unpublished", "registry_other_bytes"]
)
def test_v3_version_refuses_an_ingest_not_published_with_its_sha(tmp_path, fault):
    fake, stage, version, refs = stage_pooled_version(tmp_path)
    (registry,) = [k for _, k in fake.objects if k.startswith(f"pool/{POOL}/_labels/")]
    if fault == "unpublished":
        del fake.objects[(DATASET_BUCKET, part_key(refs["s2"], "ingest.json"))]
    elif fault == "other_bytes":
        fake.put(DATASET_BUCKET, part_key(refs["s2"], "ingest.json"), b"{}")
    elif fault == "registry_unpublished":
        del fake.objects[(DATASET_BUCKET, registry)]
    else:
        published = json.loads(fake.objects[(DATASET_BUCKET, registry)])
        published["files"]["labels.parquet"]["sha256"] = "0" * 64
        fake.put(DATASET_BUCKET, registry, json.dumps(published).encode())

    with pytest.raises(PublishRefused, match=f"pool/{POOL}/"):
        run_promote(fake, stage, version, dataset="pooled")

    assert writes(fake) == []


def test_v3_version_refuses_parts_on_another_image_store(tmp_path):
    fake, stage, version, _ = stage_pooled_version(tmp_path, store_prefix="images/moved/")

    with pytest.raises(PublishRefused, match="images/coralnet/.*images/moved/"):
        run_promote(fake, stage, version, dataset="pooled")

    assert writes(fake) == []


def test_v2_version_is_refused_before_any_write(tmp_path):
    fake, stage, version, _ = stage_pooled_version(tmp_path)
    path = stage / DATASET_BUCKET / f"datasets/pooled/{version}/manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["schema_version"] = 2
    manifest["labels_ingest"] = manifest["labels_ingest"]["ingest_id"]
    path.write_text(json.dumps(manifest))

    with pytest.raises(PublishRefused, match="schema_version 2"):
        run_promote(fake, stage, version, dataset="pooled")

    assert writes(fake) == []


MAPPED = LabelMapping(
    source="mermaid_api",
    sha256="e" * 64,
    n_labels=1,
    n_mapped=1,
    fetched_at=datetime(2026, 11, 23),
    git_ref="a" * 40,
    path="configs/datasets/coralnet/label_mappings.json",
)


def test_mapped_v3_version_promotes_with_its_registry_published_and_other_labels(tmp_path):
    fake, stage, version, _ = stage_pooled_version(tmp_path, label_mapping=MAPPED)

    run_promote(fake, stage, version, dataset="pooled")

    assert writes(fake)[-1][2] == f"datasets/pooled/{version}/manifest.json"


def test_mapped_v3_version_refuses_an_unpublished_registry(tmp_path):
    fake, stage, version, _ = stage_pooled_version(tmp_path, label_mapping=MAPPED)
    (registry,) = [k for _, k in fake.objects if k.startswith(f"pool/{POOL}/_labels/")]
    del fake.objects[(DATASET_BUCKET, registry)]

    with pytest.raises(PublishRefused, match="is not published"):
        run_promote(fake, stage, version, dataset="pooled")

    assert writes(fake) == []


def test_mapped_v3_version_refuses_a_registry_published_with_other_bytes(tmp_path):
    fake, stage, version, _ = stage_pooled_version(tmp_path, label_mapping=MAPPED)
    (registry,) = [k for _, k in fake.objects if k.startswith(f"pool/{POOL}/_labels/")]
    published = json.loads(fake.objects[(DATASET_BUCKET, registry)])
    published["files"]["labels.parquet"]["sha256"] = "0" * 64
    fake.put(DATASET_BUCKET, registry, json.dumps(published).encode())

    with pytest.raises(PublishRefused, match="does not match its ref"):
        run_promote(fake, stage, version, dataset="pooled")

    assert writes(fake) == []


def test_v3_version_refuses_a_carried_key_missing_from_the_image_store(tmp_path):
    fake, stage, version, _ = stage_pooled_version(tmp_path)
    del fake.objects[(DATASET_BUCKET, f"{POOL_STORE_PREFIX}c.jpg")]

    with pytest.raises(PublishRefused, match="images/coralnet/c.jpg"):
        run_promote(fake, stage, version, dataset="pooled")

    assert writes(fake) == []


def test_cli_promote_pool_dispatches_to_promote_pool_and_excludes_dataset(
    monkeypatch, tmp_path, capsys
):
    seen: dict[str, Any] = {}
    client = object()
    monkeypatch.setattr(promote, "promote_pool", lambda c, **kw: seen.update(kw, client=c))
    monkeypatch.setattr(cli, "make_s3_client", lambda **_kw: client)

    code = cli.main(["promote", "--pool", "coralnet", "--stage-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["promote", "--pool", "coralnet", "--dataset", "d", "--stage-dir", str(tmp_path)])

    assert code == 0
    assert seen == {"client": client, "stage_dir": tmp_path, "family": "coralnet", "workers": 16}
    assert excinfo.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def _staged_upload(stage: Path, key: str, data: bytes, content_type: str) -> StagedFile:
    stage_bytes(stage, key, data)
    return StagedFile(key=key, size=len(data), crc64nvme=crc64nvme(data), content_type=content_type)


def stage_dense_part(stage: Path, *, upload_mask: bool) -> IngestRef:
    """Stage group ``s1``'s dense part of image ``a``, its image upload and, if asked, its mask's."""
    uploads = [_staged_upload(stage, f"{POOL_STORE_PREFIX}a.jpg", image_bytes("a"), "image/jpeg")]
    if upload_mask:
        mask = _staged_upload(stage, f"{POOL_STORE_PREFIX}a_mask.png", mask_bytes("a"), "image/png")
        uploads.append(mask)
    (ref,) = stage_ingest(
        FakeS3(),
        stage,
        stage.parent / "cache",
        family=POOL,
        kind="dense",
        groups=split_by_group(
            dense_images_table([("a", "s1")]),
            label_counts=label_counts_table([("a", 1, 1)]),
            dropped_by_group={},
            uploads=uploads,
        ),
        labels=labels_table(),
        label_mapping=None,
        taxonomy=None,
        image_store=ImageStore(bucket=DATASET_BUCKET, prefix=POOL_STORE_PREFIX, owner="segdata"),
        source=POOL_SOURCE,
        command="test",
        repo=POOL_REPO,
    ).refs
    return ref


def test_pool_promote_of_a_dense_part_uploads_its_image_and_mask_and_ingest_json_last(tmp_path):
    stage = tmp_path / "stage"
    ref = stage_dense_part(stage, upload_mask=True)
    fake = FakeS3()

    run_promote_pool(fake, stage)

    part_puts = [key for _, _, key, _ in writes(fake) if not key.startswith(f"pool/{POOL}/_")]
    image, mask = f"{POOL_STORE_PREFIX}a.jpg", f"{POOL_STORE_PREFIX}a_mask.png"
    assert set(part_puts[:2]) == {image, mask}
    assert part_puts[-1] == part_key(ref, "ingest.json")
    assert fake.objects[(DATASET_BUCKET, image)] == image_bytes("a")
    assert fake.objects[(DATASET_BUCKET, mask)] == mask_bytes("a")


def test_pool_promote_carries_a_dense_parts_mask_already_published_with_its_fingerprint(
    tmp_path,
):
    stage = tmp_path / "stage"
    stage_dense_part(stage, upload_mask=False)
    fake = FakeS3()
    mask = f"{POOL_STORE_PREFIX}a_mask.png"
    fake.put(DATASET_BUCKET, mask, mask_bytes("a"))

    run_promote_pool(fake, stage)

    assert mask not in [key for _, _, key, _ in writes(fake)]
    assert (DATASET_BUCKET, f"{POOL_STORE_PREFIX}a.jpg") in fake.objects


@pytest.mark.parametrize("fault", ["missing", "other_bytes"])
def test_pool_promote_refuses_a_dense_parts_carried_mask_absent_or_changed_before_any_write(
    tmp_path, fault
):
    stage = tmp_path / "stage"
    stage_dense_part(stage, upload_mask=False)
    fake = FakeS3()
    mask = f"{POOL_STORE_PREFIX}a_mask.png"
    if fault == "other_bytes":
        fake.put(DATASET_BUCKET, mask, b"other mask")

    with pytest.raises(PublishRefused, match=mask):
        run_promote_pool(fake, stage)

    assert writes(fake) == []


DENSE_IMAGE = f"{POOL_STORE_PREFIX}a.jpg"
DENSE_MASK = f"{POOL_STORE_PREFIX}a_mask.png"


def test_pool_promote_refuses_an_upload_whose_local_bytes_differ_from_the_plan_at_preflight(
    tmp_path,
):
    stage = tmp_path / "stage"
    stage_dense_part(stage, upload_mask=True)
    (stage / DATASET_BUCKET / DENSE_IMAGE).write_bytes(image_bytes("a") + b"\x00")
    fake = FakeS3()

    with pytest.raises(PublishRefused, match="a.jpg"):
        run_promote_pool(fake, stage)

    assert fake.calls == []


def test_pool_promote_refuses_a_planned_upload_key_holding_other_bytes_with_only_heads(tmp_path):
    stage = tmp_path / "stage"
    stage_dense_part(stage, upload_mask=True)
    fake = FakeS3()
    fake.put(DATASET_BUCKET, DENSE_IMAGE, image_bytes("a") + b"x")
    fake.calls.clear()

    with pytest.raises(PublishRefused, match=DENSE_IMAGE):
        run_promote_pool(fake, stage)

    assert {op for op, *_ in fake.calls} == {"head"}
    assert writes(fake) == []


def test_pool_promote_of_a_planned_upload_key_holding_identical_bytes_still_promotes(tmp_path):
    stage = tmp_path / "stage"
    ref = stage_dense_part(stage, upload_mask=True)
    fake = FakeS3()
    fake.put(DATASET_BUCKET, DENSE_IMAGE, image_bytes("a"))

    run_promote_pool(fake, stage)

    assert (DATASET_BUCKET, part_key(ref, "ingest.json")) in fake.objects


def test_pool_promote_refuses_a_key_listed_in_both_plan_files_of_a_part_before_any_write(
    tmp_path,
):
    stage = tmp_path / "stage"
    ref = stage_dense_part(stage, upload_mask=True)
    data = image_bytes("a")
    fake = FakeS3()
    fake.put("src", "raw/a.jpg", data)
    line = {
        "src_bucket": "src",
        "src_key": "raw/a.jpg",
        "src_etag": quoted_etag(data),
        "dst_bucket": DATASET_BUCKET,
        "dst_key": DENSE_IMAGE,
        "etag": quoted_etag(data),
        "size": len(data),
        "crc64nvme": crc64nvme(data),
    }
    (stage / DATASET_BUCKET / part_key(ref, "copies.jsonl")).write_text(json.dumps(line) + "\n")

    with pytest.raises(PublishRefused, match="1 duplicated"):
        run_promote_pool(fake, stage)

    assert writes(fake) == []


def test_pool_promote_puts_copied_images_and_uploaded_masks_in_intelligent_tiering(tmp_path):
    stage = tmp_path / "stage"
    ref = stage_dense_part(stage, upload_mask=True)
    data = image_bytes("a")
    fake = FakeS3()
    fake.put("src", "raw/a.jpg", data)
    line = {
        "src_bucket": "src",
        "src_key": "raw/a.jpg",
        "src_etag": quoted_etag(data),
        "dst_bucket": DATASET_BUCKET,
        "dst_key": DENSE_IMAGE,
        "etag": quoted_etag(data),
        "size": len(data),
        "crc64nvme": crc64nvme(data),
    }
    part_dir = stage / DATASET_BUCKET / part_key(ref, "")
    (part_dir / "copies.jsonl").write_text(json.dumps(line) + "\n")
    uploads = (part_dir / "uploads.jsonl").read_text().splitlines()
    mask_only = [u for u in uploads if json.loads(u)["dst_key"] == DENSE_MASK]
    (part_dir / "uploads.jsonl").write_text("".join(u + "\n" for u in mask_only))
    fake.calls.clear()

    run_promote_pool(fake, stage)

    log = writes(fake)
    classes = {key: kw.get("StorageClass") for _, _, key, kw in log}
    assert {(op, key) for op, _, key, _ in log if key.startswith("images/")} == {
        ("copy", DENSE_IMAGE),
        ("put", DENSE_MASK),
    }
    assert classes[DENSE_IMAGE] == classes[DENSE_MASK] == "INTELLIGENT_TIERING"
    assert {classes[k] for k in classes.keys() - {DENSE_IMAGE, DENSE_MASK}} == {None}


@pytest.mark.parametrize(
    ("target", "message"),
    [
        (["--pool", "coralnet", "--version", "v"], "--version does not apply to --pool"),
        (["--dataset", "d"], "--version is required with --dataset or --taxonomy"),
        (["--taxonomy", "t"], "--version is required with --dataset or --taxonomy"),
    ],
)
def test_cli_promote_version_misuse_is_a_usage_error(
    monkeypatch, tmp_path, capsys, target, message
):
    monkeypatch.setattr(cli, "make_s3_client", lambda **_kw: pytest.fail("no client is built"))

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["promote", *target, "--stage-dir", str(tmp_path)])

    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err
