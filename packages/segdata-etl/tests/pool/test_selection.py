"""Tests for ``segdata_etl.pool.selection``: the selection config, its record and its resolved refs."""

from __future__ import annotations

import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pydantic
import pytest
import yaml
from s3_fake import FakeS3

from pool.test_seed import publish_pool, staged_ref
from pool.test_stage import (
    FAMILY,
    _published_registry,
    stage_spec_part,
)
from segdata_etl.pool.selection import (
    SelectionConfig,
    resolve_labels_ingest,
    resolve_selection,
    selection_record,
)
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import ManifestNotFound, PinMismatch, PublishRefused
from segdata_spec.git import probe_git


def config(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "dataset": "coralnet-raw",
        "family": FAMILY,
        "kind": "points",
        "policy": "pinned",
        "pinned": {},
        "labels_ingest": "20261206-aaaaaaa",
        "taxonomy": None,
        "label_mode": "identity",
        "source": {"type": "coralnet-scrape", "citation": None, "license": None},
    }
    return {**base, **overrides}


def part_dir(stage: Path, group: str, ingest_id: str) -> Path:
    return stage / DATASET_BUCKET / "pool" / FAMILY / group / ingest_id


def test_pinned_policy_resolves_exactly_the_pinned_refs(tmp_path):
    stage = tmp_path / "stage"
    s1 = stage_spec_part(stage, "s1", ["a"])
    s2 = stage_spec_part(stage, "s2", ["b"])
    stage_spec_part(stage, "s3", ["c"])
    fake = FakeS3()
    publish_pool(fake, stage)
    cfg = SelectionConfig.model_validate(config(pinned={"s2": s2.ingest_id, "s1": s1.ingest_id}))

    assert resolve_selection(cfg, fake, tmp_path) == [
        staged_ref(stage, "s1", part_dir(stage, "s1", s1.ingest_id)),
        staged_ref(stage, "s2", part_dir(stage, "s2", s2.ingest_id)),
    ]


def test_pinned_group_absent_from_the_pool_is_not_found(tmp_path):
    stage = tmp_path / "stage"
    s1 = stage_spec_part(stage, "s1", ["a"])
    fake = FakeS3()
    publish_pool(fake, stage)
    cfg = SelectionConfig.model_validate(
        config(pinned={"s1": s1.ingest_id, "s9": "20261206-0000000"})
    )

    with pytest.raises(ManifestNotFound, match="s9/20261206-0000000"):
        resolve_selection(cfg, fake, tmp_path)


def test_latest_policy_resolves_the_newest_part_of_each_group(tmp_path):
    stage = tmp_path / "stage"
    stage_spec_part(stage, "s1", ["a"])
    newer = stage_spec_part(stage, "s1", ["a", "b"])
    s2 = stage_spec_part(stage, "s2", ["c"])
    fake = FakeS3()
    publish_pool(fake, stage)
    cfg = SelectionConfig.model_validate(config(policy="latest", labels_ingest=None))

    assert resolve_selection(cfg, fake, tmp_path) == [
        staged_ref(stage, "s1", part_dir(stage, "s1", newer.ingest_id)),
        staged_ref(stage, "s2", part_dir(stage, "s2", s2.ingest_id)),
    ]


def test_latest_policy_without_labels_ingest_takes_the_newest_registry_by_created_at():
    fake = FakeS3()
    # The newer registry sorts first by key, so only created_at can pick it.
    newer = _published_registry("20261202-ddddddd", datetime(2026, 12, 2, 9, tzinfo=UTC))
    older = _published_registry("20261202-eeeeeee", datetime(2026, 12, 2, 7, tzinfo=UTC))
    fake.put(DATASET_BUCKET, f"pool/{FAMILY}/_labels/20261202-ddddddd/ingest.json", newer)
    fake.put(DATASET_BUCKET, f"pool/{FAMILY}/_labels/20261202-eeeeeee/ingest.json", older)
    cfg = SelectionConfig.model_validate(config(policy="latest", labels_ingest=None))

    assert resolve_labels_ingest(cfg, fake) == (
        "20261202-ddddddd",
        hashlib.sha256(newer).hexdigest(),
    )


def test_latest_policy_with_no_published_registry_is_not_found():
    cfg = SelectionConfig.model_validate(config(policy="latest", labels_ingest=None))

    with pytest.raises(ManifestNotFound, match="no published label registry"):
        resolve_labels_ingest(cfg, FakeS3())


def test_latest_policy_with_pinned_ingests_is_refused():
    with pytest.raises(pydantic.ValidationError, match="latest selection cannot pin"):
        SelectionConfig.model_validate(config(policy="latest", pinned={"s1": "20261206-aaaaaaa"}))


def test_unknown_key_in_the_yaml_is_refused():
    data = yaml.safe_dump(config(groups=["s1"])).encode()

    with pytest.raises(pydantic.ValidationError, match="groups"):
        SelectionConfig.model_validate(yaml.safe_load(data))


def _git(repo: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603
        ["git", "-c", "commit.gpgsign=false", "-c", "user.name=t", "-c", "user.email=t@e", *args],  # noqa: S607
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _committed_repo(tmp_path: Path, data: bytes) -> tuple[Path, Path]:
    """A git repo holding a committed ``uv.lock`` and selection file with ``data``."""
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "uv.lock").write_bytes(b"lock")
    path = root / "configs" / "sel.yaml"
    path.write_bytes(data)
    _git(root, "init", "-b", "main")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "one")
    return root, path


def _line_sha(*files: tuple[str, bytes]) -> str:
    lines = sorted(f"{path}:{hashlib.sha256(data).hexdigest()}\n" for path, data in files)
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def test_selection_record_hashes_the_committed_yaml_bytes_at_head(tmp_path):
    first = b"policy: pinned\n"
    second = b"policy: latest\n"
    root, path = _committed_repo(tmp_path, first)
    pinned = SelectionConfig.model_validate(config())
    latest = SelectionConfig.model_validate(config(policy="latest", labels_ingest=None))
    before = selection_record(root, probe_git(root), path, first, pinned)
    path.write_bytes(second)
    _git(root, "commit", "-am", "two")
    git = probe_git(root)

    after = selection_record(root, git, path, second, latest)

    assert before.sha256 == _line_sha(("configs/sel.yaml", first))
    assert after.sha256 == _line_sha(("configs/sel.yaml", second))
    assert (after.path, after.git_sha, after.policy) == ("configs/sel.yaml", git.sha, "latest")


@pytest.mark.parametrize("spoil", ["modified", "untracked"])
def test_selection_file_not_committed_at_head_is_refused(tmp_path, spoil):
    root, path = _committed_repo(tmp_path, b"a: 1\n")
    if spoil == "modified":
        path.write_bytes(b"a: 2\n")
    else:
        path = root / "configs" / "new.yaml"
        path.write_bytes(b"a: 2\n")

    with pytest.raises(PublishRefused):
        selection_record(
            root, probe_git(root), path, path.read_bytes(), SelectionConfig.model_validate(config())
        )


TAXONOMY = {"name": "mermaid-benthic", "version": "20261101-1111111", "manifest_sha256": "c" * 64}
MAPPING_REF = {"path": "configs/mappings.json", "sha256": "d" * 64}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"label_mode": "mapped", "taxonomy": TAXONOMY}, "requires label_mapping"),
        ({"label_mode": "mapped", "label_mapping": MAPPING_REF}, "requires taxonomy"),
        ({"curate": {"overrides": "o.parquet", "blacklist": "b.parquet"}}, "curate"),
        ({"label_mapping": MAPPING_REF}, "label_mapping"),
    ],
    ids=["mapped-no-label-mapping", "mapped-no-taxonomy", "identity-curate", "identity-mapping"],
)
def test_label_mode_combination_outside_the_contract_is_refused(overrides, message):
    with pytest.raises(pydantic.ValidationError, match=message):
        SelectionConfig.model_validate(config(**overrides))


def _commit_named(root: Path, name: str, data: bytes, message: str) -> Path:
    path = root / name
    path.write_bytes(data)
    _git(root, "add", name)
    _git(root, "commit", "-m", message)
    return path


def test_selection_sha_changes_when_a_named_file_changes_and_the_yaml_does_not(tmp_path):
    root, path = _committed_repo(tmp_path, b"a: 1\n")
    _commit_named(root, "excl.csv", b"one", "excl")
    cfg = SelectionConfig.model_validate(config(exclusions="excl.csv"))
    before = selection_record(root, probe_git(root), path, b"a: 1\n", cfg)
    _commit_named(root, "excl.csv", b"two", "excl two")

    after = selection_record(root, probe_git(root), path, b"a: 1\n", cfg)

    assert before.sha256 == _line_sha(("configs/sel.yaml", b"a: 1\n"), ("excl.csv", b"one"))
    assert after.sha256 == _line_sha(("configs/sel.yaml", b"a: 1\n"), ("excl.csv", b"two"))


def test_selection_record_refuses_an_untracked_named_file(tmp_path):
    root, path = _committed_repo(tmp_path, b"a: 1\n")
    (root / "excl.csv").write_bytes(b"one")
    cfg = SelectionConfig.model_validate(config(exclusions="excl.csv"))

    with pytest.raises(PublishRefused, match="excl.csv"):
        selection_record(root, probe_git(root), path, b"a: 1\n", cfg)


def test_selection_record_refuses_a_label_mapping_whose_bytes_differ_from_its_sha(tmp_path):
    root, path = _committed_repo(tmp_path, b"a: 1\n")
    _commit_named(root, "configs/mappings.json", b"{}", "mapping")
    cfg = SelectionConfig.model_validate(
        config(label_mode="mapped", taxonomy=TAXONOMY, label_mapping=MAPPING_REF)
    )

    with pytest.raises(PinMismatch, match="configs/mappings.json"):
        selection_record(root, probe_git(root), path, b"a: 1\n", cfg)


def _exclusions(root: Path, kind: str) -> str:
    root.mkdir(parents=True, exist_ok=True)
    (root / "excl.csv").write_text(f"source_id,kind,reason\n1,{kind},why\n")
    return "excl.csv"


@pytest.mark.parametrize(
    ("kind", "groups"),
    [
        ("rejected", ["s2"]),
        ("content_error", ["s2"]),
        ("private", ["s1", "s2"]),
        ("deleted", ["s1", "s2"]),
        ("no_confirmed", ["s1", "s2"]),
    ],
)
def test_exclusions_leave_out_rejected_and_content_error_groups_only(tmp_path, kind, groups):
    stage = tmp_path / "stage"
    stage_spec_part(stage, "s1", ["a"])
    stage_spec_part(stage, "s2", ["b"])
    fake = FakeS3()
    publish_pool(fake, stage)
    root = tmp_path / "root"
    cfg = SelectionConfig.model_validate(
        config(policy="latest", labels_ingest=None, exclusions=_exclusions(root, kind))
    )

    assert [ref.group for ref in resolve_selection(cfg, fake, root)] == groups


def test_exclusions_on_a_family_without_an_exclusions_hook_are_refused(tmp_path):
    root = tmp_path / "root"
    cfg = SelectionConfig.model_validate(
        config(
            family="mermaid",
            policy="latest",
            labels_ingest=None,
            exclusions=_exclusions(root, "rejected"),
        )
    )

    with pytest.raises(ValueError, match="mermaid"):
        resolve_selection(cfg, FakeS3(), root)


def test_pinned_selection_naming_an_excluded_group_is_refused(tmp_path):
    stage = tmp_path / "stage"
    s1 = stage_spec_part(stage, "s1", ["a"])
    fake = FakeS3()
    publish_pool(fake, stage)
    root = tmp_path / "root"
    cfg = SelectionConfig.model_validate(
        config(pinned={"s1": s1.ingest_id}, exclusions=_exclusions(root, "rejected"))
    )

    with pytest.raises(ValueError, match="s1"):
        resolve_selection(cfg, fake, root)
