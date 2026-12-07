import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from segdata_spec.errors import ChecksumMismatch
from segdata_spec.manifest import (
    FileEntry,
    IngestRef,
    Manifest,
    Pin,
    Selection,
    check_file_entry,
    dump_manifest,
)

SHA = "a" * 64


def _manifest_dict() -> dict:
    return {
        "schema_version": 1,
        "dataset": "coralnet",
        "version": "20261120-ab12cd3",
        "kind": "points",
        "created_at": "2026-11-20T10:00:00Z",
        "image_store": {"bucket": "seg-bucket", "prefix": "images/coralnet/", "owner": "segdata"},
        "etl": {
            "package": "segdata-etl",
            "command": "segdata build coralnet",
            "git_sha": "ab12cd3",
            "git_dirty": False,
            "uv_lock_sha256": SHA,
        },
        "source": {"type": "coralnet-scrape", "uri": "s3://src/", "revision": "run-1"},
        "parents": [
            {"dataset": "coralnet-raw", "version": "20261101-1234567", "manifest_sha256": SHA}
        ],
        "label_mapping": {
            "source": "cleaned_up_rerun_json",
            "sha256": SHA,
            "n_labels": 10,
            "n_mapped": 4,
            "git_ref": "e0d3876",
            "path": "configs/mapping.json",
            "blob": "f" * 40,
        },
        "files": {"images.parquet": {"sha256": SHA, "bytes": 123, "rows": 2}},
        "stats": {
            "n_images": 2,
            "n_points": 5,
            "n_groups": 1,
            "image_bytes": 999,
            "dropped": {"label_unnamed": 3},
        },
        "diff_from_parent": {
            "images_added": 1,
            "images_removed": 0,
            "images_changed": 0,
            "points_added": 5,
            "points_removed": 0,
        },
    }


def test_dump_round_trips_and_is_byte_stable():
    manifest = Manifest.model_validate(_manifest_dict())

    data = dump_manifest(manifest)

    assert Manifest.model_validate_json(data) == manifest
    assert dump_manifest(Manifest.model_validate_json(data)) == data
    assert data.endswith(b"\n")


@pytest.mark.parametrize(
    ("version", "valid"),
    [
        ("20261120-ab12cd3", True),
        ("20261120-ab12cd3-2", True),
        ("20261120-ab12cd", False),
        ("20261120-AB12CD3", False),
    ],
)
def test_manifest_version_format(version, valid):
    raw = {**_manifest_dict(), "version": version}

    if valid:
        assert Manifest.model_validate(raw).version == version
    else:
        with pytest.raises(ValidationError):
            Manifest.model_validate(raw)


@pytest.mark.parametrize(
    ("prefix", "valid"),
    [("images/ds/", True), ("", True), ("images/ds", False)],
)
def test_image_store_prefix_is_empty_or_ends_with_a_slash(prefix, valid):
    raw = _manifest_dict()
    raw["image_store"]["prefix"] = prefix

    if valid:
        assert Manifest.model_validate(raw).image_store.prefix == prefix
    else:
        with pytest.raises(ValidationError, match="prefix"):
            Manifest.model_validate(raw)


def test_a_manifest_without_a_taxonomy_pin_loads_and_dumps_without_the_key():
    manifest = Manifest.model_validate(_manifest_dict())

    assert manifest.taxonomy is None
    assert "taxonomy" not in json.loads(dump_manifest(manifest))


def test_a_taxonomy_pin_round_trips_in_the_manifest():
    pin = {"name": "mermaid-benthic", "version": "20261124-e6abfad", "manifest_sha256": SHA}
    manifest = Manifest.model_validate({**_manifest_dict(), "taxonomy": pin})

    data = dump_manifest(manifest)

    assert json.loads(data)["taxonomy"] == pin
    assert Manifest.model_validate_json(data).taxonomy == Pin.model_validate(pin)
    assert Manifest.model_validate_json(data) == manifest


_DATA = b"parquet bytes"
_SHA = hashlib.sha256(_DATA).hexdigest()


def test_check_file_entry_returns_matching_bytes() -> None:
    entry = FileEntry(sha256=_SHA, bytes=len(_DATA), rows=1)

    assert check_file_entry(entry, _DATA, "table x") == _DATA


@pytest.mark.parametrize(
    ("entry", "data", "message"),
    [
        (FileEntry(sha256=_SHA, bytes=len(_DATA), rows=1), None, "table x is missing"),
        (FileEntry(sha256=_SHA, bytes=len(_DATA) + 1, rows=1), _DATA, "table x does not match"),
        (
            FileEntry(sha256=hashlib.sha256(b"other bytes").hexdigest(), bytes=len(_DATA), rows=1),
            _DATA,
            "table x does not match",
        ),
    ],
    ids=["missing", "wrong-size", "wrong-sha"],
)
def test_check_file_entry_refuses_a_bad_file(
    entry: FileEntry, data: bytes | None, message: str
) -> None:
    with pytest.raises(ChecksumMismatch, match=message):
        check_file_entry(entry, data, "table x")


_V2_KEYS = {"pool", "ingests", "labels_ingest", "selection"}
_INGESTS = [
    {"group": "s1", "ingest_id": "20261206-abcdef0", "sha256": "b" * 64},
    {"group": "s2", "ingest_id": "20261205-1234567", "sha256": "c" * 64},
]
_REGISTRY = {"ingest_id": "20261206-fedcba9", "sha256": "e" * 64}
_SELECTION = {
    "path": "configs/datasets/coralnet-raw.yaml",
    "git_sha": "ab12cd3",
    "sha256": "d" * 64,
    "policy": "pinned",
}


def _v3_dict() -> dict:
    raw = {**_manifest_dict(), "schema_version": 3}
    del raw["parents"], raw["diff_from_parent"]
    return {
        **raw,
        "pool": "coralnet",
        "ingests": _INGESTS,
        "labels_ingest": _REGISTRY,
        "selection": _SELECTION,
    }


def _v2_dict() -> dict:
    return {**_v3_dict(), "schema_version": 2, "labels_ingest": _REGISTRY["ingest_id"]}


def test_a_v3_manifest_round_trips_without_the_v1_parent_keys():
    manifest = Manifest.model_validate(_v3_dict())

    data = dump_manifest(manifest)

    dumped = json.loads(data)
    assert "parents" not in dumped
    assert "diff_from_parent" not in dumped
    assert dumped["ingests"] == _INGESTS
    assert dumped["selection"] == _SELECTION
    assert (dumped["pool"], dumped["labels_ingest"]) == ("coralnet", _REGISTRY)
    assert Manifest.model_validate_json(data) == manifest
    assert manifest.ingests[1] == IngestRef(
        group="s2", ingest_id="20261205-1234567", sha256="c" * 64
    )
    assert manifest.selection == Selection.model_validate(_SELECTION)


def test_a_v1_manifest_dumps_to_the_committed_bytes():
    committed = (Path(__file__).parent / "fixtures" / "manifest_v1.json").read_bytes()

    data = dump_manifest(Manifest.model_validate(_manifest_dict()))

    assert data == committed
    assert not _V2_KEYS & json.loads(data).keys()


def test_a_published_v2_manifest_dumps_to_its_published_bytes():
    # datasets/catlin_seaview/20261207-3a2c5c5/manifest.json, as published.
    published = (Path(__file__).parent / "fixtures" / "manifest_v2.json").read_bytes()

    manifest = Manifest.model_validate_json(published)

    assert manifest.labels_ingest == "20261207-ce96fdc"
    assert dump_manifest(manifest) == published


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pool", "coralnet"),
        ("ingests", _INGESTS),
        ("labels_ingest", _REGISTRY),
        ("selection", _SELECTION),
    ],
)
def test_a_v1_manifest_refuses_a_v2_field(field, value):
    with pytest.raises(ValidationError, match="schema_version 1"):
        Manifest.model_validate({**_manifest_dict(), field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("parents", _manifest_dict()["parents"]),
        ("diff_from_parent", _manifest_dict()["diff_from_parent"]),
    ],
)
def test_a_v3_manifest_refuses_a_v1_parent_field(field, value):
    with pytest.raises(ValidationError, match="schema_version 3"):
        Manifest.model_validate({**_v3_dict(), field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [("pool", None), ("labels_ingest", None), ("selection", None), ("ingests", [])],
)
def test_a_v3_manifest_requires_every_pool_field(field, value):
    with pytest.raises(ValidationError, match="schema_version 3"):
        Manifest.model_validate({**_v3_dict(), field: value})


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({**_v3_dict(), "labels_ingest": "20261206-fedcba9"}, "schema_version 3"),
        ({**_v2_dict(), "labels_ingest": _REGISTRY}, "schema_version 2"),
    ],
)
def test_a_pooled_manifest_refuses_the_other_versions_registry_form(raw, match):
    with pytest.raises(ValidationError, match=match):
        Manifest.model_validate(raw)
