"""Tests for the pure resolution of a version build: the registry's drops."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from seed_fixtures import TAXONOMY

from pool.test_stage import FAMILY, SOURCE
from segdata_etl.pool.build import _registry_drops
from segdata_spec.manifest import IngestRef
from segdata_spec.pool import LabelRegistry, SeedInfo


def _registry(**overrides: Any) -> LabelRegistry:
    """A registry staged with parts s1 and s2, built through the spec model."""
    fields: dict[str, Any] = {
        "schema_version": 1,
        "ingest_id": "20261207-aaaaaaa",
        "family": FAMILY,
        "created_at": datetime(2026, 12, 7, tzinfo=UTC),
        "source": SOURCE,
        "files": {},
        "content_sha256": "a" * 64,
        "etl": {
            "package": "segdata-etl",
            "command": "test",
            "git_sha": "0" * 40,
            "git_dirty": False,
            "uv_lock_sha256": "0" * 64,
        },
        "parts": {"s1": "20261207-1111111", "s2": "20261207-2222222"},
    }
    return LabelRegistry.model_validate({**fields, **overrides})


def _refs(s2: str = "20261207-2222222") -> list[IngestRef]:
    return [
        IngestRef(group="s1", ingest_id="20261207-1111111", sha256="1" * 64),
        IngestRef(group="s2", ingest_id=s2, sha256="2" * 64),
    ]


def test_registry_drops_are_its_seeds_when_the_refs_are_its_parts():
    seed = SeedInfo(pin=TAXONOMY, dropped={"a": 5})

    assert _registry_drops(_registry(seed=seed, dropped={"z": 9}), _refs()) == {"a": 5}


def test_registry_drops_are_its_own_when_it_has_no_seed_and_the_refs_are_its_parts():
    assert _registry_drops(_registry(dropped={"z": 9}), _refs()) == {"z": 9}


def test_registry_drops_are_empty_when_one_ref_differs_from_its_part():
    registry = _registry(dropped={"z": 9})

    assert _registry_drops(registry, _refs(s2="20261207-3333333")) == {}


def test_registry_drops_are_empty_when_the_registry_records_no_parts():
    assert _registry_drops(_registry(parts=None, dropped={"z": 9}), _refs()) == {}
