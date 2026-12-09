"""Tests for ``kedro run --pipelines=coralnet_mappings_snapshot``: the live CoralNet label mappings as a snapshot JSON."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kedro_run import run_pipeline, unwrapped

from segdata_etl.label_maps.coralnet_api import CoralNetLabelMapping, CoralNetLabelMappings

_ACROPORA = CoralNetLabelMapping(
    id="a",
    benthic_attribute_id="b1",
    benthic_attribute_name="Acropora",
    growth_form_id="g1",
    growth_form_name="Branching",
    provider="CoralNet",
    provider_id=82,
    provider_label="Acropora (branching)",
)
_MAPPINGS = CoralNetLabelMappings(
    records={82: _ACROPORA}, source="api", fetched_at="2026-12-08T10:00:00+00:00"
)

# The snapshot bytes of _MAPPINGS, written out by hand.
_EXPECTED = (
    "{\n"
    '  "fetched_at": "2026-12-08T10:00:00+00:00",\n'
    f'  "sha256": "{_MAPPINGS.sha256}",\n'
    '  "records": [\n'
    "    {\n"
    '      "id": "a",\n'
    '      "benthic_attribute_id": "b1",\n'
    '      "benthic_attribute_name": "Acropora",\n'
    '      "growth_form_id": "g1",\n'
    '      "growth_form_name": "Branching",\n'
    '      "provider": "CoralNet",\n'
    '      "provider_id": 82,\n'
    '      "provider_label": "Acropora (branching)"\n'
    "    }\n"
    "  ]\n"
    "}\n"
).encode()


def _patch_fetch(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    def fetch() -> CoralNetLabelMappings:
        calls.append("fetch")
        return _MAPPINGS

    monkeypatch.setattr("segdata_etl.catalog_datasets.fetch_coralnet_label_mappings", fetch)


def test_snapshot_is_written_at_the_repo_relative_path_as_the_mappings_json(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    _patch_fetch(monkeypatch, calls)
    (repo / "configs").mkdir()

    run_pipeline("coralnet_mappings_snapshot", {"snapshot_out": "configs/mappings.json"})

    assert (repo / "configs" / "mappings.json").read_bytes() == _EXPECTED
    assert json.loads(_EXPECTED) == _MAPPINGS.to_json()
    assert calls == ["fetch"]


def test_a_null_snapshot_out_is_refused_before_the_fetch(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    _patch_fetch(monkeypatch, calls)

    with pytest.raises(Exception) as caught:
        run_pipeline("coralnet_mappings_snapshot", {})

    error = unwrapped(caught.value)
    assert isinstance(error, ValueError)
    assert "RepoTextDataset needs `target`" in str(error)
    assert calls == []
