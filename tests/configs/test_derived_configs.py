"""The derived configs a committed training config names were built from the files and pins it reads."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

from mermaidseg.config import TrainingConfig
from mermaidseg.dataset_reconciliation.artifact_meta import read_sidecar
from mermaidseg.dataset_reconciliation.label_space import (
    check_label_space_tables,
    label_keys_sha1,
    read_label_space,
    read_label_space_meta,
)

_REPO = Path(__file__).resolve().parents[2]
_DERIVED_KEYS = ("concept_removal", "concept_source_mask")
_DATA_CONFIG = _REPO / "configs" / "data_config.yaml"


def _find_training_configs(root: Path) -> list[Path]:
    """Every YAML under ``root`` whose top level is a mapping with a ``training`` key."""
    found = []
    for path in sorted(root.rglob("*.yaml")):
        parsed = yaml.safe_load(path.read_text())
        if isinstance(parsed, dict) and "training" in parsed:
            found.append(path)
    return found


# The single pre-lineage model describes a historical export. Its original
# inputs are pinned by the export commit, independently of active training.
_ATTESTED = _REPO / "configs/training_config_final_nov16_2026.yaml"
_TRAINING_CONFIGS = [p for p in _find_training_configs(_REPO / "configs") if p != _ATTESTED]


def _training_section(config: Path) -> dict:
    return yaml.safe_load(config.read_text())["training"]


_LABEL_SPACE_DIRS = sorted(path for path in (_REPO / "configs" / "label_spaces").glob("*/"))
_LABEL_SPACE_CONFIGS = [c for c in _TRAINING_CONFIGS if _training_section(c).get("label_space")]
# training key -> label space meta key of the sha1 of the file it names.
_LABEL_SPACE_FILES = {
    "concept_mapping_path": "concepts_csv_sha1",
    "concept_removal": "concept_removal_sha1",
    "concept_source_mask": "concept_source_mask_sha1",
}


def _derived_csvs(config: Path) -> list[Path]:
    section = _training_section(config)
    return [_REPO / section[key] for key in _DERIVED_KEYS if section.get(key)]


def test_a_committed_training_config_names_a_derived_csv():
    assert any(_derived_csvs(config) for config in _TRAINING_CONFIGS)


@pytest.mark.parametrize("config", _TRAINING_CONFIGS, ids=lambda path: path.name)
def test_the_derived_csvs_were_built_against_the_configs_concept_table(config):
    table_sha1 = hashlib.sha1(
        (_REPO / _training_section(config)["concept_mapping_path"]).read_bytes()
    ).hexdigest()

    for csv in _derived_csvs(config):
        assert read_sidecar(csv, artifact="derived config")["concepts_csv_sha1"] == table_sha1, (
            csv.name
        )


def _file_sha1_or_none(value: str) -> str | None:
    return hashlib.sha1((_REPO / value).read_bytes()).hexdigest() if value else None


def _label_space_meta(config: Path) -> dict:
    return read_label_space_meta(_REPO / _training_section(config)["label_space"])


def _pins(data_section: dict) -> dict:
    """``{dataset: (version, manifest_sha256), "taxonomy": (...)}`` of a data section."""
    entries = {**data_section["datasets"], "taxonomy": data_section["taxonomy"]}
    return {name: (e["version"], e["manifest_sha256"]) for name, e in entries.items()}


def test_a_committed_training_config_names_a_label_space():
    assert _LABEL_SPACE_CONFIGS


@pytest.mark.parametrize("config", _LABEL_SPACE_CONFIGS, ids=lambda path: path.name)
def test_the_label_space_was_built_from_the_configs_label_keys(config):
    training = TrainingConfig.model_validate(_training_section(config))

    assert _label_space_meta(config)["label_keys_sha1"] == label_keys_sha1(training)


@pytest.mark.parametrize("config", _LABEL_SPACE_CONFIGS, ids=lambda path: path.name)
def test_the_label_space_was_built_from_the_configs_concept_files(config):
    section = _training_section(config)
    meta = _label_space_meta(config)

    for key, meta_key in _LABEL_SPACE_FILES.items():
        assert meta[meta_key] == _file_sha1_or_none(section[key]), key


@pytest.mark.parametrize("config", _LABEL_SPACE_CONFIGS, ids=lambda path: path.name)
def test_the_label_space_was_built_from_the_data_configs_pins(config):
    data_version = _label_space_meta(config)["data_version"]
    data_section = yaml.safe_load(_DATA_CONFIG.read_text())["data"]

    assert _pins(data_version) == _pins(data_section)


def test_a_label_space_directory_is_committed():
    assert _LABEL_SPACE_DIRS


@pytest.mark.parametrize("directory", _LABEL_SPACE_DIRS, ids=lambda path: path.name)
def test_committed_label_spaces_pass_their_table_checks(directory):
    check_label_space_tables(read_label_space(directory))


def test_discovery_returns_every_yaml_with_a_training_section_sorted(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "nested" / "b").mkdir(parents=True)
    first = tmp_path / "a" / "training_config_x.yaml"
    second = tmp_path / "nested" / "b" / "exp.yaml"
    first.write_text("training: {}\n")
    second.write_text("training:\n  label_space: x\n")
    (tmp_path / "other.yaml").write_text("data: {}\n")

    assert _find_training_configs(tmp_path) == [first, second]


def _sidecar_versions(csv: Path) -> dict[str, str]:
    """``{dataset: version}`` a removal list or a source mask records."""
    meta = read_sidecar(csv, artifact="derived config")
    if "dataset_versions" in meta:
        return {name: meta["dataset_versions"][name] for name in meta["datasets_counted"]}
    return {meta["dataset"]: meta["dataset_version"]}


@pytest.mark.parametrize("config", _TRAINING_CONFIGS, ids=lambda path: path.name)
def test_the_derived_csvs_were_built_against_the_data_configs_versions(config):
    datasets = yaml.safe_load(_DATA_CONFIG.read_text())["data"]["datasets"]

    for csv in _derived_csvs(config):
        for name, version in _sidecar_versions(csv).items():
            assert version == datasets[name]["version"], (csv.name, name)


def test_the_removal_list_counts_exactly_the_datasets_the_data_config_trains_on():
    datasets = yaml.safe_load(_DATA_CONFIG.read_text())["data"]["datasets"]
    trained = {name for name, entry in datasets.items() if entry.get("train")}

    for config in _TRAINING_CONFIGS:
        for csv in _derived_csvs(config):
            meta = read_sidecar(csv, artifact="derived config")
            if "datasets_counted" in meta:
                assert set(meta["datasets_counted"]) == trained, csv.name


def test_the_source_mask_dataset_is_trained_on():
    datasets = yaml.safe_load(_DATA_CONFIG.read_text())["data"]["datasets"]

    for config in _TRAINING_CONFIGS:
        for csv in _derived_csvs(config):
            meta = read_sidecar(csv, artifact="derived config")
            if "dataset" in meta:
                assert datasets[meta["dataset"]].get("train"), csv.name


def test_attested_layout_still_describes_the_november_export():
    training = TrainingConfig.model_validate(_training_section(_ATTESTED))
    space = read_label_space(_REPO / training.label_space)
    assert space.meta["label_keys_sha1"] == label_keys_sha1(training)
    assert space.meta["concept_removal_sha1"] == _file_sha1_or_none(training.concept_removal)
    assert space.meta["concepts_csv_sha1"] == "b55540ec6b964a08fbd280dc6f9639a95d3394b9"
    assert space.meta["concept_source_mask_sha1"] == "f6097f641b734a7cf4089b4923dba002f02de582"
    assert len(space.classes) == 79 and len(space.concepts) == 349


@pytest.mark.parametrize("config", _TRAINING_CONFIGS, ids=lambda path: path.name)
def test_current_runs_share_coverage_based_label_space(config):
    section = _training_section(config)
    assert section["label_space"] == "configs/label_spaces/cbm_final"
    assert section["concept_removal"] == "configs/concept_removals/min_coverage_trainval.csv"
