"""Config schema: committed configs validate; unknown keys, missing keys and unknown names raise."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from mermaidseg.config import REPO_ROOT, RunConfig, lookup_class, validate_section
from mermaidseg.io import load_section, setup_config

_REPO = Path(__file__).resolve().parents[2]
_CONFIGS = _REPO / "configs"

_FILES = {
    "data": "data_config.yaml",
    "training": "training_config_cbm_final.yaml",
    "model": "model_config_cbm_dpt_lora_vitl.yaml",
    "logger": "logger_config.yaml",
}


def _committed_paths() -> dict[str, str]:
    return {section: str(_CONFIGS / name) for section, name in _FILES.items()}


def _mutated(
    tmp_path: Path, section: str, mutate: Callable[[dict[str, Any]], None]
) -> dict[str, str]:
    """The committed setup_config input with the ``section`` file written after ``mutate``."""
    raw = yaml.safe_load((_CONFIGS / _FILES[section]).read_text())
    mutate(raw[section])
    path = tmp_path / f"{section}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return {**_committed_paths(), section: str(path)}


def _set(*keys: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def mutate(section: dict[str, Any]) -> None:
        for key in keys[:-1]:
            section = section[key]
        section[keys[-1]] = value

    return mutate


@pytest.mark.parametrize(
    ("section", "keys"),
    [
        ("training", ("distance_loss",)),
        ("data", ("datasets", "coralnet", "vall")),
    ],
)
def test_unknown_key_raises_naming_the_file(tmp_path: Path, section: str, keys: tuple[str, ...]):
    paths = _mutated(tmp_path, section, _set(*keys, value={}))
    with pytest.raises(ValueError, match=f"{section}.yaml"):
        setup_config(paths)


def test_a_training_config_without_a_label_space_raises_naming_the_key(tmp_path: Path):
    paths = _mutated(tmp_path, "training", lambda section: section.pop("label_space"))
    with pytest.raises(ValueError, match=r"(?s)training\.yaml.*label_space"):
        setup_config(paths)


@pytest.mark.parametrize(
    ("section", "keys"),
    [
        ("model", ("name",)),
    ],
)
def test_unknown_name_raises(tmp_path: Path, section: str, keys: tuple[str, ...]):
    paths = _mutated(tmp_path, section, _set(*keys, value="Unknown"))
    with pytest.raises(ValueError, match="Unknown"):
        setup_config(paths)


@pytest.mark.parametrize(
    "missing", [["data"], ["model", "logger"], ["data", "model", "training", "logger"]]
)
def test_setup_config_without_a_section_path_raises_naming_the_missing_sections(
    missing: list[str],
):
    paths = {k: v for k, v in _committed_paths().items() if k not in missing}
    with pytest.raises(ValueError, match="missing") as excinfo:
        setup_config(paths)
    assert all(name in str(excinfo.value) for name in missing)


@pytest.mark.parametrize("steps", [0, -1])
def test_a_non_positive_checkpoint_interval_raises_naming_the_file(tmp_path: Path, steps: int):
    paths = _mutated(tmp_path, "training", _set("checkpoint_every_steps", value=steps))
    with pytest.raises(
        ValueError, match=r"(?s)training\.yaml.*checkpoint_every_steps.*greater than 0"
    ):
        setup_config(paths)


def test_a_checkpoint_interval_of_one_validates(tmp_path: Path):
    paths = _mutated(tmp_path, "training", _set("checkpoint_every_steps", value=1))
    assert setup_config(paths).training.checkpoint_every_steps == 1


def test_committed_sagemaker_logger_config_validates():
    logger = load_section(_CONFIGS / "logger_config_sagemaker.yaml", "logger")
    assert logger.root.tracker == "mlflow"


def test_a_training_config_that_sets_the_run_time_distributed_key_raises_naming_it(
    tmp_path: Path,
):
    paths = _mutated(tmp_path, "training", _set("distributed", value=False))
    with pytest.raises(ValueError, match=r"training\.yaml: training\.distributed"):
        setup_config(paths)


def test_wandb_key_under_the_mlflow_tracker_raises_naming_the_file():
    raw = {
        "logger": {
            "tracker": "mlflow",
            "experiment_name": "e",
            "train_log_interval": 1,
            "wandb_project": "p",
        }
    }
    with pytest.raises(ValueError, match=r"(?s)^cfg\.yaml: .*wandb_project"):
        validate_section(raw, "logger", "cfg.yaml")


def test_string_none_split_raises(tmp_path: Path):
    paths = _mutated(tmp_path, "data", _set("datasets", "mermaid", "val", value="None"))
    with pytest.raises(ValueError, match="mermaid.val"):
        setup_config(paths)


class _First:
    pass


class _Second:
    pass


def test_lookup_class_rejects_an_unknown_name_listing_the_allowed_names_sorted():
    with pytest.raises(ValueError, match=r"'SGD'.*\['First', 'Second'\]"):
        lookup_class({"Second": _Second, "First": _First}, "optimizer", "SGD")


@pytest.mark.parametrize(
    "training_file", ["training_config_cbm_final.yaml", "training_config_cbm_final_hires.yaml"]
)
def test_resolved_committed_config_loads_under_weights_only_with_paths_as_text(
    tmp_path: Path, training_file: str
):
    cfg = setup_config({**_committed_paths(), "training": str(_CONFIGS / training_file)})
    path = tmp_path / "ckpt.pt"
    torch.save({"config": cfg.to_dict()}, path)
    loaded = torch.load(path, weights_only=True)["config"]
    assert loaded["data"]["datasets"]["coralnet"]["split_file"] == "configs/splits/coralnet.csv"


def test_a_run_config_dumped_by_to_dict_validates_back_to_an_equal_config():
    cfg = setup_config(_committed_paths(), resolution=64)
    cfg.run_name = "run"
    cfg.training.distributed = False

    assert RunConfig.model_validate(cfg.to_dict()) == cfg


def test_to_dict_is_the_plain_data_of_the_loaded_files_without_unset_keys():
    plain = setup_config(_committed_paths()).to_dict()

    assert list(plain) == ["data", "model", "training", "logger"]
    # Keys the file leaves out of a dataset entry, and the run-time keys, stay absent.
    mermaid = plain["data"]["datasets"]["mermaid"]
    assert set(mermaid) == {"version", "manifest_sha256", "train"}
    assert set(mermaid["train"]) == {"groups", "transform"}
    assert "distributed" not in plain["training"]
    assert plain["data"]["datasets"]["coralnet"]["split_file"] == "configs/splits/coralnet.csv"
    assert plain["logger"]["tracker"] == "wandb"


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("configs/class_to_concepts.csv", REPO_ROOT / "configs" / "class_to_concepts.csv"),
        ("/elsewhere/mapping.csv", Path("/elsewhere/mapping.csv")),
    ],
)
def test_concept_mapping_file_resolves_a_relative_path_against_the_repo_and_keeps_an_absolute_one(
    given: str, expected: Path
):
    training = load_section(_CONFIGS / _FILES["training"], "training")
    training.concept_mapping_path = given

    assert training.concept_mapping_file() == expected


@pytest.mark.parametrize(
    "raw",
    [{"model": {}, "extra": 1}],
)
def test_validate_section_rejects_any_top_level_keys_but_the_section(raw: dict[str, Any]):
    with pytest.raises(ValueError, match=r"^cfg\.yaml: expected the single top-level key 'model'"):
        validate_section(raw, "model", "cfg.yaml")


@pytest.mark.parametrize(
    "key", [("loss", "taxonomic_logit_l2_weight"), ("taxonomic_loss", "rank_relu_weight")]
)
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_invalid_taxonomy_penalty_weights(tmp_path, key, value):
    with pytest.raises(ValueError, match=key[-1]):
        setup_config(_mutated(tmp_path, "training", _set(*key, value=value)))


def test_production_has_no_optional_penalties():
    for path in _CONFIGS.glob("training_config_cbm_final*.yaml"):
        cfg = load_section(path, "training")
        assert cfg.loss.taxonomic_logit_l2_weight == cfg.taxonomic_loss.rank_relu_weight == 0
