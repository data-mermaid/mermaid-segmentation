"""The ``architecture`` section of ``model.json`` is a wire contract with delivered bundles.

``load_bundle`` rebuilds a model as ``MODEL_CLASSES[class](base_encoder=..., **kwargs)``, so the
class name and the kwarg keys are a contract with the bundle's consumers (see 'The deployed model'
in AGENTS.md). The fixtures in ``fixtures/model_json_architecture/`` record that shape, one file per
schema version.

Before the first deployment, change the kwargs and ``v{SCHEMA_VERSION}.json`` in place;
``SCHEMA_VERSION`` stays 1. After it, a kwargs change bumps ``SCHEMA_VERSION`` in
``mermaidseg/inference/bundle.py`` and adds ``v{N+1}.json``, coordinated with the consumers.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import torch

from mermaidseg.export import write_sidecar
from mermaidseg.inference.bundle import MODEL_JSON, SCHEMA_VERSION
from mermaidseg.io import REPO_ROOT, load_section
from mermaidseg.model.meta import MetaModel
from mermaidseg.model.models import MODEL_CLASSES
from tests.conftest import (
    CBM_CONCEPT_LAYOUT,
    NUM_CLASSES,
    cbm_concept_lookup,
    cbm_test_config,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "model_json_architecture"
MODEL_CONFIG = REPO_ROOT / "configs" / "model_config_cbm_dpt_lora_vitl.yaml"


def _load_fixture(version: int) -> dict:
    return json.loads((FIXTURE_DIR / f"v{version}.json").read_text())


def _sidecar_architecture(tmp_path: Path) -> dict:
    """The ``architecture`` section written for the committed model config, via the real path."""
    model = load_section(MODEL_CONFIG, "model")
    meta = MetaModel(
        run_name="contract",
        num_classes=NUM_CLASSES,
        model_kwargs=model,
        training_kwargs=cbm_test_config().training,
        device="cpu",
        concept_layout=CBM_CONCEPT_LAYOUT,
        source_to_target_lookup=torch.arange(NUM_CLASSES),
        source_to_concepts_lookup=cbm_concept_lookup(),
        model=torch.nn.Linear(1, 1),
    )
    write_sidecar(
        tmp_path,
        run_name="contract",
        model_class=meta.model_name,
        model_kwargs=meta.model_kwargs,
        encoder_config={},
        id2label={0: "ignore"},
        concept_id2name={0: "c"},
        input_size=model.input_size,
        mean=(0.5,) * 3,
        std=(0.25,) * 3,
        label_space={},
        lineage={},
    )
    return json.loads((tmp_path / MODEL_JSON).read_text())["architecture"]


def test_sidecar_architecture_matches_the_fixture_for_the_current_schema_version(tmp_path: Path):
    fixture = _load_fixture(SCHEMA_VERSION)
    architecture = _sidecar_architecture(tmp_path)

    actual = {
        "class": architecture["class"],
        "architecture_keys": sorted(architecture),
        "kwargs_keys": sorted(architecture["kwargs"]),
    }
    expected = {key: fixture[key] for key in actual}
    assert actual == expected, (
        "architecture changed: before the first deployment, update fixtures/"
        f"model_json_architecture/v{SCHEMA_VERSION}.json in place; after it, bump SCHEMA_VERSION "
        f"in mermaidseg/inference/bundle.py, add v{SCHEMA_VERSION + 1}.json and coordinate "
        "with the bundle's consumers"
    )


def test_model_constructor_takes_exactly_the_fixture_kwargs():
    fixture = _load_fixture(SCHEMA_VERSION)
    parameters = inspect.signature(MODEL_CLASSES[fixture["class"]].__init__).parameters

    assert set(parameters) - {"self"} == set(fixture["kwargs_keys"]) | {"base_encoder"}
