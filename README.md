# MermaidSeg

Codebase for the training, evaluation and usage of image segmentation models of coral data.
The codebase contains data loaders, augmentations, preprocessors, models, training & evaluation scripts.

- [Usage](#usage)
  - [Quick start](#quick-start)
  - [Architecture overview](#architecture-overview)
  - [Running Tests](#running-tests)
  - [Common Commands](#common-commands)
- [Model Serialization Strategy](#model-serialization-strategy)
- [Concept Bottleneck Models](#concept-bottleneck-models)
- [Documentation](#documentation)

## Usage

The step-by-step procedures are in [docs/runbooks/](docs/runbooks/README.md): setup, data, training on Slurm and SageMaker, export and evaluation. To propose a change to the model, see [Propose a model change](CONTRIBUTING.md#propose-a-model-change).

### Quick start

```bash
git clone https://github.com/data-mermaid/mermaid-segmentation.git
cd mermaid-segmentation
uv sync --locked --extra wandb
```

You also need AWS credentials for S3 and a Hugging Face token for the gated DINOv3 models. [Set up a development environment](docs/runbooks/set-up-dev-environment.md) has the full steps.

Python code does not read `.env`. Load it into the shell with `set -a; source .env; set +a`, or use direnv.

#### Inference only

`uv sync --locked --no-default-groups` installs just what loading an exported bundle and predicting needs. An env made this way cannot train or export; add `--extra training` (or `--extra wandb` / `--extra mlflow`, which include it) to get that stack. A plain `uv sync` already includes it. `uv run` syncs the default groups too, so in this env run code with `uv run --no-default-groups ...` (or set `UV_NO_DEFAULT_GROUPS=1`); a plain `uv run` puts the training stack back.

```python
from mermaidseg.inference.bundle import load_bundle
from mermaidseg.inference.predictor import CBMPredictor

bundle = load_bundle("<bundle dir>", "cpu")
predictor = CBMPredictor.from_bundle(bundle, amp_dtype=None)
# image_rgb: HxWx3 uint8 RGB array; points are (row, col) in source pixels
class_probs, concept_probs = predictor.predict_points(image_rgb, [[row, col], ...])
```

### Architecture overview

```text
scripts/train.py
  -> mermaidseg/training.py
       configs validated by mermaidseg/config.py (strict pydantic models)
       datasets from mermaidseg/data/, read from the cache that scripts/sync_data.py fills
       labels and concepts from mermaidseg/dataset_reconciliation/
       MetaModel (mermaidseg/model/meta.py), Logger over a wandb or MLflow tracker (mermaidseg/logger.py)
  -> outputs/model_checkpoints/<run>/
       model_step* checkpoints (with lineage; model_preempt* on Slurm; model_final at the end of a run), config.yaml, model.json, label_space/
  -> scripts/export.py (mermaidseg/export.py)
  -> bundle: weights.safetensors + model.json + label_space/
  -> mermaidseg/inference/
       load_bundle (bundle.py), preprocess (preprocess.py), CBMPredictor (predictor.py)
       used by scripts/evaluate.py
```

`scripts/train.py` is the only training entrypoint. Each compute substrate has a thin launcher that runs it with the same config: your shell (local), `slurm/launch_final.sh` (Slurm) and `scripts/sagemaker/` (SageMaker). The Architecture section of `AGENTS.md` describes how the parts fit together.

### Running Tests

```bash
uv sync --locked --group tests --extra wandb --extra mlflow
```

CI installs both tracker extras; without the `mlflow` extra the MLflow tracker tests skip. It runs this selection (`.github/workflows/tests.yml`). Use it before you open a PR:

```bash
uv run --group tests --extra wandb --extra mlflow pytest -m "not slow and not integration and not live"
```

`pyproject.toml` defines these markers:

| Marker | Meaning |
|---|---|
| `live` | Needs S3 or CoralNet access. Deselected by default through `addopts`. |
| `slow` | Slow tests. |
| `integration` | Integration tests. |
| `smoke` | Fast offline smoke tests of the training pipeline wiring. |

Tests that need a GPU skip when none is available.

A test for `<path>/<name>.py` lives at `tests/<path>/test_<name>.py`. For example, the tests for `mermaidseg/logger.py` are in `tests/mermaidseg/test_logger.py`:

```bash
uv run pytest tests/mermaidseg/test_logger.py -v
```

To run the `live` tests, select them with `-m live`.

CI also runs the coralnet-scraper, segdata-etl and segdata-spec suites. See the Tests sections of [packages/coralnet-scraper/README.md](packages/coralnet-scraper/README.md#tests), [packages/segdata-etl/README.md](packages/segdata-etl/README.md#tests) and [packages/segdata-spec/README.md](packages/segdata-spec/README.md#tests).

### Common Commands

```bash
uv lock --check                        # lockfile matches pyproject.toml
uv run --group lint ruff check         # lint
uv run --group lint ruff format --check
uv run --group lint mypy               # type check
uv run --group lint pre-commit run --all-files
```

CI runs the equivalent of the first four commands (`.github/workflows/lint.yml`) when Python files, `pyproject.toml` or `uv.lock` change.

The commands that sync the data cache (`scripts/sync_data.py`), launch training and follow SageMaker jobs (`make sm-*`) are in the [runbooks](docs/runbooks/README.md).

## Model Serialization Strategy

The project uses two formats.

**Checkpoints.** Training and resume checkpoints are `torch.save` pickles. They hold the full state (model, optimizer and scheduler) that a resume needs. The code loads them with `weights_only=True` (`read_checkpoint` in `mermaidseg/checkpoint.py`). No production call site uses `weights_only=False`. Load every checkpoint with `weights_only=True`.

**Bundle.** The deployable bundle is SafeTensors, `model.json` and a `label_space/` directory (`export_bundle` in `mermaidseg/export.py`, `load_bundle` in `mermaidseg/inference/bundle.py`). `model.json` carries the architecture, label and concept maps, preprocessing, lineage and the sha256 of the weights, so a bundle describes itself. `label_space/` holds the label space files that the run trained on; `load_bundle` ignores it.

## Concept Bottleneck Models

Non-taxonomic concept metrics in `mermaidseg/model/eval.py` are multiclass `Accuracy` with a hard-coded `num_classes=3` and `ignore_index=0`: class 0 is excluded from the metric, and the other two classes are the concept's two states. Taxonomic concepts use `Accuracy` with `num_classes` set to each rank's channel count plus one; class 0 is the not-given value and is ignored. `ConceptLayout` in `mermaidseg/dataset_reconciliation/concept_ranks.py` gives those counts from the label space's ordered concept channel names, and `MetaModel` passes them to the model as `rank_widths`.

## Documentation

| Document | Covers |
|---|---|
| [docs/runbooks/README.md](docs/runbooks/README.md) | Index of the runbooks |
| [docs/runbooks/set-up-dev-environment.md](docs/runbooks/set-up-dev-environment.md) | Setting up a development environment |
| [docs/runbooks/set-up-slurm.md](docs/runbooks/set-up-slurm.md) | Setting up the Slurm cluster |
| [docs/runbooks/training-datasets.md](docs/runbooks/training-datasets.md) | Pinned dataset versions, filling the data cache, and adding a dataset |
| [docs/runbooks/coralnet-data.md](docs/runbooks/coralnet-data.md) | Recreating or updating the CoralNet data end to end |
| [docs/runbooks/derived-configs.md](docs/runbooks/derived-configs.md) | Regenerating the concept removal list, the concept source mask and the label space |
| [docs/runbooks/train-on-slurm.md](docs/runbooks/train-on-slurm.md) | Training on Slurm |
| [docs/runbooks/train-on-sagemaker.md](docs/runbooks/train-on-sagemaker.md) | Training on SageMaker |
| [docs/runbooks/export-a-model.md](docs/runbooks/export-a-model.md) | Exporting a checkpoint to a bundle |
| [docs/runbooks/evaluate-a-model.md](docs/runbooks/evaluate-a-model.md) | Evaluating a bundle |
| [packages/coralnet-scraper/README.md](packages/coralnet-scraper/README.md) | The CoralNet scraper |
| [packages/segdata-etl/README.md](packages/segdata-etl/README.md) | The CoralNet build, the external datasets with their sources and licences, and publishing dataset versions |
| [packages/segdata-spec/README.md](packages/segdata-spec/README.md) | The versioned dataset contract: manifest, S3 layout, publish and sync |
| [docker/jobs/README.md](docker/jobs/README.md) | The SageMaker job image, its build, IAM and quota |
| [AGENTS.md](AGENTS.md) | Guidance for coding agents: commands, architecture, conventions |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Ways to contribute, and how to propose a model change through an experiment branch |
