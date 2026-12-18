# MermaidSeg

Codebase for the training, evaluation and usage of image segmentation models of coral data.

- [Usage](#usage)
  - [Quick start](#quick-start)
  - [Running Tests](#running-tests)
  - [Common Commands](#common-commands)
- [Servers and environments](#servers-and-environments)
- [Documentation](#documentation)

## Usage

### Quick start

```bash
git clone https://github.com/data-mermaid/mermaid-segmentation.git
cd mermaid-segmentation
uv sync --locked --extra wandb
```

You also need AWS credentials for S3 and a Hugging Face token for the gated DINOv3 models. [Set up a development environment](docs/runbooks/set-up-dev-environment.md) has the full steps.

#### Inference only

`uv sync --locked --no-default-groups` installs just what loading an exported bundle and predicting needs. `uv run` syncs the default groups too, so in this env run code with `uv run --no-default-groups ...` (or set `UV_NO_DEFAULT_GROUPS=1`); a plain `uv run` puts the training stack back.

`<bundle dir>` is a directory that `scripts/export.py` wrote. See [Export a model](docs/runbooks/export-a-model.md).

```python
from mermaidseg.inference.bundle import load_bundle
from mermaidseg.inference.predictor import CBMPredictor

bundle = load_bundle("<bundle dir>", "cpu")
predictor = CBMPredictor.from_bundle(bundle, amp_dtype=None)
# image_rgb: HxWx3 uint8 RGB array; points are (row, col) in source pixels
class_probs, concept_probs = predictor.predict_points(image_rgb, [[row, col], ...])
```

### Running Tests

```bash
uv sync --locked --group tests --extra wandb --extra mlflow
```

CI installs both tracker extras; without the `mlflow` extra the MLflow tracker tests skip. It runs this selection (`.github/workflows/tests.yml`). Use it before you open a PR:

```bash
uv run --group tests --extra wandb --extra mlflow pytest -m "not slow and not integration and not live"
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

## Servers and environments

- Datasets: S3 bucket `mermaid-ic-datasets` (`segdata_spec.DATASET_BUCKET`).
- MLflow: the SageMaker-managed MLflow app, reached through `SM_MLFLOW_TRACKING_ARN` and the `mlflow` extra. Experiments are `mermaidseg` and `mermaidseg-dev`.
- Weights & Biases: project `mermaidseg`, for local and Slurm runs.
- Slurm cluster: site values live in `.env`. See [Set up the Slurm cluster](docs/runbooks/set-up-slurm.md).
- SageMaker: a job runs in the launching shell's region, and the `SM_*` values live in `.env`. See [Train on SageMaker](docs/runbooks/train-on-sagemaker.md).

## Documentation

| Document | Covers |
|---|---|
| [docs/runbooks/README.md](docs/runbooks/README.md) | How to write a runbook |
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
