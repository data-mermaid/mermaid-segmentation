# Set up a development environment

This runbook gives you a local checkout that can read the training data from S3, download the DINOv3 encoder and log a training run. For the Slurm cluster, follow [Set up the Slurm cluster](set-up-slurm.md) after this one.

- [Before you start](#before-you-start)
- [Install the project](#install-the-project)
- [Load the environment file](#load-the-environment-file)
- [Get access to the DINOv3 models](#get-access-to-the-dinov3-models)
- [Choose an experiment tracker](#choose-an-experiment-tracker)
- [Check the setup](#check-the-setup)

## Before you start

You need:

- [uv](https://docs.astral.sh/uv/).
- AWS credentials for the `mermaid-core` profile, for S3 access.
- The AWS CLI, for `aws configure` and the `make sm-*` monitoring targets.
- Docker with buildx, only for `make sm-smoke`.
- A Hugging Face account, for the DINOv3 models.

## Install the project

1. Clone the repository:

   ```bash
   git clone https://github.com/data-mermaid/mermaid-segmentation.git
   cd mermaid-segmentation
   ```

2. If you do not have uv, install it:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

3. Configure the AWS profile:

   ```bash
   aws configure --profile mermaid-core
   ```

4. Create `.env` from the example, and set the profile in it:

   ```bash
   cp .env.example .env
   echo "AWS_PROFILE=mermaid-core" >> .env
   ```

5. Install the locked dependencies, with the extra for your tracker (see [Choose an experiment tracker](#choose-an-experiment-tracker)):

   ```bash
   uv sync --locked --extra wandb
   ```

## Load the environment file

Python code does not read `.env`. Load it into each shell before you run a command:

```bash
set -a; source .env; set +a
```

Or use direnv: add a `.envrc` that contains `dotenv`, run `direnv allow`, and restart your shell.

`.env.example` lists the variables you set, grouped by the tool that reads it.

## Get access to the DINOv3 models

The DINOv3 models, for example `facebook/dinov3-vitl16-pretrain-lvd1689m`, are gated on Hugging Face.

1. Open the [model page](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), sign in, and accept the license.
2. Create a token at [hf.co/settings/tokens](https://hf.co/settings/tokens).
3. Log in with the token:

   ```bash
   uv run hf auth login
   ```

   As an alternative, add `HF_TOKEN=hf_xxxxxxxxxxxx` to `.env`.

## Choose an experiment tracker

The core install has no tracker, so install the extra for your backend.

| Backend | Use | Logger config | Extra | Environment |
|---|---|---|---|---|
| wandb | Local and Slurm runs | `configs/logger_config.yaml` (the `--logger-config` default) | `wandb` | Local: `WANDB_API_KEY`, or an earlier `wandb login`. Slurm: `WANDB_API_KEY` in the env file, required |
| MLflow | SageMaker runs | `configs/logger_config_sagemaker.yaml` (set by the SageMaker run YAMLs) | `mlflow` | `MLFLOW_TRACKING_URI`. The run raises if it is not set. The SageMaker launcher sets it from `SM_MLFLOW_TRACKING_ARN` |

The wandb project comes from `wandb_project` in `configs/logger_config.yaml`. `WANDB_PROJECT` has no effect. `WANDB_ENTITY` applies only when `wandb_entity` in the config is `null`.

## Check the setup

Sync the small smoke dataset into a cache directory, then run the smoke training (2 epochs of 50 updates). It tests the mechanics, not model quality. `--cache-dir` and `--num-workers` are required:

```bash
uv run python scripts/sync_data.py --data-config configs/dev/data_config_smoke.yaml --cache-dir /path/to/cache
uv run python scripts/train.py --data-config configs/dev/data_config_smoke.yaml \
    --training-config configs/dev/training_config_smoke.yaml \
    --run-name dev_smoke --num-workers 4 --cache-dir /path/to/cache
```

A CUDA GPU is expected. Without one, training falls back to CPU.

The sync needs AWS credentials that read `mermaid-ic-datasets`. For the full cache that the final runs use, see [Get the training datasets](training-datasets.md).

Checkpoints go to `outputs/model_checkpoints/<run>/`, where `<run>` is the `--run-name` value (`dev_smoke` here).

Run `uv run python scripts/train.py --help` for resume (`--checkpoint`), init (`--init-weights`) and the other flags.

To check the code without a training run, run the CI test selection. See [Running Tests](../../README.md#running-tests).
