# Set up the Slurm cluster

This runbook prepares a checkout on a Slurm cluster so that `slurm/launch_final.sh` can submit training jobs. Do it once per cluster account. To submit a run after setup, follow [Train on Slurm](train-on-slurm.md).

- [Before you start](#before-you-start)
- [Choose the filesystems](#choose-the-filesystems)
- [Clone and install](#clone-and-install)
- [Write the env file](#write-the-env-file)
- [Check the setup](#check-the-setup)

## Before you start

- Accept the DINOv3 licence and create a Hugging Face token, as in [Get access to the DINOv3 models](set-up-dev-environment.md#get-access-to-the-dinov3-models).
- On the cluster login node, configure AWS credentials that read `mermaid-ic-datasets`. The launcher fills the data cache there. See [Fill the data cache](train-on-slurm.md#fill-the-data-cache).
- Get the Slurm account, QoS and partition that your jobs submit to.
- Get a wandb API key from [wandb.ai/authorize](https://wandb.ai/authorize). Slurm runs log to wandb.

## Choose the filesystems

A batch job writes `.venv`, `outputs/`, `logs/` and `wandb/` inside the checkout. Put the checkout on a filesystem that batch jobs can write to. AFS does not work, because batch jobs have no AFS token.

## Clone and install

1. Clone the repository on the writable filesystem:

   ```bash
   git clone https://github.com/data-mermaid/mermaid-segmentation.git
   cd mermaid-segmentation
   ```

2. If uv is not on the cluster, install it:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

You do not need to run `uv sync`.

## Write the env file

The launcher and every batch job read the same env file. By default it is `.env` in the checkout.

1. Create `.env` from the example:

   ```bash
   cp .env.example .env
   ```

2. Set the Slurm launcher values. They are in the "Slurm launcher" block of `.env.example`:

   ```bash
   MERMAIDSEG_SCRATCH=/path/to/scratch
   MERMAIDSEG_CACHE_DIR=/path/to/scratch/cache
   MERMAIDSEG_LOG_DIR=/path/to/scratch/logs
   SLURM_ACCOUNT=your-account
   SLURM_QOS=your-qos
   SLURM_PARTITION=your-partition
   ```

3. Set the wandb key. Batch jobs stop at start if it is missing:

   ```bash
   WANDB_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
   ```

4. Set the Hugging Face token and the AWS credentials for the login node:

   ```bash
   HF_TOKEN=hf_xxxxxxxxxxxx
   AWS_PROFILE=your-profile
   ```

   A token from `hf auth login` is not seen, because the launcher moves `HF_HOME` to `$MERMAIDSEG_SCRATCH/hf-cache`. Batch jobs clear the `AWS_*` variables, so only the launcher uses them.

5. Make the log directory:

   ```bash
   mkdir -p /path/to/scratch/logs
   ```

If the env file must be outside the checkout, for example an NFS copy that a batch job can read, export `MERMAIDSEG_ENV_FILE` in the shell before you run the launcher. Do not set `MERMAIDSEG_ENV_FILE` inside `.env`. The launcher ignores it there, but batch jobs then read the other file.

## Check the setup

Print the jobs that the launcher would submit:

```bash
bash slurm/launch_final.sh --dry-run
```

If a Slurm variable is missing, or `MERMAIDSEG_LOG_DIR` does not exist, the launcher stops and names the problem. A dry run prints `would submit: sbatch ...` for each job.

A real launch fills the data cache first. See [Fill the data cache](train-on-slurm.md#fill-the-data-cache).
