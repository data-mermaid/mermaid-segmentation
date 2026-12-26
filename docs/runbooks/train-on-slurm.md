# Train on Slurm

This runbook trains the final model on the Slurm cluster: `cbm_final` at 256 px, then its mixed-resolution fine-tune `cbm_final_resmixed`. [SageMaker](train-on-sagemaker.md) is the backup, and runs the same `scripts/train.py` command.

- [Before you start](#before-you-start)
- [Fill the data cache](#fill-the-data-cache)
  - [Use an existing cache](#use-an-existing-cache)
- [Launch the runs](#launch-the-runs)
- [Follow a run](#follow-a-run)
- [Continue a run after a time limit or preemption](#continue-a-run-after-a-time-limit-or-preemption)
- [Start a run again from scratch](#start-a-run-again-from-scratch)
- [When something fails](#when-something-fails)

## Before you start

- Complete [Set up the Slurm cluster](set-up-slurm.md).
- Run every command from the repository root on the cluster.
- Load the env file into your shell: `set -a; source .env; set +a`.
- Run the launcher on the login node, where AWS credentials and the Hugging Face hub are reachable.

## Fill the data cache

Training reads only the local cache and `$MERMAIDSEG_SCRATCH/hf-cache`, so a node without AWS or Hugging Face access still trains.

`slurm/launch_final.sh` fills both on the login node before it submits a job:

1. `scripts/sync_data.py --data-config configs/data_config.yaml --cache-dir "$MERMAIDSEG_CACHE_DIR"` downloads and verifies the pinned versions.
2. `scripts/warm_hf_cache.py --model-config configs/model_config_cbm_dpt_lora_vitl.yaml`, run with `HF_HOME=$MERMAIDSEG_SCRATCH/hf-cache`, downloads the DINOv3 encoder.

The launcher needs `MERMAIDSEG_CACHE_DIR` and `MERMAIDSEG_SCRATCH` in `.env`, AWS credentials that read `mermaid-ic-datasets`, and a Hugging Face token (`HF_TOKEN`) with access to DINOv3.

To fill the cache without launching, run step 1 by hand.

```bash
uv run --locked python scripts/sync_data.py --data-config configs/data_config.yaml \
    --cache-dir "$MERMAIDSEG_CACHE_DIR"
```

Each launch syncs again, so a changed pin in the data config is picked up without extra steps. This does not hold when you pass `--skip-sync`.

Older caches may contain `resized/<spec id>/.index/` folders. Sync ignores them and never deletes them; remove them with:

```bash
rm -rf "$MERMAIDSEG_CACHE_DIR"/resized/*/.index
```

### Use an existing cache

If a cache already holds what the data config pins, skip the sync:

```bash
bash slurm/launch_final.sh --skip-sync [RUN...]
```

With the flag, the launcher does not run `scripts/sync_data.py`. Instead it runs this check on the login node:

```bash
uv run --locked python scripts/check_cache.py --data-config configs/data_config.yaml \
    --cache-dir "$MERMAIDSEG_CACHE_DIR"
```

The encoder download still runs, so `HF_TOKEN` is still required. AWS credentials are not required.

On a large cache on shared scratch, it can take a few minutes.

It prints one line per dataset, `<name>: version V, resize R, ok`. A failed line is `<name>: <ErrorType>: <message>; <what to do>`. You can run it by hand with the command above.

The check does not read image or mask bytes. A file that is corrupted but present, or present but not readable by you (for example in a cache another user synced), is found only when training reads it. To verify the bytes, launch without `--skip-sync`.

Use the flag when:

- An earlier launch filled the cache, or a manual `sync_data.py` run with the same data config did.
- The cache is a copy (`cp` or `rsync`) of such a cache. The sync markers travel with the copy.

A cache that you built by hand, without `sync_data.py`, has no markers and fails the check with `NotSynced`.

To use a different cache, set `MERMAIDSEG_CACHE_DIR` in `.env`. Both the launcher (`slurm/lib_launch.sh`) and the job (`slurm/common.sh`) source `.env`, so a `MERMAIDSEG_CACHE_DIR=... bash slurm/launch_final.sh` prefix on the command line is overridden when `.env` also sets the variable. To keep the default `.env`, write a second env file and name it:

```bash
MERMAIDSEG_ENV_FILE=/path/to/other.env bash slurm/launch_final.sh --skip-sync
```

## Launch the runs

`slurm/launch_final.sh` submits both runs through `slurm/train.sbatch`. It is idempotent: it skips a run that has finished or has a job in the queue, so running it again submits only what is missing.

1. Print the `sbatch` commands without submitting them:

   ```bash
   bash slurm/launch_final.sh --dry-run
   ```

2. Submit the runs:

   ```bash
   bash slurm/launch_final.sh
   ```

   It prints a `submitted <jobid>: sbatch …` line per run and ends with `submitted N job(s)`.

To submit only some runs, name them: `bash slurm/launch_final.sh cbm_final`.

The fine-tune runs 50,000 updates on four GPUs. For each of two equally weighted microbatches per update, every rank uses the same uniformly drawn preset and random orientation. The third preset value is images per GPU. Validation uses a global batch of 32. Validation and export use 512 × 512 pixels. The two stages must share a label space and the same data pins. Start from a freshly trained 256 px checkpoint after a data or label change.

The mixed-resolution run waits for the 256 px run:

- If `cbm_final` is not in the same submission, the launcher submits `cbm_final_resmixed` only when `outputs/model_checkpoints/cbm_final/model_final` exists and has not changed for 10 minutes. Otherwise it prints `waiting : cbm_final_resmixed (needs …)` and submits nothing for it. Run the launcher again later.

The run settings are in `configs/training_config_cbm_final.yaml`, `configs/training_config_cbm_final_hires.yaml` and the header comment of `slurm/launch_final.sh`.

## Follow a run

| What | Where |
|---|---|
| Queue state | `squeue --me`. The job name is the run name |
| Job output | `$MERMAIDSEG_LOG_DIR/slurm-<run>-<job id>.out` and `.err` |
| Metrics | wandb. The run ID is `<MERMAIDSEG_WANDB_ID_PREFIX>-<run>` and the group is `cbm_final` |
| Checkpoints | `outputs/model_checkpoints/<run>/` in the checkout |
| Finished | `outputs/model_checkpoints/<run>/.done` exists |

The first lines of the job output say whether the job resumes, starts from an init checkpoint or starts from scratch.

## Continue a run after a time limit or preemption

A run that needs more time continues in a new job. A resume refuses a data config whose dataset or taxonomy pins differ from the checkpoint's.

To continue a run that stopped, run the launcher again:

```bash
bash slurm/launch_final.sh
```

## Start a run again from scratch

The launcher does not submit a run that has `.done`, and a new job resumes from the newest checkpoint. To train a run again from the start, move its directory out of the way first:

```bash
mv outputs/model_checkpoints/cbm_final outputs/model_checkpoints/cbm_final.old
```

To keep the new wandb run separate from the old one, change `MERMAIDSEG_WANDB_ID_PREFIX` in the env file.

## When something fails

| Failure | What to do |
|---|---|
| The launcher says a Slurm variable is not set, or `MERMAIDSEG_LOG_DIR` does not exist | Fix the env file. See [Write the env file](set-up-slurm.md#write-the-env-file). |
| The launcher prints `cache sync failed; nothing submitted` | Read the error above it. Check the AWS credentials, and that the pins in `configs/data_config.yaml` exist in `mermaid-ic-datasets`. Run the launcher again. |
| The launcher prints `cache check failed; nothing submitted` | Read the lines above it: each failed line says what to do. For a cache failure, run `scripts/sync_data.py` with the same data config and cache dir, or launch without `--skip-sync`. |
| The launcher prints `encoder download failed; nothing submitted` | Check `HF_TOKEN` and access to the DINOv3 repo, then run the launcher again. |
| The job fails because a dataset is not synced | The cache lacks a version, group or resize that the data config selects. Run the launcher again without `--skip-sync` to sync it. |
| `cbm_final_resmixed` runs out of GPU memory | Profile the failing shape and reduce its per-GPU count in the shared preset list. Restart under a fresh run name. |
| A job is cancelled about a second after it starts, with no logs | Do not pass parameters with `sbatch --export=ALL,VAR=...`. A site prolog cancels such jobs. Pass them as arguments to `train.sbatch`. |
| A multi-GPU job times out in a collective | The NCCL flight recorder writes each rank's last collectives to `logs/nccl_trace_<run>_<job id>_rank_*`. |

To submit one job by hand, read the header of `slurm/train.sbatch`.
