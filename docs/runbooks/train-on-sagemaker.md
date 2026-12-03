# Train on SageMaker

This runbook trains the final model as SageMaker training jobs. SageMaker is the backup to [Slurm](train-on-slurm.md). It runs the same `scripts/train.py` with the same training arguments as `slurm/launch_final.sh`, except that the run YAMLs log to MLflow (`--logger-config configs/logger_config_sagemaker.yaml`).

SageMaker jobs are on-demand. If a job stops or fails after it wrote a checkpoint, [resume it](#resume-a-stopped-or-failed-job) from its latest checkpoint.

Training reads only a local data cache, and the job gets that cache in one of two ways:

| Run YAML | How the job gets the cache | Used by |
|---|---|---|
| `job.data_cache` set | SageMaker downloads a prebuilt cache from S3 as the File-mode channel `cache`, before the container starts. The entrypoint then checks it with `scripts/check_cache.py` against the run's `--data-config`, with no sync. The check reads only markers, pins and file names; it does not re-hash the files. | `cbm_final.yaml`, `cbm_final_res768.yaml` |
| `job.data_cache: null` | The entrypoint runs `scripts/sync_data.py` with the run's `--data-config` into `/opt/ml/cache`, and verifies each file against the pinned versions in `mermaid-ic-datasets`. | The dev run YAMLs |

The full `configs/data_config.yaml` cache is about 800 GB. `/opt/ml/cache` is on the container's root disk, about 120 GiB, so only a small data config can sync in the job. Before it syncs images, the entrypoint estimates their size from the synced tables. If they do not fit, the job stops with a message that names `job.data_cache`.

Each job start downloads the channel again, also on a resume. The download is billed: on `ml.g6e.8xlarge` it took about 32 minutes for the full cache. The job is online, so it also downloads the Hugging Face encoder at start.

- [Before you start](#before-you-start)
- [Build the training image](#build-the-training-image)
- [Check the run config](#check-the-run-config)
- [Test with dev runs](#test-with-dev-runs)
- [Build or refresh the data cache](#build-or-refresh-the-data-cache)
- [Launch cbm_final](#launch-cbm_final)
- [Launch the 768 px fine-tune](#launch-the-768-px-fine-tune)
- [Follow a job](#follow-a-job)
- [Resume a stopped or failed job](#resume-a-stopped-or-failed-job)
- [Run in another region](#run-in-another-region)
- [Get the checkpoints](#get-the-checkpoints)

## Before you start

- Complete [Set up a development environment](set-up-dev-environment.md), with the AWS CLI.
- Make sure the account has the IAM grants, the Hugging Face secret and the GitHub environment. They are listed under Prerequisites in [docker/jobs/README.md](../../docker/jobs/README.md#prerequisites).
- Make sure the job execution role can read `mermaid-ic-datasets`, the bucket that the data sync downloads from.
- Make sure the account quota "Longest run time for a training job" is at least 480 h (1,728,000 s) in the region you launch in. `cbm_final` needs 480 h and `cbm_final_res768` needs 168 h. The default is 5 days, and the quota is per region. The account has 480 h in us-east-1 and us-west-2. To raise it elsewhere, open Service Quotas in that region, select Amazon SageMaker, open "Longest run time for a training job", and request an increase at account level.
- Set the SageMaker variables in `.env`. They are in the "SageMaker launcher" block of `.env.example`:

  | Variable | What it is |
  |---|---|
  | `AWS_DEFAULT_REGION` | The region the job runs in. Unset, the region of `SM_AWS_PROFILE` applies. See [Run in another region](#run-in-another-region) |
  | `SM_ROLE_ARN` | The IAM role that the training job assumes |
  | `SM_STAGING_BUCKET` | The S3 bucket for job output and checkpoints, in the job's region |
  | `SM_DATA_CACHE_BUCKET` | The S3 bucket that holds the prebuilt data caches, in the job's region. `job.data_cache` is a prefix in it |
  | `SM_ECR_REGISTRY` | The ECR registry that holds the training image, in the job's region |
  | `SM_AWS_PROFILE` | The AWS profile that the launcher uses to submit jobs |
  | `HF_TOKEN_SECRET_ID` | The Secrets Manager secret that holds the Hugging Face token |
  | `SM_MLFLOW_TRACKING_ARN` | The ARN of the SageMaker MLflow App that the job logs to |

- Load `.env` into your shell. The Makefile reads these variables from the environment:

  ```bash
  set -a; source .env; set +a
  ```

## Build the training image

A job runs the code and `configs/` that are in its image. Only the run YAML, and for an init run the init checkpoint, travel with the job. Merge every code and config change to `main` before you build.

1. Open the repository on GitHub and go to **Actions**.
2. Select the `sagemaker-image` workflow.
3. Click **Run workflow** on `main`. The `sagemaker-image` environment allows only `main`, so a run from another branch fails.

Each workflow run pushes the tag `training-<sha>` and moves `training-latest`. The run YAMLs use `training-latest`. See [docker/jobs/README.md](../../docker/jobs/README.md#build) for how the image is built.

To check the image locally before you merge, run `make sm-smoke`. It builds a local image that is never pushed, and runs `launch --check` on each run YAML inside it.

## Check the run config

The run YAMLs are in `sagemaker/runs/`:

| Run YAML | Run |
|---|---|
| `cbm_final.yaml` | 256 px, the default `SM_RUN_CONFIG` |
| `cbm_final_res768.yaml` | 768 px fine-tune from a finished `cbm_final` job |

1. Check the run YAML offline:

   ```bash
   make sm-validate
   ```

   It checks only your local checkout, not the image.

2. Show the job request without submitting it:

   ```bash
   make sm-dry-run
   ```

   A dry run makes no AWS call and shows the image tag.

## Test with dev runs

The run YAMLs in `sagemaker/runs/dev/` run the same trainer for minutes instead of weeks. Use them to check a new image before a final run. They use the configs in `configs/dev/`, which change only the run length (and, for the data, select a subset with the same pins), and log to the MLflow experiment `mermaidseg-dev`.

| Run YAML | What it checks | Instance |
|---|---|---|
| `dev/smoke.yaml` | Sync, training, validation, checkpoints and logging: 100 updates at 256 px | `ml.g6e.2xlarge` |
| `dev/smoke_res768.yaml` | The 256 to 768 px handover and 4-GPU DDP: 40 updates from a `dev/smoke.yaml` job | `ml.g6e.12xlarge` |
| `dev/probe.yaml` | Step time and GPU memory of the `cbm_final` settings: 500 updates | `ml.g6e.8xlarge` |
| `dev/probe_res768.yaml` | Step time and GPU memory of the `cbm_final_res768` settings: 200 updates from a `dev/probe.yaml` job | `ml.g6e.12xlarge` |
| `dev/learn.yaml` | That the model learns: 5,000 updates on a larger subset | `ml.g6e.4xlarge` |

Launch them as in the sections below, with `SM_RUN_CONFIG=sagemaker/runs/dev/<file>`. The two 768 px YAMLs also need `INIT_FROM_JOB=<the 256 px dev job name>`.

## Build or refresh the data cache

The production run YAMLs set `job.data_cache` to a key prefix in `SM_DATA_CACHE_BUCKET`, for example `segmentation-cache/20261127-1534d87/cache/`. The prefix holds a cache in the layout `scripts/sync_data.py` writes. The run YAML names no bucket, so the same YAML runs in any region that has a copy of the prefix. Build a new prefix when `configs/data_config.yaml` changes a pin. The job role must be able to read the bucket.

1. On an EC2 instance with enough local disk for the cache, fill a cache directory:

   ```bash
   uv run python scripts/sync_data.py --data-config configs/data_config.yaml --cache-dir /data/cache
   ```

   One sync process is limited to about 25 images/s. For a full build, run several processes in parallel, each on a copy of the data config that selects a subset of the groups. Their sync markers add up to the same cache.

2. Check the cache:

   ```bash
   uv run python scripts/check_cache.py --data-config configs/data_config.yaml --cache-dir /data/cache
   ```

3. Upload the directory to a new prefix that names the date and the commit, for example `s3://$SM_DATA_CACHE_BUCKET/segmentation-cache/<YYYYMMDD>-<sha>/cache/`.
4. After the upload completes, write an empty `_COMPLETE` object next to `cache/`. The marker is for people: no tool reads it, so check it before you point a run YAML at a prefix.
5. Set `job.data_cache` in `cbm_final.yaml` and `cbm_final_res768.yaml` to the new prefix (`segmentation-cache/<YYYYMMDD>-<sha>/cache/`, with no bucket), and merge that change before you build the image.

If a pin changes but its images do not, start from a copy of the current cache. The sync then downloads only the new tables and writes new markers.

## Launch cbm_final

1. Submit the job:

   ```bash
   make sm-launch
   ```

2. Record the job name from the output. You need it to follow the job and to launch the fine-tune.

At launch, the launcher resolves `job.image` (`repo:tag`) to its ECR digest, submits `repo@sha256:...` and prints it. The job keeps that exact image even if `training-latest` moves later. A `job.image` that is already a digest is used as it is.

## Launch the 768 px fine-tune

The 768 px run YAML sets `train.init_weights`, so every command for it needs `SM_RUN_CONFIG` and `INIT_FROM_JOB`.

1. Wait for the `cbm_final` job to be `Completed`.
2. Check the run YAML:

   ```bash
   make sm-validate SM_RUN_CONFIG=sagemaker/runs/cbm_final_res768.yaml INIT_FROM_JOB=<cbm_final job name>
   ```

3. Submit the job:

   ```bash
   make sm-launch SM_RUN_CONFIG=sagemaker/runs/cbm_final_res768.yaml INIT_FROM_JOB=<cbm_final job name>
   ```

The launcher refuses to launch if the source job is not `Completed`, or if its init checkpoint is not readable in S3.

## Follow a job

These targets need the AWS CLI. All of them except `sm-jobs` need `JOB=<training-job-name>`.

| Target | What it shows |
|---|---|
| `make sm-jobs` | The 10 most recent training jobs and their status |
| `make sm-status JOB=<name>` | The status and failure reason of one job |
| `make sm-logs JOB=<name>` | The job logs, followed live |
| `make sm-errors JOB=<name>` | The error lines from the job logs |
| `make sm-metrics JOB=<name>` | The peak disk, RAM, GPU memory and CPU of the job |

Metrics go to the MLflow App named by `SM_MLFLOW_TRACKING_ARN`.

Before training starts, the job log shows one line per dataset from the cache check or the sync. The first lines show the size, free space and device id of the cache directory and of `/opt/ml/checkpoints`.

On an `ml.g6e` instance, the ML storage volume is the instance's local NVMe, and the instance type fixes its size. The channel, `/opt/ml/checkpoints` and `/tmp` share that volume. `job.volume_gb` does not change the volume on these instances. SageMaker still refuses a value larger than the local storage (900 GB on `ml.g6e.8xlarge`) or larger than the account quota "Size of EBS volume for a training job instance".

`cbm_final` runs on `ml.g6e.16xlarge`, which has one GPU and 1.9 TB of local storage. On `ml.g6e.8xlarge` the volume is 824 GiB, and only about 39 GiB stays free after the full cache downloads. The run keeps every `model_step*` checkpoint, about 30 files of 1.7 GB, so it needs more than that. Do not delete checkpoints in the job to make room: SageMaker deletes a checkpoint from S3 when it is deleted from `/opt/ml/checkpoints`.

If you stop a multi-GPU job, the MLflow run can stay `RUNNING`. See [docker/jobs/README.md](../../docker/jobs/README.md) for why.

## Resume a stopped or failed job

A resume starts a new job that continues the run from its latest checkpoint. Use it after a job is stopped, fails, or hits its time limit.

1. Wait until the job is `Stopped` or `Failed` (`make sm-status JOB=<name>`).
2. Submit the resume with the same run YAML:

   ```bash
   make sm-launch SM_RUN_CONFIG=<run YAML> RESUME_FROM_JOB=<stopped or failed job name>
   ```

The launcher refuses a resume when:

- the source job is still running, stopping or `Completed`;
- the run YAML's `train.run_name` or `train.args` differ from the source job's;
- the source job wrote no `model_step*` or `model_preempt*` checkpoint (launch the run again from the start).

The new job writes to the source job's checkpoint prefix, so SageMaker restores those checkpoints when the job starts. The entrypoint then passes the latest to the trainer with `--checkpoint`: `model_final` first, then the largest step. The trainer refuses a checkpoint whose data pins differ from the run's. The image may differ from the source job's, so a fix can be merged and built before the resume. The entrypoint writes a rolling `model_preempt*` checkpoint every 2,000 updates, as Slurm does, so a resume loses at most 2,000 updates.

## Run in another region

A job runs in the region of the shell that launches it, so a region with free GPU capacity needs only setup and different `.env` values, not a code or run YAML change. The launcher passes the region to the job as `AWS_DEFAULT_REGION`, so the job reads the Hugging Face secret in its own region. MLflow stays where `SM_MLFLOW_TRACKING_ARN` points.

Before the first launch in a region, it needs:

| What | Why |
|---|---|
| A staging bucket | The job writes its output and checkpoints in its own region |
| A copy of the data cache prefix in a bucket there | A File-mode channel must be in the job's region. Copy the prefix that `job.data_cache` names, with `aws s3 sync s3://<home cache bucket>/<prefix> s3://<new cache bucket>/<prefix> --source-region <home region> --region <region>`. A run with `job.data_cache: null` syncs across regions instead, which fits only a small data config |
| The training image in an ECR repository `mermaid-segmentation-jobs` there | SageMaker pulls only from ECR in the job's region. An ECR replication rule from the home region copies each later `sagemaker-image` push, with its tags. It does not copy images pushed before the rule exists, and the workflow cannot push the same commit again (the `training-<sha>` tag is immutable). Copy the current image once, after `docker login` to both registries: `docker buildx imagetools create --tag <new registry>/mermaid-segmentation-jobs:training-<sha> --tag <new registry>/mermaid-segmentation-jobs:training-latest <home registry>/mermaid-segmentation-jobs:training-<sha>` |
| A replica of the Hugging Face token secret | The entrypoint reads `HF_TOKEN_SECRET_ID` in the job's region |
| Grants on the job role and the launcher's profile | The role needs the new staging bucket, cache bucket, ECR repository, log group and secret replica. The profile needs `CreateTrainingJob`, `DescribeTrainingJob` and `DescribeImages` there. See [docker/jobs/README.md](../../docker/jobs/README.md#prerequisites) |
| The training-job quotas | Instance-type and "Longest run time for a training job" quotas are per region |

Then put the region's values in a second env file, and source it after `.env`:

```bash
# .env.<region>, git-ignored like .env
AWS_DEFAULT_REGION=<region>
SM_STAGING_BUCKET=<staging bucket in the region>
SM_DATA_CACHE_BUCKET=<cache bucket in the region>
SM_ECR_REGISTRY=<account-id>.dkr.ecr.<region>.amazonaws.com
```

```bash
set -a; source .env; source .env.<region>; set +a
make sm-dry-run
```

The launcher refuses an `SM_ECR_REGISTRY` in another region. The monitoring targets (`make sm-jobs`, `sm-logs` and the others) use the same shell region. An init or resume source job must have run in the launch region: the launcher looks it up there, and its checkpoints are in that region's staging bucket.

## Get the checkpoints

Checkpoints sync to:

```text
s3://$SM_STAGING_BUCKET/runs/<job>/checkpoints/model_checkpoints/<run>/
```

A resumed job writes to the prefix of the first job of the run, not to its own `runs/<job>/`.

The directory holds `model_step*`, `model_final`, `model.json`, `config.yaml` and the `label_space/` copy. Download the checkpoint you want together with `model.json` and `label_space/`, then [export it](export-a-model.md). The `git_sha` in `model.json` and the saved `config.yaml` record what the job ran.
