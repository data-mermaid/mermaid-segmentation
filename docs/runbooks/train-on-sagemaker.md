# Train on SageMaker

This runbook trains the final model as SageMaker training jobs. SageMaker is the backup to [Slurm](train-on-slurm.md).

The full `configs/data_config.yaml` cache is about 800 GB. `/opt/ml/cache` is on the container's root disk, about 120 GiB, so only a small data config can sync in the job.

Each job start downloads the channel again, also on a resume. The download is billed: on `ml.g6e.8xlarge` it took about 32 minutes for the full cache.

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
- Make sure the account quota "Longest run time for a training job" is at least 480 h (1,728,000 s) in the region you launch in. The account has 480 h in us-east-1 and us-west-2. To raise it elsewhere, open Service Quotas in that region, select Amazon SageMaker, open "Longest run time for a training job", and request an increase at account level.
- Set the SageMaker variables in `.env`. They are in the "SageMaker launcher" block of `.env.example`:

- Load `.env` into your shell. The Makefile reads these variables from the environment:

  ```bash
  set -a; source .env; set +a
  ```

## Build the training image

A job runs the code and `configs/` that are in its image. Only the run YAML, and for an init run the init checkpoint, travel with the job. Merge every code and config change to `main` before you build.

1. Open the repository on GitHub and go to **Actions**.
2. Select the `sagemaker-image` workflow.
3. Click **Run workflow** on `main`. The `sagemaker-image` environment allows only `main`, so a run from another branch fails.

Each workflow run pushes the tag `training-<sha>` and moves `training-latest`. See [docker/jobs/README.md](../../docker/jobs/README.md#build) for how the image is built.

To check the image locally before you merge, run `make sm-smoke`.

## Check the run config

1. Check the run YAML offline:

   ```bash
   make sm-validate
   ```

   It checks only your local checkout, not the image.

2. Show the job request without submitting it:

   ```bash
   make sm-dry-run
   ```

## Test with dev runs

The run YAMLs in `sagemaker/runs/dev/` run the same trainer for minutes instead of weeks. Use them to check a new image before a final run.

Launch them as in the sections below, with `SM_RUN_CONFIG=sagemaker/runs/dev/<file>`. The two 768 px YAMLs also need `INIT_FROM_JOB=<the 256 px dev job name>`.

## Build or refresh the data cache

Build a new prefix when `configs/data_config.yaml` changes a pin.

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

If a pin changes but its images do not, start from a copy of the current cache.

## Launch cbm_final

1. Submit the job:

   ```bash
   make sm-launch
   ```

2. Record the job name from the output. You need it to follow the job and to launch the fine-tune.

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

## Follow a job

These targets need the AWS CLI.

The targets and what each shows are in the "SageMaker job monitoring" block of the [Makefile](../../Makefile).

Metrics go to the MLflow App named by `SM_MLFLOW_TRACKING_ARN`.

Before training starts, the job log shows one line per dataset from the cache check or the sync.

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

The trainer refuses a checkpoint whose data pins differ from the run's. The image may differ from the source job's, so a fix can be merged and built before the resume.

## Run in another region

A job runs in the region of the shell that launches it, so a region with free GPU capacity needs only setup and different `.env` values, not a code or run YAML change. MLflow stays where `SM_MLFLOW_TRACKING_ARN` points.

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

The monitoring targets (`make sm-jobs`, `sm-logs` and the others) use the same shell region. An init or resume source job must have run in the launch region: the launcher looks it up there, and its checkpoints are in that region's staging bucket.

## Get the checkpoints

Checkpoints sync to:

```text
s3://$SM_STAGING_BUCKET/runs/<job>/checkpoints/model_checkpoints/<run>/
```

A resumed job writes to the prefix of the first job of the run, not to its own `runs/<job>/`.

Download the checkpoint you want together with `model.json` and `label_space/`, then [export it](export-a-model.md).
