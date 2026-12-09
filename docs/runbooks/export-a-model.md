# Export a model

This runbook turns a training checkpoint into a bundle: `model.json`, `weights.safetensors` and `label_space/`. To score the bundle, follow [Evaluate a model](evaluate-a-model.md).

- [Before you start](#before-you-start)
- [Export the checkpoint](#export-the-checkpoint)
- [When the export refuses a checkpoint](#when-the-export-refuses-a-checkpoint)
- [The attested model](#the-attested-model)
- [Data lineage](#data-lineage)

## Before you start

- You need a checkpoint that `scripts/train.py` wrote, with the run's `model.json` and `label_space/` directory in the same directory.
  - Slurm or local run: `outputs/model_checkpoints/<run>/`.
  - SageMaker run: download from `s3://$SM_STAGING_BUCKET/runs/<job>/checkpoints/model_checkpoints/<run>/`. See [Get the checkpoints](train-on-sagemaker.md#get-the-checkpoints).
- Have AWS credentials that read `mermaid-ic-datasets`, and run the command from a git checkout. The export checks the run's data pins against the bucket and its commit against your checkout.
- Run `git fetch` first. The export reads the local remote-tracking branches of every remote and does not fetch.
- The run's commit (`git_sha` in the checkpoint lineage) must be on a remote branch; push it first.
- Choose an output directory that is empty or does not exist yet. Its parent directory must exist.

## Export the checkpoint

```bash
uv run python scripts/export.py \
    --checkpoint outputs/model_checkpoints/<run>/<checkpoint> \
    --output-dir /path/to/bundle
```

`<checkpoint>` is `model_final`, or a `model_step*` or `model_preempt*` file in the run directory, which must have `model.json` and `label_space/` beside it. For a SageMaker run, use the directory you downloaded in [Get the checkpoints](train-on-sagemaker.md#get-the-checkpoints).

The script prints the bundle path.

## When the export refuses a checkpoint

`scripts/export.py` refuses a checkpoint when it cannot prove what produced it.

| Refusal | What to do |
|---|---|
| No `model.json` beside the checkpoint | Copy the run's `model.json` into the checkpoint's directory. For SageMaker, download it with the checkpoint. |
| The checkpoint cannot be loaded, or lacks a required key | Use another checkpoint of the run. A `*.partial` file is incomplete. |
| No recorded lineage | Export a checkpoint that `scripts/train.py` wrote. Each checkpoint records the lineage of the session that wrote it. |
| The lineage records a dirty git tree | The session that wrote the checkpoint was dirty: a tracked file differed from `HEAD`, git could not be read, or a run input was not git-tracked. A run that resumed or warm-started from a checkpoint inherits that checkpoint's git state, so a source that was dirty gives the same refusal. `lineage.parent` in the checkpoint shows the source's git SHA, dirty state and data version. You cannot export it. Train again from a clean commit, from scratch or from a clean checkpoint. The resumed or warm-started session must itself run on a clean tree; a clean checkpoint does not help if the code is dirty. |
| A pinned manifest is missing from `mermaid-ic-datasets`, or its sha256 differs from the pin | Check the AWS credentials and that the version was published, then export again. |

## The attested model

One model, `final_nov16_2026`, trained before checkpoints recorded lineage. Its export checkpoint was written from a clean, pushed commit that holds the configs that describe it:

- `configs/training_config_final_nov16_2026.yaml` and `configs/data_config_final_nov16_2026.yaml`
- `configs/concept_removals/final_nov16_2026.csv`
- `configs/label_spaces/final_nov16_2026/`

`lineage.git_sha` names that commit. `lineage.data_version` holds the published versions closest to the data the model trained on. `lineage.attestation` copies `configs/attestations/final_nov16_2026.yaml`, which records the commit the model trained from and every known difference. The checkpoint then went through `scripts/export.py` with no changes to its checks. No other model is attested.

## Data lineage

`model.json` records the data of the run under `lineage.data_version`:

```text
{"datasets": {<name>: {"version", "manifest_sha256", "resize"}},
 "taxonomy": {"version", "manifest_sha256"}}
```

`resize` is the resize spec of the dataset, or null.
