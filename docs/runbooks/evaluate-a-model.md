# Evaluate a model

This runbook scores an exported bundle with `scripts/evaluate.py`, the validation suite.

- [Before you start](#before-you-start)
- [Run the evaluation](#run-the-evaluation)
- [Choose what to evaluate](#choose-what-to-evaluate)
- [Read the results](#read-the-results)
- [Compare two models](#compare-two-models)
- [Rebuild the probe point sets](#rebuild-the-probe-point-sets)

## Before you start

- Export the checkpoint to a bundle. See [Export a model](export-a-model.md).
- Run from the repo checkout. The evaluation uses a CUDA GPU when one is visible and falls back to CPU otherwise. `--device` overrides this.
- Fill the cache. `scripts/evaluate.py` needs `--cache-dir`, a directory that `scripts/sync_data.py` filled from the same `--data-config`.

  ```bash
  uv run python scripts/sync_data.py --data-config configs/data_config.yaml --cache-dir /path/to/cache
  ```

## Run the evaluation

```bash
uv run python scripts/evaluate.py \
    --bundle /path/to/bundle \
    --output-dir /path/to/results \
    --cache-dir /path/to/cache \
    --batch-size 8 --num-workers 16 --amp
```

Without `--strict`, a failed evaluation is only logged, and the script exits 0. To fail on any error, for example in a script or a job, pass `--strict`.

## Choose what to evaluate

`--evals` selects a subset of the evaluations. The default is all five.

| Eval | What it scores |
|---|---|
| `coralnet` | The CoralNet `--split` sources, per source and pooled |
| `pacific` | The Pacific Labeled Corals validation regions, per region and pooled |
| `coralscapes` | A CoralscapesV2 few-shot linear probe, 95 classes, 10 pixels per class |
| `coralscapes39` | The same probe on the published 39-class map, 50 pixels per class |
| `val_loss` | The concept-bottleneck loss components on the `--split` blocks of `--data-config`, per dataset and overall |

The dataset and taxonomy pins of `--data-config` must match those of the bundle's label space.

Other options:

- `--split` selects the CoralNet groups and the CoralscapesV2 split that the probes score. The default is `val`. The CoralNet groups are the rows with that `split` in the data config's split file (`configs/splits/coralnet.csv`). `--split train` allows only `coralnet` and `val_loss`.
- The loss eval follows `--split`. Its summary key and output subdirectory are:
  - `--split val`: `val_loss`.
  - `--split test`: `test_loss`, under the heading "Test loss" in `summary.md`.
  - `--split train`: `train_loss`. It scores the train groups of the CoralNet split file, with the run's concept source mask applied. The mask file in the repo must be the one the bundle trained with.
- `--images-per-source N` scores a seeded random sample of at most N images per CoralNet source. `--sample-seed` sets the seed. The sample is written to `coralnet_<split>_sample.parquet`.
- `--data-config` defaults to `configs/data_config.yaml`. It sets the sources and splits of every evaluation.
- `--probe-points` sets the 95-class probe points (10 per class).
- `--coralscapes39-probe` sets the 39-class probe points (50 per class).
- `--svm-c` sets the regularization C of the probes' `LinearSVC`.
- `--val-loss-max-images N` scores a fixed seeded subset of at most N images per dataset in the loss eval.
- `--device` sets the torch device of the forward pass.
- `--max-images-per-unit` and `--max-test-images` limit the data for a quick debug run.

Run the script with `--help` for the defaults.

## Read the results

The script writes each section to `summary.json` and `summary.md` in `--output-dir`, and to its own subdirectory, for example `coralnet_val/`.

When the `coralnet` or `coralscapes`/`coralscapes39` evals run, `summary.json` also records `coralnet_split_in_training` or `coralscapes_split_in_training`. Each is true when the data config trains on a CoralNet or CoralscapesV2 group that `--split` scores, and the script then logs a warning that names the groups. A score on such a split does not measure generalization.

## Compare two models

Two scores compare only when they come from the same data. Run both bundles with the same `--data-config`, `--split`, `--evals` and, if you use it, the same `--images-per-source` and `--sample-seed`. Then compare the `summary.md` files.

A change that alters model outputs must include metrics and the baseline they compare against in the PR. See [Experiments in AGENTS.md](../../AGENTS.md#experiments).

## Rebuild the probe point sets

The CoralscapesV2 probe point sets are committed in `configs/eval/`. Scores from different point sets do not compare, so a rebuild breaks comparison with earlier results.

`scripts/build_coralscapes_v2_probe_points.py` rebuilds them from the `coralscapes_v2` version that the data config pins, read from the synced `--cache-dir`. Its docstring has the command for each set.
