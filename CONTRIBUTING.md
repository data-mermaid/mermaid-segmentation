# Contributing to MermaidSeg

This document lists ways to contribute and the workflow for proposing a change to the model. The step-by-step procedures are in [docs/runbooks/](docs/runbooks/README.md). The architecture and code conventions are in [AGENTS.md](AGENTS.md). For onboarding and team process, see the [project Wiki](https://github.com/data-mermaid/mermaid-segmentation/wiki).

- [Ways to contribute](#ways-to-contribute)
- [Propose a model change](#propose-a-model-change)
- [Experiment branches](#experiment-branches)

## Ways to contribute

All contributions are valued, not just code. You can help by:

- **Reporting bugs**: open an issue with a minimal reproducer.
- **Improving documentation**: fix a confusing explanation, add an example, correct a broken step.
- **Writing or improving tests**: test coverage helps everyone work with more confidence.
- **Reviewing pull requests**: a second pair of eyes catches things the author misses.
- **Opening issues**: describe a problem or an idea. Keep to one area per issue, for example training, data, inference or docs.

If you are not sure where to start, open an issue and ask.

## Propose a model change

`main` holds the model that is being deployed. Experiments run on their own branches, and only the changes that improve the model merge into `main`.

### 1. Open an issue

- Describe the change and how you will measure it.
- A maintainer confirms that the change is in scope.

### 2. Cut an experiment branch

- Branch from `main` and name the branch `exp/<short-topic>`, for example `exp/hires-1024`.
- Push the branch. A ruleset protects `exp/**` branches from deletion and force-push, so the branch stays available after the experiment.

### 3. Make the change on the branch

- **Model or training**: add or change a committed config under `configs/` (small test runs go under `configs/dev/`). Put new behaviour in `mermaidseg/` as a config option or a class, with a test.
- **New dataset**:
  1. Write the ETL module and the curated label map. See [Add a dataset](docs/runbooks/training-datasets.md#add-a-dataset), steps 1 to 3.
  2. Ask a maintainer to publish a version of it. Publishing needs write access to the dataset bucket. The maintainer gives you the `version` and `manifest_sha256` pin. A published version is fixed, so publishing it does not commit `main` to using it.
  3. Pin the version in your branch's `configs/data_config.yaml` and continue from step 6 of [Add a dataset](docs/runbooks/training-datasets.md#add-a-dataset).
- **Data pins, `configs/class_to_concepts.csv`, `class_subset` or `label_roll_up`**: make the change, then [regenerate the derived configs](docs/runbooks/derived-configs.md). Never edit a label space by hand.
- Notebooks, plots and model-comparison code are fine on this branch.

### 4. Train and evaluate

- Train with `scripts/train.py` on any lane: [Slurm](docs/runbooks/train-on-slurm.md), [SageMaker](docs/runbooks/train-on-sagemaker.md) or a local machine. Pick the lane you can access and afford. No lane is preferred.
- Log to any tracker you like. Runs on SageMaker log to MLflow, which keeps a record that WCS can find later. Other lanes don't share a tracker, so the pull request in step 5 must hold all the evidence itself.
- [Export a bundle](docs/runbooks/export-a-model.md), then evaluate it against the current `main` bundle on the same data. See [Compare two models](docs/runbooks/evaluate-a-model.md#compare-two-models).

### 5. Open a pull request if you can make the case for the change

- Make a new branch from `main` and bring over only what the model needs: code, tests, configs and regenerated derived configs. Notebooks, analysis and model-comparison code stay on the `exp/` branch.
- In the pull request, give the metrics, the baseline bundle and the evaluation data version they compare against, the config and commit you trained from, the lane you used, and where the new bundle is stored. Also link the `exp/` branch.
- The maintainers review it. Make the case with newly trained weights: say what improves, on which data, and what gets worse, if anything. The maintainers decide whether the trade-off is worth merging.
- Add the branch to [Experiment branches](#experiment-branches), merged or not.

## Experiment branches

Each `exp/` branch keeps the code, notebooks and analysis of one experiment, so the experiment can be repeated.

| Branch | Question | Result | Pull request |
|---|---|---|---|
