# AGENTS.md

This file provides guidance to coding agents (Claude Code and others) when working with code in this
repository.

MermaidSeg trains, evaluates and exports the MERMAID point-segmentation model: a frozen DINOv3 ViT-L
encoder with LoRA adapters, a DPT head and a concept bottleneck (taxonomic ranks plus binary
concepts). The exported bundle is served to the MERMAID API through `mermaid-inference`. The code on
main is both the production path and the base that research experiments branch from. Step-by-step
procedures are in `docs/runbooks/`. This file covers what you need to change code safely.

## Fail-fast policy (hard rule)

This section overrides any other guidance in this repository that conflicts with it. Where other
guidance is stricter, follow that guidance.

Defensive code is not production quality here. In data and ML pipelines a silent fallback hides
broken upstream data and poisons features, labels and metrics without anyone noticing. A crash is
the cheap outcome; a quietly wrong dataset or model is the expensive one.

- **Validate once, at the ingestion boundary.** Check schema, dtypes, required columns, and value
  ranges where data enters the system: a file or table read, an API response, a request payload.
  Use Pydantic, Pandera, or a short block of explicit checks that raise. Fail with a message that
  names the bad field and value.
- **Trust validated data downstream.** After the boundary, assume the data is clean. Do not
  re-check columns, re-coerce dtypes, or guard against states the boundary already rules out.
- **Let unexpected states crash.** No `try`/`except` around transforms, loads, or model calls just
  to keep going. Never `except Exception: pass`, never log-and-continue, never return `None`, an
  empty frame, or a default in place of a failure. Catch an exception only to add context and
  re-raise, or to handle one specific, expected case.
- **No silent fallbacks.** No `.get(key, default)`, `fillna`, `errors="coerce"`, `dropna`, or "if
  column missing, use X" for data that should be there. A missing or malformed input is an error,
  not a case to handle.
- **No guards for impossible states.** Don't check for `None` where the type forbids it, or add
  `else` branches for values that cannot occur. If an invariant matters, `assert` it or raise;
  don't route around it.
- **No retries, fallbacks, or degraded modes unless explicitly requested.** This includes retry
  loops, backoff, alternate data sources, and "best effort" flags. Existing retry logic that was
  requested stays; don't add more by analogy.

If a fallback seems genuinely needed, stop and ask. Don't add it and mention it afterwards.

## Commands

All Python runs through `uv`. Never use system `python3` or bare `pip`.

```bash
uv sync --locked --extra wandb                     # dev install (training stack + wandb tracker)
uv sync --locked --no-default-groups               # inference-only env: load a bundle and predict
uv sync --locked --group tests --extra wandb --extra mlflow   # what CI installs for tests

# Tests: the CI selection (live tests are deselected by default through addopts)
uv run --group tests --extra wandb --extra mlflow pytest -m "not slow and not integration and not live"
uv run pytest tests/mermaidseg/test_logger.py -v                        # one file
uv run pytest tests/mermaidseg/test_logger.py::test_name -v             # one test
uv run --package segdata-etl --group tests pytest packages/segdata-etl/tests   # a workspace package

# Lint (CI runs the first four when Python files, pyproject.toml or uv.lock change)
uv lock --check
uv run --group lint ruff check
uv run --group lint ruff format --check
uv run --group lint mypy
uv run --group lint pre-commit run --all-files
```

Run the tests for the code you changed. CI runs the full selection and each package suite. Pytest
markers: `live` (needs S3 or CoralNet), `slow`, `integration`, `smoke` (offline wiring of the
training pipeline). Markers are strict, so register any new marker in `pyproject.toml`.

In the inference-only env, run code with `uv run --no-default-groups ...`, because a plain `uv run`
syncs the training stack back in. Python code does not read `.env`. Load it into the shell with
`set -a; source .env; set +a`.

## Architecture

```text
segdata-etl publishes dataset versions (S3: mermaid-ic-datasets)
  -> scripts/sync_data.py fills a local cache with the versions configs/data_config.yaml pins
  -> scripts/train.py -> mermaidseg/training.py
       configs (model/training/data/logger YAML) validated by mermaidseg/config.py
       readers in mermaidseg/data/, label space from configs/label_spaces/<model>/
       MetaModel (mermaidseg/model/meta.py), tracker via mermaidseg/logger.py
  -> outputs/model_checkpoints/<run>/  (checkpoints with lineage, config.yaml, model.json, label_space/)
  -> scripts/export.py -> bundle: weights.safetensors + model.json + label_space/
  -> mermaidseg/inference/: load_bundle, preprocess, CBMPredictor
       used by scripts/evaluate.py (mermaidseg/evaluation/) and by mermaid-inference in production
```

Points that take more than one file to see:

- **One training entrypoint, many substrates.** `scripts/train.py` is the only way to train. Local
  shell, `slurm/launch_final.sh` (the default lane) and `scripts/sagemaker/` (`make sm-*`, the backup
  lane) are thin launchers that run it with the same configs. Keep substrate logic out of
  `mermaidseg/`. The final model is two runs: `cbm_final` (256 px crops) and the 768 px fine-tune
  (`training_config_cbm_final_hires.yaml`, `--init-weights` from `cbm_final`, DDP through torchrun in
  `mermaidseg/model/distributed.py`).
- **Configs are strict.** `mermaidseg/config.py` makes every key required and makes an unknown key
  raise. Models, losses, optimizers, schedulers and augmentations resolve by class name from YAML.
  When you rename one, update every config that names it. A run's settings come only from committed
  YAML plus logged CLI overrides, and the resolved config is saved with the run.
- **Data is versioned, not read from source.** `packages/segdata-spec` defines the dataset manifest,
  the S3 and cache layout, and the sync. `data_config.yaml` pins each version by id and manifest
  sha256. `mermaidseg/data/` has one generic reader per kind (`PointDataset`, `DenseDataset`). A new
  data source adds an ETL module in `packages/segdata-etl` that publishes a version. `mermaidseg`
  does not change. `mermaidseg` may import `segdata_spec` and no other workspace package.
- **Label space is generated and committed.** `configs/label_spaces/<model>/` records, for every
  source label row, the target class and the concept channels it trains. Training builds its lookups
  from it. Regenerate it, and the concept removal list and source mask, with the `scripts/build_*`
  scripts when a data or taxonomy pin, a split file or split selection, `class_subset`/`label_roll_up`, or `configs/class_to_concepts.csv` changes (`docs/runbooks/derived-configs.md`). CI does not catch a stale split.
  Never hand-edit it. The CoralNet split (`configs/splits/coralnet.csv`) is committed and never regenerated at train time; editing it requires rebuilding the derived configs.
- **Lineage.** `mermaidseg/lineage.py` records the git SHA, the dirty-tree flag, the resolved
  config, the data versions, the lockfile hash and the seed for every run. Build a deployable bundle
  only from a clean tree. One model, `final_nov16_2026`, trained before lineage existed and is
  exported with an attested lineage (`configs/attestations/final_nov16_2026.yaml`). Do not attest
  another model.
- **Workspace packages** (`packages/`): `coralnet-scraper` (CoralNet → S3), `segdata-etl`
  (ingest, build, curate, split and publish dataset versions; the `segdata` CLI) and
  `segdata-spec` (the shared contract). Each package README documents its CLI, environment and tests.

## The deployed model

The bundle is a contract with `mermaid-inference`, which owns the API request and response schema
and the API-boundary validation. Do not duplicate them here.

- A bundle describes itself. `model.json` carries the architecture, `id2label`, `concept_id2name`,
  the preprocessing parameters, the lineage and the weights sha256. Inference reads label maps and
  preprocessing only from the bundle, never from repository files or constants. Class and concept
  indices are not stable across models.
- Deterministic preprocessing and the normalization constants are defined once, in
  `mermaidseg/inference/preprocess.py`, and imported by training, evaluation and serving.
  Augmentation (`mermaidseg/data/transforms.py`) never runs at serving time.
- Evaluation and serving share `CBMPredictor`. Do not reimplement loading, preprocessing or
  postprocessing.
- `mermaidseg/inference/` imports only what serving needs. The `--no-default-groups` env must keep
  working, so no imports from the trainer, the tracker, the ETL or the data loaders
  (`tests/mermaidseg/inference/test_import_isolation.py` checks this).
- When you change preprocessing, the model forward, export or label maps, add or update a parity
  test (`tests/mermaidseg/inference/test_parity.py`): the same fixture through the evaluation path
  and the inference path matches within tolerance.
- **Compatibility.** Deployed bundles must keep loading. The class name and `architecture.kwargs`
  of `model.json` are versioned by `SCHEMA_VERSION` in `mermaidseg/inference/bundle.py` and pinned by
  the fixtures that `tests/mermaidseg/test_model_json_contract.py` checks. A kwargs change bumps
  `SCHEMA_VERSION`, adds `v{N+1}.json` and keeps the loader for deployed versions. Coordinate it, and
  any change to bundle file names or format, with `mermaid-inference`. Everywhere else, including
  checkpoints, configs and dataset versions (republish instead), refactor freely with no shims or
  aliases.

## Experiments

Research happens on `exp/<topic>` branches, as configs. The human workflow (branch, train,
evaluate, merge only what the model needs) is in `CONTRIBUTING.md`.

- Add a run as a committed config: training and data configs under `configs/`, small test runs
  under `configs/dev/`, and SageMaker run YAMLs under `sagemaker/runs/`.
- New behavior goes into `mermaidseg/` as a config option or a class, with a test, and a committed
  config must use it. Do not add flags that no config sets, and keep logic out of scripts and
  notebooks.
- To merge, the PR states the result. For any change that alters model outputs, run
  `scripts/evaluate.py` (`docs/runbooks/evaluate-a-model.md`) and put the metrics, with the baseline
  bundle they compare against, in the PR.
- When an option loses and no committed config uses it any more, delete it and its code path.

## Code conventions

- **Device and dtype.** Never hardcode a device (`.cuda()`, `"cuda"` defaults or
  `autocast(device_type="cuda")`). Take it as an argument. The AMP dtype comes from config. In
  `forward`, derive any cast from the input dtype or `self.dtype`. Losses compute in fp32.
- **Frozen encoder.** Only the LoRA adapters and the heads train. A test asserts the set of
  trainable parameters (`tests/mermaidseg/model/test_models.py`). Keep it current.
- **Forward passes outside training** run under `model.eval()` and `torch.inference_mode()`.
- **Hot loop.** Use no NumPy, no Python-side computation, and no `.item()` or `.cpu()` syncs in
  `forward` or the per-step training loop, except at logging intervals.
- **Seeding** goes through `mermaidseg/seeding.py`: `seed_everything`, plus `make_worker_seeder` and
  a seeded `generator` for every DataLoader.
- **Loading.** Load state dicts with `strict=True` unless the call site explains the mismatch. Use
  `torch.load(weights_only=True)` everywhere (`read_checkpoint` in `mermaidseg/checkpoint.py`). Use
  SafeTensors for anything published, never `trust_remote_code=True`, and always `yaml.safe_load`.
- **Model APIs.** Pass `forward` inputs by name and return a dataclass, not a dict of tensors. Keep
  `__init__` arguments flat.
- **Style.** Annotate types (CI runs mypy over `mermaidseg/`,
  `scripts/`, `tests/` and the package sources, with `disallow_untyped_defs` everywhere except `tests/`) and write Google-style docstrings without
  duplicating types. Raise a concise error for unsupported input instead of guessing and correcting
  it. Skip defensive checks for cases
  the types already exclude. Declare all class state, with no dynamic `setattr` or `getattr` fields.
  Comments state the reason, not the review history.
- **Paths.** Committed code holds no absolute, user-specific or cluster paths. Resolve repository
  files relative to the package (`resolve_repo_path`). Scripts run from the repository root.
- **Optional dependencies.** Import the dependencies of an extra (`wandb`, `mlflow`) lazily, at the
  point of use.

## Tests

- The test for `<path>/<name>.py` is `tests/<path>/test_<name>.py`. Extend it, and reuse the
  `conftest.py` fixtures.
- Build tests from tiny configs and random weights. Use real checkpoints, S3 or the network only when
  the behavior can't be reproduced small, and mark those tests `live`. GPU tests skip when no GPU is
  present.
- For a bug fix, write the failing test first.

## Public repository

- Secrets come from the environment or the git-ignored `.env` (`.env.example` lists the keys). Never
  put credentials or account identifiers in code, configs, notebook outputs or logs.
- Never commit data, weights, large binaries, generated previews or OS files.
- Get the maintainers' agreement before you add a mandatory dependency. Keep dependencies current,
  and give any pin that holds a package back a tracked follow-up issue.
- `.github/workflows/` is scanned by actionlint and zizmor. Keep actions pinned and token
  permissions minimal so the scan passes. Images that SageMaker jobs run are built from the locked
  environment and pushed only by the `sagemaker-image` workflow; `make sm-smoke` builds a local, never-pushed image for checks.

## Making changes

- For a non-trivial change, explore, then plan, then implement. Keep diffs to the change. Make one
  PR per root cause, and fix the same mistake at the other sites in that PR.
- Never hand-edit generated files (`uv.lock`, label spaces, derived configs, exported artifacts).
  Change their source and regenerate them.
- Do not commit without the human's approval of the message. Do not push, open a PR, or post to
  GitHub unless the human asks.

## Where to look

| Need | Where |
|---|---|
| Setup, data cache, training (Slurm, SageMaker), export, evaluation | `docs/runbooks/` (listed in the README's Documentation table) |
| Recreate or update the CoralNet data | `docs/runbooks/coralnet-data.md` |
| Rebuild the label space and derived configs | `docs/runbooks/derived-configs.md` |
| Scraper, ETL and dataset contract | `packages/*/README.md` |
| Lint, type-check and test settings; CI | `pyproject.toml`, `.github/workflows/`, `.pre-commit-config.yaml` |
