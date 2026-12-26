# Regenerate the derived configs

Three committed configs are built by scripts from `configs/data_config.yaml`, the synced data and `configs/class_to_concepts.csv`. This runbook rebuilds them after their inputs change. If you change an input and do not rebuild, the next run trains on the old values.

- [What to rebuild, and when](#what-to-rebuild-and-when)
- [Before you start](#before-you-start)
- [Rebuild the concept removal list](#rebuild-the-concept-removal-list)
- [Rebuild the concept source mask](#rebuild-the-concept-source-mask)
- [Rebuild the label space](#rebuild-the-label-space)
- [After a rebuild](#after-a-rebuild)
- [When something fails](#when-something-fails)

## What to rebuild, and when

All active training runs use the coverage-derived `cbm_final` label space.
The `final_nov16_2026` files describe a historical export. Leave them unchanged.
For its original concept table, source mask and split, use a checkout at
`f9834cf9317f3f32a9456e95c8b289ceea4e7a3b`. Use the export's own lineage
commit to reproduce the bundle. A new run can have different concept channels,
so initialize both phases from the same label space.

| Derived config | Built by | Inputs | Rebuild after a change to |
|---|---|---|---|
| `configs/concept_removals/min_coverage_trainval.csv` | `scripts/build_concept_removal.py` | The data config, the `stats/label_counts.parquet` of each dataset it pins, `configs/class_to_concepts.csv` | A pin or a split selection in the data config, a split file such as `configs/splits/coralnet.csv`, or `class_to_concepts.csv` |
| `configs/concept_source_masks/coralnet_only_false.csv` | `scripts/build_concept_source_mask.py` | The data config, the `points.parquet` of the pinned `coralnet` version, `configs/class_to_concepts.csv` | The `coralnet` pin or its split selection, `configs/splits/coralnet.csv`, or `class_to_concepts.csv` |
| `configs/label_spaces/<name>/` (`cbm_final`) | `scripts/build_label_space.py` | The data config, the schema config, the tables and taxonomy of each pinned dataset, the label keys of the training config (`class_subset`, `label_roll_up`, concept paths), `configs/class_to_concepts.csv`, the removal list, the source mask and each dataset's `split_file` (for example `configs/splits/coralnet.csv`) | A change to `class_subset`, `label_roll_up`, `class_to_concepts.csv`, the removal list or the source mask, a split file or split selection, or any dataset or taxonomy pin. Rebuild it after the other two. |

Each CSV has a `.meta.yaml` sidecar beside it. To see whether a CSV is stale, compare its recorded inputs with the current files.

CI does not detect an edit to a split file such as `configs/splits/coralnet.csv`, or to a split selection in the data config. After such an edit, rebuild the configs that the table above lists for it.

The CoralscapesV2 probe point sets are derived too. They belong to evaluation; see [Rebuild the probe point sets](evaluate-a-model.md#rebuild-the-probe-point-sets).

## Before you start

- Complete [Set up a development environment](set-up-dev-environment.md).
- Fill the cache from the data config that the builders read. All three builders use the published tables, independent of local resizes and image decode skips. A `--tables-only` sync is sufficient. To sync, load `.env` if it holds `AWS_PROFILE` (`set -a; source .env; set +a`). See [Get the data](training-datasets.md#get-the-data).

Rebuild in the order of this page.

## Rebuild the concept removal list

The removal list names the concept channels that have too little support to train. The rules are in the docstring of `scripts/build_concept_removal.py` and in `mermaidseg/dataset_reconciliation/concept_removal.py`.

```bash
uv run python scripts/build_concept_removal.py \
    --cache-dir <cache-dir> \
    --out configs/concept_removals/min_coverage_trainval.csv
```

`--coverage-out` writes an extra CSV with the coverage of every channel, which helps you review the result. Run the script with `--help` for the rule thresholds.

Commit only the CSV and its `.meta.yaml`.

## Rebuild the concept source mask

The source mask lists the pairs of CoralNet source and binary concept that training masks: a source that has `False` points for a concept and no `True` points.

```bash
uv run python scripts/build_concept_source_mask.py \
    --cache-dir <cache-dir> \
    --out configs/concept_source_masks/coralnet_only_false.csv
```

Training verifies the CSV checksum and the complete source inventory before pruning removed concepts. The `.meta.yaml` sidecar lists the CoralNet sources that the mask was built from (`source_ids`). Training and `evaluate.py --split train` stop with an error when a CoralNet source of the run is not in that list. If you see that error, rebuild the mask with the run's data config.

## Rebuild the label space

The label space is the resolved list of classes and concept channels of a model.

Rebuild the removal list and the source mask first, because their sha1 hashes go into the label space. Each builder needs a clean tree, so commit between builds: commit the inputs, build and commit the removal list and the source mask, then build the label space last and commit it.

```bash
uv run python scripts/build_label_space.py \
    --training-config configs/training_config_cbm_final.yaml \
    --cache-dir <cache-dir> \
    --out configs/label_spaces/cbm_final
```

The script reads tables only, so `--cache-dir` needs no images. To fill a cache with only the manifests, tables and taxonomy that the data config pins, add `--tables-only` to the sync:

```bash
uv run python scripts/sync_data.py --data-config configs/data_config.yaml --cache-dir <cache-dir> --tables-only
```

A cache from a full sync (see [Before you start](#before-you-start)) works too.

`--acknowledge` names a CSV of accepted refusals (columns `dataset`, `native_name`, `kind`, `reason`); the default is `acknowledged.csv` in `--out`.

The build refuses, and writes nothing, in these cases:

- A label that trains a class has no concept row, and `acknowledged.csv` does not list it.
- A family, genus or species concept names a MERMAID attribute under a different top-level root than the target of the label, and `acknowledged.csv` does not list it.
- A row of `acknowledged.csv` matches no case. This includes a row for a label that drops to background, which is never a missing-concept case. The error says `stale acknowledgement`.
- A row of `acknowledged.csv` has a `kind` that is not a case kind, or an empty `reason`.

A killed write leaves no `label_space.meta.yaml`, and nothing reads the directory until you run the build again.

Commit the whole directory, `acknowledged.csv` included.

## After a rebuild

1. Commit the input change first (for example `configs/class_to_concepts.csv`), then build from that clean tree.
2. Review the diff of each CSV and its `.meta.yaml`.
3. Commit the derived CSVs and their sidecars.
4. For SageMaker, merge and build the image again. A job reads `configs/` from its image. See [Build the training image](train-on-sagemaker.md#build-the-training-image).

A change to the derived configs changes model outputs. Run the evaluation and put the metrics in the PR. See [Compare two models](evaluate-a-model.md#compare-two-models).

## When something fails

| Symptom | Cause | Fix |
|---|---|---|
| `NotSynced` from a builder | `--cache-dir` has no sync marker for a version that the data config selects. | Run `scripts/sync_data.py` with the same data config and `--cache-dir`. |
| `NotCached: <path> is not in the cache; run sync first` | The version or taxonomy has a sync marker but the file is gone, or the taxonomy pin was never synced into this cache. | Run `scripts/sync_data.py` with the same data config and `--cache-dir`. |
| `DirtyTree` from a builder | Tracked files differ from `HEAD`, or a `--data-config` or `--schema-config` is not a git-tracked file. | Commit or stash the changes, then build again. If the dirt is the first config's output, commit it before you build the second. For an untracked input, commit the input or pass a tracked file. Every builder needs its concept table, data config and split files tracked. The label space also needs the training config, removal list, source mask and `acknowledged.csv` tracked. |
| `tests/configs/test_derived_configs.py` fails in CI | `configs/class_to_concepts.csv` changed after a sidecar was built, so its `concepts_csv_sha1` no longer matches. | Rebuild all three, in the order of this page. |
| At training start, `ValueError: label space ... does not match this run; rebuild it with scripts/build_label_space.py` | The dataset or taxonomy pins differ from those the label space was built from. The error lists each mismatch. | Rebuild the label space. |
| `tests/configs/test_derived_configs.py` fails in CI on a label space | The label keys, concept table, removal list or source mask changed after the label space was built, or its pins differ from `configs/data_config.yaml`. | Rebuild the label space last, from a clean tree. |
