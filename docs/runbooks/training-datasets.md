# Get the training datasets

Training and evaluation read pinned dataset versions from a local cache. This runbook says where the versions live, how to fill the cache, and how to add a dataset or update MERMAID.

CoralNet has its own runbook: [Recreate and update the CoralNet data](coralnet-data.md).

- [Where each dataset lives](#where-each-dataset-lives)
- [Get the data](#get-the-data)
- [Add a dataset](#add-a-dataset)
- [Update the MERMAID data](#update-the-mermaid-data)
- [Versions that cannot be pinned](#versions-that-cannot-be-pinned)
- [Known gaps](#known-gaps)

## Where each dataset lives

The citation, licence and rebuild steps of each external dataset are in the [segdata-etl README](../../packages/segdata-etl/README.md#external-datasets).

## Get the data

Prerequisites: AWS credentials that read `mermaid-ic-datasets`, and disk space for the cache. The full `configs/data_config.yaml` cache is about 800 GB.

1. Sync the pinned versions:

   ```bash
   uv run python scripts/sync_data.py --data-config configs/data_config.yaml --cache-dir <cache-dir>
   ```

   The script prints one line per dataset: the version and the resize id (`original` when the dataset is not resized). It prints the taxonomy version last.

2. Pass the same directory to the run: `scripts/train.py --cache-dir <cache-dir>` or `scripts/evaluate.py --cache-dir <cache-dir>`.

A reader raises `NotSynced` for a version, group selection or resize that has no marker, so sync with the data config that the run uses.

The launchers sync for you: [Slurm](train-on-slurm.md#fill-the-data-cache) syncs on the login node, and the [SageMaker](train-on-sagemaker.md) entrypoint checks a prebuilt cache from S3 for the production runs, or syncs into `/opt/ml/cache` for the dev runs.

## Add a dataset

A new data source adds an ETL module that publishes a version. `mermaidseg` does not change.

1. Write the ETL module in `packages/segdata-etl/src/segdata_etl/datasets/`, on the pattern of an existing module of the same kind: `catlin_seaview.py` (points), `benthos_yuval.py` or `ucsd_mosaics.py` (masks).
2. Map its labels to the MERMAID taxonomy. External and dense datasets use a curated CSV in `packages/segdata-etl/src/segdata_etl/label_maps/curated/<name>.csv`. The CSV has one key for the whole file, set by the ingest path rather than by masks versus points: lowercased `name` for a dataset ingested from an ingest prefix (`benthos_yuval` included), `label_id` for a Hugging Face dense ingest (`coralscapes_v2`, `ucsd_mosaics`).
3. Register the module in `_EXTERNAL_POOL_INGESTS` in `packages/segdata-etl/src/segdata_etl/cli.py` so that `segdata pool ingest <name>` runs it. A dataset ingested from an ingest prefix also needs an ingest module in `segdata_etl/ingest/`, listed in `DATASET_MODULES`; a Hugging Face dataset does not.
4. If the taxonomy pin that the dataset maps to is not yet published, stage it with `segdata taxonomy --stage-dir <stage>` and publish it with `segdata promote --stage-dir <stage> --taxonomy mermaid-benthic --version <tax>`. See [Taxonomy snapshot](../../packages/segdata-etl/README.md#taxonomy-snapshot).
5. Ingest the dataset into the pool, publish the parts, then build and publish a version. For a dataset ingested from an ingest prefix, load the raw release first with `segdata ingest`; it worked when `manifest.json` exists at `s3://<bucket>/external_validation_datasets/<name>/manifest.json`, where `<bucket>` is the `--bucket` default and the key prefix is the `--prefix` default. `<raw dir>` is the downloaded release (`catlin_seaview` downloads it when you omit `--data-dir`). The taxonomy pin flags take the pin values from the taxonomy published in step 4. The `taxonomy` block of any existing `configs/datasets/*.yaml` (for example `configs/datasets/benthos_yuval.yaml`) shows the current pin. Write the selection YAML that `version build` reads, for example at `configs/datasets/<name>.yaml`. Commit and push first, because staging refuses a dirty or unpushed tree and a selection that git does not track. Record the `version` and `manifest_sha256` that `version build` prints.

   ```bash
   uv run --package segdata-etl segdata ingest <name> --data-dir <raw dir>
   uv run --package segdata-etl segdata pool ingest <name> --stage-dir <stage> \
     --taxonomy-version <tv> --taxonomy-manifest-sha256 <tsha>
   uv run --package segdata-etl segdata promote --stage-dir <stage> --pool <name>
   uv run --package segdata-etl segdata version build --selection <selection.yaml> --stage-dir <stage>
   uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset <name> --version <version>
   ```

   The flags are in [Ingest a dataset into the pool](../../packages/segdata-etl/README.md#ingest-a-dataset-into-the-pool). `segdata pool ingest` is not `segdata ingest`, which loads a raw external release to S3.
6. Add the dataset to `configs/data_config.yaml` with that pin and a `train`, `val` or `test` block that selects its groups.
7. Add a row for each label to `configs/class_to_concepts.csv`, with the dataset in `source_dataset_source` and the label in `source_label_class_name`.
8. [Regenerate the derived configs](derived-configs.md).
9. Sync the cache. See [Get the data](#get-the-data).

## Update the MERMAID data

`mermaid_confirmed_annotations.parquet` in `s3://coral-reef-training/mermaid/` grows as MERMAID users confirm annotations. This repository does not write it.

1. Stage a part with the new cutoff:

   ```bash
   uv run --package segdata-etl segdata pool ingest mermaid --stage-dir <stage> \
     --annotation-date-cutoff YYYY-MM-DD \
     --taxonomy-version <version> --taxonomy-manifest-sha256 <sha256>
   ```

   `<version>` and `<sha256>` are the `version` and `manifest_sha256` of the `taxonomy` block of `configs/datasets/mermaid.yaml`. The pin is a published `mermaid-benthic` taxonomy: the ingest refuses a label whose benthic attribute or growth form id the taxonomy lacks, and records the pin on the label registry. Run `segdata pool ingest mermaid --help` for the flags.

2. Publish the part and the registry with `segdata promote --stage-dir <stage> --pool mermaid`. Get approval first: a published part cannot be changed. If promote stops, run it again: it skips what is already published. See [Promote pool parts](../../packages/segdata-etl/README.md#promote-pool-parts).
3. `configs/datasets/mermaid.yaml` (`policy: latest`) is reused unchanged. Edit its `taxonomy` block only when step 1 used a new taxonomy, then commit and push. Stage the version from the published parts:

   ```bash
   uv run --package segdata-etl segdata version build \
     --selection configs/datasets/mermaid.yaml --stage-dir <stage>
   ```

   Record the `version` and `manifest_sha256` that it prints.

4. Publish it with `segdata promote --stage-dir <stage> --dataset mermaid --version <version>`. See [Promote a version](../../packages/segdata-etl/README.md#promote-a-version).
5. Attach the feature vectors that sit next to the images in `coral-reef-training`, then publish the set:

   ```bash
   uv run --package segdata-etl segdata features attach mermaid \
     --version <version> --manifest-sha256 <sha> \
     --source-template 's3://coral-reef-training/mermaid/{image_id}_featurevector' \
     --extractor-spec <spec.json> --family <family> --stage-dir <stage>
   uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset mermaid --version <version>
   ```

   `<version>` and `<sha>` are the pin from step 3. `<family>` is the feature family, the `features/<store>/<family>/` key segment. `<spec.json>` is a JSON file with `class_path`, `crop_size`, `feature_dim` and `weights_sha256`, which must match the family's `_extractor_spec.json`. The repository commits no `<family>` value and no extractor spec JSON.

   See [MERMAID feature set](../../packages/segdata-etl/README.md#mermaid-feature-set) and [Attach a feature set](../../packages/segdata-etl/README.md#attach-a-feature-set).

6. Replace the `mermaid` pin in `configs/data_config.yaml` with the `version` and `manifest_sha256` from step 3.
7. [Regenerate the derived configs](derived-configs.md).
8. Sync the cache. See [Get the data](#get-the-data).

## Versions that cannot be pinned

A version whose manifest has an `extra_files` key cannot be read: the manifest schema in `packages/segdata-spec/src/segdata_spec/manifest.py` has no such field and forbids unknown keys. Pin a newer version of the same dataset.

## Known gaps

- The MERMAID parquet changes in place. A new `mermaid` version with the same cutoff holds the same annotations only if no annotation older than the cutoff changed in between.
