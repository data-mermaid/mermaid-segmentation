# Get the training datasets

Training and evaluation read pinned dataset versions from a local cache. `configs/data_config.yaml` pins the versions, `scripts/sync_data.py` fills the cache, and `scripts/train.py` and `scripts/evaluate.py` read only the cache. This runbook says where the versions live, how to fill the cache, and how to add a dataset or update MERMAID.

CoralNet has its own runbook: [Recreate and update the CoralNet data](coralnet-data.md).

- [How a dataset reaches training](#how-a-dataset-reaches-training)
- [Where each dataset lives](#where-each-dataset-lives)
- [Get the data](#get-the-data)
- [Add a dataset](#add-a-dataset)
- [Update the MERMAID data](#update-the-mermaid-data)
- [Versions that cannot be pinned](#versions-that-cannot-be-pinned)
- [Known gaps](#known-gaps)

## How a dataset reaches training

1. An ETL module in `packages/segdata-etl` stages the dataset as parts of the dataset pool (the `<dataset>_pool_ingest` Kedro pipeline), and `segdata promote --pool <dataset>` publishes them to the `mermaid-ic-datasets` bucket. The `version_build` Kedro pipeline stages a version from the parts that a committed selection names, and `segdata promote --dataset` publishes it. The version has a manifest, parquet tables (`images`, `labels`, `points` for point datasets, `stats/label_counts`) and the image files. Each label is mapped to a MERMAID benthic attribute and growth form in `labels.parquet`. The [segdata-spec README](../../packages/segdata-spec/README.md) defines the layout.
2. The data config pins the version by `version` and `manifest_sha256`. It also pins the taxonomy snapshot that the label roll-up uses (`segdata taxonomy` stages it and `segdata promote --taxonomy` publishes it), and selects the groups of each split.
3. `scripts/sync_data.py` downloads each pinned version into the cache and verifies it. For CoralNet it also resizes each image to 2048 px on its longest edge.
4. The readers in `mermaidseg/data/` open the cache: `PointDataset` for point datasets and `DenseDataset` for mask datasets.

The run records the pins in `model.json` under `lineage.data_version`. See [Data lineage](export-a-model.md#data-lineage).

## Where each dataset lives

| Dataset | Kind | Original source | Used in `data_config.yaml` for |
|---|---|---|---|
| `coralnet` | points | [CoralNet](https://coralnet.ucsd.edu/), through `coralnet-scraper` | train (train and val groups of the split file), test |
| `mermaid` | points | The MERMAID platform | train |
| `coralscapes_v2` | `dense` | Hugging Face `josauder/coralscapesV2` | train (train and validation groups), test |
| `ucsd_mosaics` | `dense` | Hugging Face `josauder/UCSD-mosaics-mirror` | train |
| `catlin_seaview` | points | [data.qld.edu.au/public/Q1281](http://data.qld.edu.au/public/Q1281/) | train |
| `moorea_labeled_corals` | points | EDI package [knb-lter-mcr.5006](https://portal.edirepository.org/nis/mapbrowse?scope=knb-lter-mcr&identifier=5006) | train |
| `pacific_labeled_corals` | points | Dryad [doi:10.5061/dryad.m5pr3](https://datadryad.org/dataset/doi:10.5061/dryad.m5pr3) | validation |
| `benthos_yuval` | `dense` | Dryad [doi:10.5061/dryad.8cz8w9gm3](https://datadryad.org/dataset/doi:10.5061/dryad.8cz8w9gm3) | validation |

Every version is under `s3://mermaid-ic-datasets/datasets/<name>/<version>/`, the taxonomy under `s3://mermaid-ic-datasets/taxonomy/mermaid-benthic/<version>/`, and the image files under the `image_store` prefix of the manifest. The citation, licence and rebuild steps of each external dataset are in the [segdata-etl README](../../packages/segdata-etl/README.md#external-datasets).

## Get the data

Prerequisites: AWS credentials that read `mermaid-ic-datasets`, and disk space for the cache. The full `configs/data_config.yaml` cache is about 800 GB.

1. Sync the pinned versions:

   ```bash
   uv run python scripts/sync_data.py --data-config configs/data_config.yaml --cache-dir <cache-dir>
   ```

   `--workers N` sets the download threads (default 16). The script prints one line per dataset: the version and the resize id (`original` when the dataset is not resized). It prints the taxonomy version last.

2. Pass the same directory to the run: `scripts/train.py --cache-dir <cache-dir>` or `scripts/evaluate.py --cache-dir <cache-dir>`.

The sync checks each manifest against its pinned sha256, each table against the manifest, and each image or mask against its recorded size and checksums. It then writes a marker for each synced version. A reader raises `NotSynced` for a version, group selection or resize that has no marker, so sync with the data config that the run uses. A second sync into the same cache downloads only what is missing.

The launchers sync for you: [Slurm](train-on-slurm.md#fill-the-data-cache) syncs on the login node, and the [SageMaker](train-on-sagemaker.md) entrypoint checks a prebuilt cache from S3 for the production runs, or syncs into `/opt/ml/cache` for the dev runs.

## Add a dataset

A new data source adds an ETL module that publishes a version. `mermaidseg` does not change.

1. Write the dataset's per-family logic, on the pattern of an existing dataset of the same kind and ingest path:
   - A Hugging Face dense dataset is a module in `packages/segdata-etl/src/segdata_etl/datasets/` with a `DenseSource`, on the pattern of `ucsd_mosaics.py` or `coralscapes_v2.py`. The module pins the Hugging Face revision.
   - A dataset ingested from an ingest prefix has a pure prepare node for its family, which returns the points or tiles. `pacific_labeled_corals.py` (points) and `benthos_yuval.py` (masks) in `packages/segdata-etl/src/segdata_etl/datasets/` hold theirs. `catlin_seaview` and `moorea_labeled_corals` have theirs in `packages/segdata-etl/src/segdata_etl/pipelines/external_pool_ingest/nodes.py`.
2. Map its labels to the MERMAID taxonomy. External and dense datasets use a curated CSV in `packages/segdata-etl/src/segdata_etl/label_maps/curated/<name>.csv`. The mapping goes into the published version's `labels.parquet`. The CSV has one key for the whole file, set by the ingest path rather than by masks versus points: lowercased `name` for a dataset ingested from an ingest prefix (`benthos_yuval` included), `label_id` for a Hugging Face dense ingest (`coralscapes_v2`, `ucsd_mosaics`).
3. Register the dataset so that its ingest runs. A Hugging Face dataset is registered in `DENSE_SOURCES` in `packages/segdata-etl/src/segdata_etl/catalog_datasets.py`, which registers the `<name>_pool_ingest` pipeline. A dataset ingested from an ingest prefix needs an ingest module in `segdata_etl/ingest/` with a `SPEC`, listed in `DATASETS` in `packages/segdata-etl/src/segdata_etl/pipelines/raw_ingest/pipeline.py`, and an entry in `FAMILIES` in `packages/segdata-etl/src/segdata_etl/pipelines/external_pool_ingest/pipeline.py`, which registers the `<name>_pool_ingest` pipeline.
4. If the taxonomy pin that the dataset maps to is not yet published, stage it with `segdata taxonomy --stage-dir <stage>` and publish it with `segdata promote --stage-dir <stage> --taxonomy mermaid-benthic --version <tax>`. The pool ingests of `mermaid` and of the external and dense datasets refuse a pin that is only staged. See [Taxonomy snapshot](../../packages/segdata-etl/README.md#taxonomy-snapshot).
5. Ingest the dataset into the pool, publish the parts, then build and publish a version. Write the selection YAML that the `version_build` pipeline reads, for example at `configs/datasets/<name>.yaml`. Commit and push first, because staging refuses a dirty or unpushed tree and a selection that git does not track. Record the `version` and `manifest_sha256` that the `version_build` run prints.

   The pool ingest and the `version_build` pipeline run from `packages/segdata-etl`. The `segdata` commands run from the repository root. `<stage>` must be an absolute path, because `stage_dir` is used as given and a relative path resolves against each command's own directory. `selection` is relative to the repository root, even though the command runs from `packages/segdata-etl`.

   ```bash
   cd packages/segdata-etl
   KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=<name>_pool_ingest \
     --params=stage_dir=<stage>,taxonomy_version=<tv>,taxonomy_manifest_sha256=<tsha>
   cd ../..
   uv run --package segdata-etl segdata promote --stage-dir <stage> --pool <name>
   cd packages/segdata-etl
   KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=version_build \
     --params=selection=<selection.yaml>,stage_dir=<stage>
   cd ../..
   uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset <name> --version <version>
   ```

   The flags are in [Ingest a dataset into the pool](../../packages/segdata-etl/README.md#ingest-a-dataset-into-the-pool). A pool ingest is not the `<name>_raw_ingest` pipeline, which loads a raw external release to S3.
6. Add the dataset to `configs/data_config.yaml` with that pin and a `train`, `val` or `test` block that selects its groups.
7. Add a row for each label to `configs/class_to_concepts.csv`, with the dataset in `source_dataset_source` and the label in `source_label_class_name`.
8. [Regenerate the derived configs](derived-configs.md).
9. Sync the cache. See [Get the data](#get-the-data).

## Update the MERMAID data

`mermaid_confirmed_annotations.parquet` in `s3://coral-reef-training/mermaid/` grows as MERMAID users confirm annotations. This repository does not write it. A part of the `mermaid` pool family freezes it at a cutoff date, and a `mermaid` version resolves from the published parts.

1. Stage a part with the new cutoff:

   ```bash
   cd packages/segdata-etl
   KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=mermaid_pool_ingest \
     --params=stage_dir=<stage>,annotation_date_cutoff=YYYY-MM-DD,taxonomy_version=<version>,taxonomy_manifest_sha256=<sha256>
   cd ../..
   ```

   `<stage>` must be an absolute path; the reason is in step 5 of [Add a dataset](#add-a-dataset).

   The pin is a published `mermaid-benthic` taxonomy: the ingest refuses a label whose benthic attribute or growth form id the taxonomy lacks, and records the pin on the label registry. The ingest extends the family's label registry, so labels keep their ids, and reuses the row of an image whose source is unchanged. An image whose bytes changed gets a `~<crc8>` key.

2. Publish the part and the registry with `segdata promote --stage-dir <stage> --pool mermaid`. Get approval first: a published part cannot be changed. If promote stops, run it again: it skips what is already published. See [Promote pool parts](../../packages/segdata-etl/README.md#promote-pool-parts).
3. Commit a selection YAML for the version, with `family: mermaid`, `kind: points` and `label_mode: identity`. The keys are the fields of `SelectionConfig` (`packages/segdata-etl/src/segdata_etl/pool/selection.py`). Then stage the version from the published parts:

   ```bash
   cd packages/segdata-etl
   KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=version_build \
     --params=selection=<selection.yaml>,stage_dir=<stage>
   cd ../..
   ```

   `selection` is relative to the repository root. `<stage>` must be absolute (see [Add a dataset](#add-a-dataset)). Record the `version` and `manifest_sha256` that it prints.

4. Publish it with `segdata promote --stage-dir <stage> --dataset mermaid --version <version>`. See [Promote a version](../../packages/segdata-etl/README.md#promote-a-version).
5. Attach the feature vectors that sit next to the images in `coral-reef-training`, then publish the set:

   ```bash
   cd packages/segdata-etl
   KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=features_attach \
     --params=dataset=mermaid,dataset_version=<version>,manifest_sha256=<sha>,feature_family=<family>,source_template=s3://coral-reef-training/mermaid/{image_id}_featurevector,extractor_spec=<spec.json>,stage_dir=<stage>
   cd ../..
   uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset mermaid --version <version>
   ```

   `<spec.json>` and `<stage>` must be absolute paths.

   The attach stops when an image has no vector unless you pass `allow_missing=true`. An image under a `~<crc8>` key gets a vector key with the same suffix. A vector that no longer covers its image's points moves to a key with a `~p<8 hex>` suffix. See [MERMAID feature set](../../packages/segdata-etl/README.md#mermaid-feature-set) and [Attach a feature set](../../packages/segdata-etl/README.md#attach-a-feature-set).

6. Replace the `mermaid` pin in `configs/data_config.yaml` with the `version` and `manifest_sha256` from step 3.
7. [Regenerate the derived configs](derived-configs.md).
8. Sync the cache. See [Get the data](#get-the-data).

## Versions that cannot be pinned

A version whose manifest has an `extra_files` key cannot be read: the manifest schema in `packages/segdata-spec/src/segdata_spec/manifest.py` has no such field and forbids unknown keys. Pin a newer version of the same dataset. The current pins are in `configs/data_config.yaml`.

## Known gaps

- The MERMAID parquet changes in place. A new `mermaid` version with the same cutoff holds the same annotations only if no annotation older than the cutoff changed in between.
