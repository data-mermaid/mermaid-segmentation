# segdata-etl

Publishes the datasets that segmentation training reads, as the versioned datasets and taxonomy that `segdata_spec` defines in `mermaid-ic-datasets`.

See [Add a dataset](../../docs/runbooks/training-datasets.md#add-a-dataset).

## Contents

- [Scope](#scope)
- [CoralNet](#coralnet)
- [CoralNet dataset versions](#coralnet-dataset-versions)
- [CoralNet split](#coralnet-split)
- [Stage and publish a dataset](#stage-and-publish-a-dataset)
- [Attach a feature set](#attach-a-feature-set)
- [Dataset pool](#dataset-pool)
- [Ingest an external dataset](#ingest-an-external-dataset)
- [External datasets](#external-datasets)
- [Taxonomy snapshot](#taxonomy-snapshot)
- [Tests](#tests)

| Command | Does |
|---|---|
| `kedro run --pipelines=coralnet_build` | Builds the CoralNet annotations and images tables from a scrape, and uploads them (see [CoralNet](#coralnet)). |
| `kedro run --pipelines=<name>_raw_ingest` | Loads a raw external release (`catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals` or `benthos_yuval`) into the `external_validation_datasets/<name>/` prefix. It is not a pool ingest (see [Ingest an external dataset](#ingest-an-external-dataset)). |
| `kedro run --pipelines=<dataset>_pool_ingest` | Stages one pool part per group and the label registry of `mermaid`, an ingested external dataset (`catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals` or `benthos_yuval`) or a Hugging Face dense dataset (`coralscapes_v2` or `ucsd_mosaics`) (see [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool)). |
| `segdata promote` | Uploads a staged dataset or taxonomy version to `mermaid-ic-datasets` (see [Promote a version](#promote-a-version)). |
| `segdata promote --pool <family>` | Uploads a family's staged pool parts and label registries (see [Promote pool parts](#promote-pool-parts)). |
| `kedro run --pipelines=coralnet_pool_ingest` | Stages one pool part per changed CoralNet source of a build run, and the label registry (see [Ingest CoralNet into the pool](#ingest-coralnet-into-the-pool)). |
| `kedro run --pipelines=coralnet_mappings_snapshot` | Writes the live MERMAID LabelMapping API's CoralNet rows as a snapshot JSON (see [Write the curated selection](#write-the-curated-selection)). |
| `kedro run --pipelines=pool_seed` | Splits a dataset version into per-group pool parts and a label registry (see [Seed the pool from a version](#seed-the-pool-from-a-version)). |
| `kedro run --pipelines=version_build` | Stages a schema version 3 version resolved from pool parts by a committed selection (see [Build a version from a selection](#build-a-version-from-a-selection)). |
| `kedro run --pipelines=verify_republish` | Compares an old version's tables with its republished version (see [Compare a republished version](#compare-a-republished-version)). |
| `kedro run --pipelines=features_attach` | Stages existing feature vectors as a feature set of a published version, for `segdata promote` (see [Attach a feature set](#attach-a-feature-set)). |
| `segdata taxonomy` | Stages the MERMAID benthic taxonomy as a version (see [Taxonomy snapshot](#taxonomy-snapshot)). |
| `kedro run --pipelines=split_build`, `kedro run --pipelines=split_leakage` | Builds and checks the CoralNet split (see [CoralNet split](#coralnet-split)). |

## Scope

**Does not own:** downloading CoralNet. That is [`coralnet-scraper`](../coralnet-scraper/README.md). Nor the MERMAID parquet or the Hugging Face datasets, except as the sources of the `mermaid`, `coralscapes_v2` and `ucsd_mosaics` pool ingests.
A root `uv sync` does not install the package.

```bash
uv run --package segdata-etl segdata <command> ...
```

## CoralNet

**End to end:** to recreate or update the CoralNet data, scrape through training, follow the [CoralNet data runbook](../../docs/runbooks/coralnet-data.md).

### Outputs

Files are written locally to `outputs/coralnet-dataset/<version>/` (change the base with `output_dir`):

| File | Written by |
|---|---|
| `coralnet_annotations_<version>.parquet` | annotations stage |
| `coralnet_id2name_<version>.json` | annotations stage |
| `coralnet_images_<version>.parquet` | images stage |

### Run

Export the environment first; see [Environment variables](#environment-variables). Then run the `coralnet_build` pipeline from `packages/segdata-etl`:

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=coralnet_build --params=source_ids=all,version_tag=<run>
cd ../..
```

The pipeline runs two stages in order, `coralnet_build.annotations` and `coralnet_build.images`. Each writes its files under `<output_dir>/<version>/`, checks them, then uploads them. A failed annotations stage stops the images stage.

| Stage | Reads |
|---|---|
| `annotations` | The source CSVs on S3 |
| `images` | The annotations parquet, and the image headers on S3 |

Parameters, set with `--params`:

| Parameter | Default | Effect |
|---|---|---|
| `source_ids` | none (required) | `all` for every `s<id>/` folder under the prefix, or the sources to read as a quoted `;`-joined list: `source_ids='3;12'`. A bare number is refused, because `--params` would read `012` as 10. Quote the whole option so the shell keeps the inner quotes: `"--params=source_ids='12',version_tag=<run>"`. |
| `version_tag` | `YYYYMMDD_<sha>` | Run version tag. It names the run only. Quote it if it could read as a number, and quote the whole option so the shell keeps the inner quotes: `"--params=source_ids='12',version_tag='20261207_1234567'"`. |
| `overwrite` | `false` | Let an upload replace an existing key under `etl-outputs/coralnet/<version>/`. Without it, an upload to an existing key raises `RuntimeError`. A `coralnet_pool_ingest` run that reads this run then reads different data. |
| `output_dir` | `outputs/coralnet-dataset` | Base of the local output directory. |
| `workers` | `16` | Concurrent S3 workers. |

Every run uploads each output file to `etl-outputs/coralnet/<version>/` in `MERMAID_CORALNET_BUCKET`. There is no flag to skip the upload. `coralnet_pool_ingest` reads the run only from S3.

Without `version_tag`, the default tag is computed per run. Pass the same `version_tag` to a re-run so its outputs share one run directory.

To re-run the images stage alone:

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=coralnet_build --namespaces=coralnet_build.images --params=version_tag=<run>,source_ids=all,overwrite=true
cd ../..
```

The images stage reads the annotations parquet for that tag from S3. It is refused until the annotations stage has uploaded it, which happens only when that stage passed.

### Check a build for completeness

The exclusion kinds and their checks are in `src/segdata_etl/datasets/coralnet/annotations.py`.

A source folder without a marker is excluded as `not_complete`. To mark such sources, run `coralnet-scrape verify-existing`; see the scraper's [Run](../coralnet-scraper/README.md#run).

#### Known exclusions

`src/segdata_etl/datasets/coralnet/data/known_exclusions.csv` lists them, one row per source: `source_id`, `kind` and `reason`, sorted by `source_id`. `kind` is one of `private`, `deleted`, `no_confirmed`, `content_error` or `rejected`.

`rejected` keeps a complete source out of the build until someone checks its data. Put the issue that tracks the check in the reason. To let the source back in, delete its row.

At the end, the annotations stage logs two summaries.

- At INFO level, the excluded sources that the file lists.
- At ERROR level, the excluded sources that it does not list. Rows ready to paste follow, as `<source_id>,<kind>,<exclusion kind>`. Replace `<kind>` with one of the kinds above, and the exclusion kind, which lands in `reason`, with why the source is excluded, before you add a row.

A listed source that the build included is logged at WARNING as a stale entry. Remove its row.

Failures: each stage writes its local files, then raises before it uploads.

| Stage | Raises when |
|---|---|
| `annotations` | A source that `known_exclusions.csv` does not list is excluded, or no annotation rows are built. |
| `images` | An image has no dimensions, except a `not_found` image that the pool holds or that its marker lists as skipped. |

A run that raises still leaves its local files under `<output_dir>/<version>/`, and uploads nothing from the failed stage.

#### Environment variables

Nothing loads `.env` for you: neither the package nor `uv run`. Copy the variables from `.env.example` into `.env`, then export them in your shell before the command:

```bash
set -a; source .env; set +a
```

`coralnet_build` and `coralnet_pool_ingest` require `MERMAID_CORALNET_BUCKET`, the scrape bucket.

Both pipelines take `workers` from `--params`.

S3 access uses the default boto3 credential chain, for example `AWS_PROFILE`. The credentials must read `MERMAID_CORALNET_BUCKET` and `mermaid-ic-datasets`. `coralnet_build` also writes to `MERMAID_CORALNET_BUCKET`.

### Known gaps

Duplicate images (the same photo in several sources) are removed only from the curated `coralnet` version, and only the images that `image_blacklist.parquet` lists. Any other duplicate stays.

## CoralNet dataset versions

CoralNet reaches training in two steps: the `coralnet_pool_ingest` pipeline stages a build run as parts of the `coralnet` [dataset pool](#dataset-pool) family, and the `version_build` pipeline stages the `coralnet-raw` and `coralnet` dataset versions from those parts. `segdata promote` publishes each. For the order to run them in, see [Publish CoralNet dataset versions](../../docs/runbooks/coralnet-data.md#publish-coralnet-dataset-versions).

### Stage directory, version name and publish guard

These rules apply to every pool ingest, the `version_build` pipeline and `segdata taxonomy --stage-dir`.

- **Stage.** `--stage-dir`, or `stage_dir` of a pipeline, is a local directory. No stage command writes to S3.
- **Publish guard.** `segdata_spec.git.publishable_repo` raises `PublishRefused` when tracked files have uncommitted changes, or when no remote branch contains HEAD. It raises `FileNotFoundError` when no directory at or above the package holds both `.git` and `uv.lock`, so run the commands from a git checkout.
- **Pin.** On success the `version_build` pipeline and `taxonomy` print `version: <version>` and `manifest_sha256: <sha256>`. These two values are the pin that the next command takes. `segdata promote` publishes the staged version under the same name, so the pin of a staged version is the pin of the published one.

### Ingest CoralNet into the pool

The build run must be on S3, which every `coralnet_build` run ensures. Every source needs its `_complete.json`, with `completed_at`, and its `image_list.csv`; otherwise the run raises `RuntimeError`.

Run the pipeline from `packages/segdata-etl`:

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=coralnet_pool_ingest --params=build_run=<run>,source_ids=all,stage_dir=<stage>
cd ../..
```

| Parameter | Default | Effect |
|---|---|---|
| `build_run` | none (required) | Build run under `etl-outputs/coralnet/` to ingest. Quote it if it could read as a number, and quote the whole option so the shell keeps the inner quotes: `"--params=build_run='20261207_1234567',source_ids=all,stage_dir=<stage>"`. |
| `source_ids` | none (required) | `all`, or the sources to ingest as a quoted `;`-joined list, with the whole option quoted: `"--params=build_run=<run>,source_ids='3;12',stage_dir=<stage>"`. The quoting rule is in the `source_ids` row of [Run](#run). |
| `stage_dir` | none (required) | Local stage directory. It must be absolute, for the reason given in [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool). |
| `cache_dir` | `outputs/segdata-cache` | Local cache, relative to `packages/segdata-etl`. Optional. |
| `workers` | `16` | Concurrent S3 workers. Optional. |

The run reads `coralnet_annotations_<run>.parquet`, `coralnet_images_<run>.parquet` and `coralnet_id2name_<run>.json` from `etl-outputs/coralnet/<run>/` in `MERMAID_CORALNET_BUCKET`, which is required: the run raises `ValueError` when it is unset. It reads each source's `image_list.csv` and lists its `images/` folder under `MERMAID_CORALNET_PREFIX`. See [Environment variables](#environment-variables).

A part is staged only when its tables, drop counts, kind or image store differ from the group's newest part, staged or published. A staged part logs `group s<id>: part <ingest_id> staged`. A source whose tables equal it logs `group s<id>: part <ingest_id> unchanged`. A source left with no image or no point stages no new part: the other sources are still staged, then the run raises `EmptiedGroups`, which names that source and its drop counts.

Run a full corpus on an EC2 host in `us-east-1`.

Publish the parts and the registry with `segdata promote --stage-dir <stage> --pool coralnet`; see [Promote pool parts](#promote-pool-parts).

#### Resume an ingest

The probe results are checkpointed per source in `<stage>/checkpoints/coralnet-<build_run>-<sha7>/s<source-id>.parquet`, where `<sha7>` is the first 7 characters of the HEAD commit. A rerun of the same command with the same `stage_dir` and commit probes only the images that the checkpoint lacks.

#### Delete scrape originals

To delete originals safely:

1. Ingest the build run and publish the parts with `promote --pool coralnet`.
2. Delete only the originals whose `image_id` the group's latest published part holds.

No command deletes originals. The part is `s3://mermaid-ic-datasets/pool/coralnet/s<source-id>/<ingest_id>/`, and the latest is the published part with the newest `created_at` in its `ingest.json` (see [segdata-spec Pool](../segdata-spec/README.md#pool)). Each row of its `images.parquet` holds the original's key as `source_key` in `attrs`. The credentials need delete on `MERMAID_CORALNET_BUCKET`. Keep each source's `image_list.csv` and `_complete.json`: `coralnet_pool_ingest` needs them.

A part staged before the deletion still plans copies from the scrape, so promote it before you delete.

### Build CoralNet versions

The command, its `--params`, the selection keys and the exclusion rules are in [Build a version from a selection](#build-a-version-from-a-selection).

`coralnet-raw.yaml` takes the `latest` policy and the `exclusions` file `packages/segdata-etl/src/segdata_etl/datasets/coralnet/data/known_exclusions.csv`. Give the curated selection the same policy and exclusions, and build both from the same published pool state: the `split_build` pipeline requires the curated and raw versions to list the same ingests.

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=version_build \
  --params=selection=configs/datasets/coralnet-raw.yaml,stage_dir=<stage>
cd ../..
```

`<stage>` must be absolute, and `selection` is relative to the repository root; see [Build a version from a selection](#build-a-version-from-a-selection). It prints the version's pin. To publish it, see [Build and publish coralnet-raw](../../docs/runbooks/coralnet-data.md#build-and-publish-coralnet-raw).

#### Write the curated selection

The curated selection names its curation inputs and a label-mapping snapshot, both committed, and a published taxonomy:

1. Publish a `mermaid-benthic` taxonomy version; see [Taxonomy snapshot](#taxonomy-snapshot).
2. Write a snapshot of the live MERMAID LabelMapping API (`/v1/classification/labelmappings/?provider=CoralNet` on `api.datamermaid.org`) to `configs/datasets/coralnet/label_mappings_<YYYYMMDD>.json`, where `<YYYYMMDD>` is the UTC date of the fetch. The run does not create the folder, and `snapshot_out` is relative to the repo root:

   ```bash
   mkdir -p configs/datasets/coralnet
   cd packages/segdata-etl
   KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=coralnet_mappings_snapshot \
     --params=snapshot_out=configs/datasets/coralnet/label_mappings_<YYYYMMDD>.json
   cd ../..
   ```

   The file holds `fetched_at`, `sha256` (a digest of the records) and `records`, a list sorted by CoralNet label id (`provider_id`). An unreachable API or an HTTP error stops the run before it writes the file.
3. Compute the sha256 of the snapshot file's bytes, for example with `shasum -a 256 configs/datasets/coralnet/label_mappings_<YYYYMMDD>.json`. This is not the `sha256` inside the file.
4. Write `configs/datasets/coralnet.yaml`:

   ```yaml
   dataset: coralnet
   family: coralnet
   kind: points
   policy: latest
   pinned: {}
   labels_ingest: null
   taxonomy:
     name: mermaid-benthic
     version: <tax>
     manifest_sha256: <sha>
   label_mode: mapped
   exclusions: packages/segdata-etl/src/segdata_etl/datasets/coralnet/data/known_exclusions.csv
   curate:
     overrides: packages/segdata-etl/src/segdata_etl/datasets/coralnet/curate/data/annotation_overrides.parquet
     blacklist: packages/segdata-etl/src/segdata_etl/datasets/coralnet/curate/data/image_blacklist.parquet
   label_mapping:
     path: configs/datasets/coralnet/label_mappings_<YYYYMMDD>.json
     sha256: <sha256 of the snapshot file>
   source:
     type: coralnet-scrape
     citation: null
     license: null
   ```

   `<tax>` and `<sha>` are the `version:` and `manifest_sha256:` that `segdata taxonomy` printed in step 1.

5. Commit the snapshot and the selection, and push.
6. Build and publish the curated version; see [Build and publish the curated version](../../docs/runbooks/coralnet-data.md#build-and-publish-the-curated-version).

## CoralNet split

The committed result is `configs/splits/coralnet.csv` with its provenance in `configs/splits/coralnet.meta.yaml`. The committed `coralnet.meta.yaml` records the provenance of the committed split (whitelists, builder commit, manual overrides), not the `pins` and `inputs` layout that `split_build` writes. The file format and coverage check are in [segdata-spec](../segdata-spec/README.md#splits).

### Build a split

The split tuning parameters and their defaults are the fields of `SplitParams` in `src/segdata_etl/splits/builder.py`. Override one as `split_params.<field>=<value>` in `--params`.

`split_build` refuses a tree where tracked files differ from `HEAD` before it writes anything, and needs no push. Point `out_dir` at a scratch directory, not `configs/splits/`, then copy the reviewed output in by hand.

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=split_build \
  --params=coralnet_version=<curated>,coralnet_manifest_sha256=<curated-sha>,\
raw_version=<raw>,raw_manifest_sha256=<raw-sha>,\
taxonomy_version=<tax>,taxonomy_manifest_sha256=<tax-sha>,\
cache_dir=<cache>,\
near_dup_labels=<labels.csv>,metadata=<metadata.csv>,\
test_sources=<test.txt>,exclude_sources=<exclude.txt>,\
training_config=<training.yaml>,\
out_dir=<scratch-dir>
```

Every param except `cache_dir` and `split_params.<field>` is required. A param that is left out fails the run with an error naming the missing `--params` key. The bucket is the dataset bucket.

The pins are the published `coralnet`, `coralnet-raw` and `mermaid-benthic` versions. The command refuses a taxonomy that is not published, and a raw version that does not resolve from the same ingests as the curated one. `<cache>` is a local directory that the pinned tables are synced into; it defaults to `outputs/segdata-cache`, relative to `packages/segdata-etl`. `near_dup_labels` is a CSV of `image_a`, `image_b`, `source_a`, `source_b`, `label`; the last row per pair wins, and `dup` or `unsure` links the two sources. `metadata` is a CSV of `source_id`, `admins` (separated by `;`), `latitude`, `longitude`. `test_sources` and `exclude_sources` list one source id per line, and `#` starts a comment. `training_config`'s `training.class_subset` is the class space. None of these input files is committed, and no source for them is recorded.

On success it writes `coralnet.csv`, `coralnet.meta.yaml`, `class_distribution.csv` and `summary.json` to `out_dir`. Run the leakage check on the new file before you copy it in. Copy only `coralnet.csv` into `configs/splits/`. The committed `coralnet.meta.yaml` records the manual overrides that `tests/configs/test_coralnet_split.py` checks, and it is edited by hand.

### Check a split for leakage

The check reports:
- images of val that also appear in train, and images of test that also appear in train or val, per group;
- pairs of groups in different splits that share an image.

The pipeline prints the report and writes `leakage_per_source.csv`, `leakage_pairs.csv` and `leakage_split_groups.csv` to `out_dir`. It fails with `LeakageFound`, a non-zero exit, when an image of val or test is also in an earlier split or two groups in different splits share an image, and exits 0 otherwise. The split-file reader refuses a file whose `split_group` spans splits, counting `excluded` as a split, with `SplitFileInvalid` before any check runs. Rows marked `excluded` are left out of the checks. Groups the file does not list are left out.

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=split_leakage \
  --params=split_file=../../configs/splits/coralnet.csv,\
coralnet_version=<v>,coralnet_manifest_sha256=<sha>,\
cache_dir=<cache>,out_dir=<report-dir>
```

Every param except `cache_dir` (default `outputs/segdata-cache`, relative to `packages/segdata-etl`) is required; a missing one fails the run with an error naming it. `<v>` and `<sha>` are the published `coralnet` pin, for example the one in `configs/data_config.yaml`. A clean split prints `<split> images also in <other split>: 0/<n>` for each pair of splits, `cross-split group pairs: 0` and `split_groups spanning splits: 0`.

## Stage and publish a dataset

[Dataset pool](#dataset-pool) gives the flow and links to the rules every ingest follows. CoralNet has its own ingest: [Ingest CoralNet into the pool](#ingest-coralnet-into-the-pool).

### Ingest a dataset into the pool

`<dataset>` is `mermaid`, `catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals`, `benthos_yuval`, `coralscapes_v2` or `ucsd_mosaics`. The pool family is the dataset name.

The raw ingest and the pool ingest are different steps. The `<name>_raw_ingest` pipeline loads a raw release into `s3://<bucket>/external_validation_datasets/<name>/` (see [Ingest an external dataset](#ingest-an-external-dataset)). The pool ingest reads that prefix and stages pool parts under the stage directory. The Hugging Face datasets and MERMAID have no raw ingest.

The four external datasets run as Kedro pipelines, `catlin_seaview_pool_ingest`, `moorea_labeled_corals_pool_ingest`, `pacific_labeled_corals_pool_ingest` and `benthos_yuval_pool_ingest`. The two Hugging Face dense datasets run as Kedro pipelines too, `coralscapes_v2_pool_ingest` and `ucsd_mosaics_pool_ingest`. `mermaid` runs as the Kedro pipeline `mermaid_pool_ingest`. `coralnet` runs as the Kedro pipeline `coralnet_pool_ingest` (see [Ingest CoralNet into the pool](#ingest-coralnet-into-the-pool)).

S3 access uses the default boto3 credential chain. Each ingest refuses a dirty or unpushed git tree before any S3 call, and writes nothing to S3.

Run the pipeline from `packages/segdata-etl`, then promote from the repository root. `mermaid_pool_ingest` also takes `annotation_date_cutoff=YYYY-MM-DD` in `--params`.

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=<dataset>_pool_ingest \
  --params=stage_dir=<stage>,taxonomy_version=<tv>,taxonomy_manifest_sha256=<tsha>
cd ../..
uv run --package segdata-etl segdata promote --stage-dir <stage> --pool <dataset>
```

`<stage>` must be an absolute path, because `stage_dir` is used as given and a relative path resolves against each command's own directory.

`stage_dir`, `taxonomy_version` and `taxonomy_manifest_sha256` are required: a missing one fails the run with an error naming it. `mermaid_pool_ingest` also requires `annotation_date_cutoff` (see [MERMAID](#mermaid)), and the run refuses any form other than `YYYY-MM-DD`. Its `annotations_uri` is optional and defaults to `s3://coral-reef-training/mermaid/mermaid_confirmed_annotations.parquet`. `cache_dir` (default `outputs/segdata-cache`, relative to `packages/segdata-etl`) and `workers` (default 16) are optional. An external pipeline reads only the default ingest bucket, `dev-datamermaid-sm-sources`. A Hugging Face pipeline has no `revision` parameter: it always stages the revision pinned in the dataset's module (`datasets/coralscapes_v2.py`, `datasets/ucsd_mosaics.py`), so a new revision is a code change. The recorded `etl.command` is the `kedro run` line without `cache_dir` and `workers`.

It reads `mermaid-ic-datasets` and the source. For `catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals` and `benthos_yuval`, the source is the prefix that the [`<name>_raw_ingest` pipeline](#run-an-ingest) wrote, so that prefix must exist. For `mermaid` it is `coral-reef-training`. `coralscapes_v2` and `ucsd_mosaics` download the pinned revision from Hugging Face, so they need network access; the git-tree check and then the taxonomy pin check run before any download. `<tv>` and `<tsha>` are a published `mermaid-benthic` pin: the `taxonomy` of `configs/datasets/<dataset>.yaml`, or a newer one from [Taxonomy snapshot](#taxonomy-snapshot). If you use a new pin, put the same pin in the selection before the `version_build` run. The log names each group's part as `staged` or `unchanged`. `promote` is irreversible: get approval first ([Promote pool parts](#promote-pool-parts)).

When a group loses every image, the pipeline stages the other groups, then fails with `EmptiedGroups`, a non-zero exit.

#### MERMAID ingest

The ingest needs the pinned `mermaid-benthic` taxonomy, and refuses a pin that is not published in `mermaid-ic-datasets` (`PublishRefused`), even when `cache_dir` already holds it.

#### MERMAID feature set

Run the `features_attach` pipeline after `promote` has published the `mermaid` version. `<v>` and `<sha>` are the pin that the `version_build` run printed.

The vectors are the pyspacer feature vectors that the MERMAID platform keeps beside each image, `s3://coral-reef-training/mermaid/<image_id>_featurevector`. Pass that path as the source template:

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=features_attach \
  --params=dataset=mermaid,dataset_version=<v>,manifest_sha256=<sha>,feature_family=<family>,\
source_template=s3://coral-reef-training/mermaid/{image_id}_featurevector,\
extractor_spec=<spec.json>,stage_dir=<stage>
cd ../..
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset mermaid --version <v>
```

[Attach a feature set](#attach-a-feature-set) explains `<family>` (`feature_family`) and the extractor spec.

#### Make a version

The `version_build` pipeline reads a selection YAML that you commit, for example at `configs/datasets/<dataset>.yaml`, and stages the version that the published parts resolve to. For these datasets the selection has `label_mode: identity` and `family` equal to the dataset name. Its `kind` is `points` for `mermaid`, `catlin_seaview`, `moorea_labeled_corals` and `pacific_labeled_corals`, and `dense` for `benthos_yuval`, `coralscapes_v2` and `ucsd_mosaics`. For a dataset whose registry records a taxonomy pin, the selection's `taxonomy` must equal that pin. The keys are the fields of `SelectionConfig` (`segdata_etl/pool/selection.py`). The committed selections are `configs/datasets/<dataset>.yaml`. Build and publish it as in [Build a version from a selection](#build-a-version-from-a-selection), after `promote --pool`.

### Promote a version

Publishing is irreversible. `mermaid-ic-datasets` denies overwrite and delete, so a promoted version stays as it is. Get explicit approval before you run `promote`.

```bash
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset <dataset> --version <version>
```

`promote` publishes only a schema version 3 version and refuses a version 1 or 2 version.

If `promote` stops, run it again: it continues from the objects already written. When every staged unit is already published, `promote` refuses the version as already published.

## Attach a feature set

The `features_attach` pipeline stages feature vectors that already exist as a feature set of a published dataset version. Use it for a published version that has no feature set for the family, such as a `mermaid` version.

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=features_attach \
  --params=dataset=<dataset>,dataset_version=<v>,manifest_sha256=<sha>,feature_family=<family>,\
extractor_spec=<spec.json>,stage_dir=<stage>
cd ../..
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset <dataset> --version <v>
```

`dataset`, `dataset_version`, `manifest_sha256`, `feature_family`, `extractor_spec` and `stage_dir` are required. `source_template` (see [Source template](#source-template)), `allow_missing` and `workers` (default 16) are optional; `cache_dir` (default `outputs/segdata-cache`, relative to `packages/segdata-etl`) is optional too. `extractor_spec` and `<stage>` must be absolute paths; `<stage>` for the reason given in [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool).

It refuses a dirty or unpushed git tree before any S3 call, and records the `kedro run` line in the set's manifest as its ETL provenance.

`<family>` names the feature family, a lowercase key segment. The vectors go under `features/<store>/<family>/` in `mermaid-ic-datasets`, and one family holds one extractor's vectors. `<spec.json>` is a JSON object with `class_path`, `crop_size`, `feature_dim` and `weights_sha256`. When the family already has `_extractor_spec.json`, those four values must match it, or the attach raises `ExtractorMismatch`. An image with no vector stops the attach unless you pass `allow_missing=true`; the value is a YAML boolean such as `true` or `false`; any other value is refused. On success it logs, at INFO and so under `kedro run`, `staged <family> of <dataset> <version> (set manifest sha256 <sha256>): N to copy, N adopted, N missing`.

### Source template

`source_template` is optional. The template is an `s3://bucket/key` URI with `{}` fields: `image_id`, `key`, `group` and the keys of the image's `attrs`, for example `s3://coral-reef-training/mermaid/{image_id}_featurevector`. It cannot contain a comma, because `--params` splits on commas. An image whose family file already exists adopts it, and its template is not resolved.

CoralNet has no template source. mermaid-classifier's `scripts/build_feature_set.py` writes CoralNet vectors straight into the family, so attach a CoralNet set without `source_template`: it adopts every image's family file. Without it, every image adopts its existing family file, and an image with none counts as missing: the attach stops, or leaves it out with `allow_missing=true`.

### Resume

A staged set is never staged again; to restage it, delete its folder, `<stage>/mermaid-ic-datasets/datasets/<dataset>/<v>/features/<family>/`, from the stage directory first.

## Dataset pool

The layout, the `ingest.json` models and the rules are in the [segdata-spec README](../segdata-spec/README.md#pool).

The flow:

1. The `pool_seed` pipeline stages the parts and the registry of a published or staged version. A `<dataset>_pool_ingest` pipeline (for `mermaid`, an external dataset or a Hugging Face dense dataset), or `coralnet_pool_ingest`, stages them from the source instead: [Ingest CoralNet into the pool](#ingest-coralnet-into-the-pool) for CoralNet, and [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool) for the other datasets.
2. `segdata promote --pool <family>` publishes them.
3. The `version_build` pipeline stages a version from the parts that a committed selection names.
4. `segdata promote --dataset` publishes that version.
5. The `verify_republish` pipeline compares its tables with the old version's.

### Seed the pool from a version

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=pool_seed \
  --params=dataset=<dataset>,dataset_version=<v>,manifest_sha256=<sha>,stage_dir=<stage>,selection_out=configs/datasets/<dataset>.yaml
cd ../..
```

`dataset`, `dataset_version`, `manifest_sha256`, `stage_dir` and `selection_out` are required. `<stage>` must be absolute, for the reason given in [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool). `family` is optional: without it, the family is taken from the version's image store `images/<family>/`. Give it when the image store is not of that form. `cache_dir` (default `outputs/segdata-cache`, relative to `packages/segdata-etl`) is optional.

It refuses a dirty or unpushed git tree, a family that holds a staged or published part whose source is not a seed, since a seed would hide those parts, and a version of the same dataset dated before the one the family's newest registry was seeded from (`PublishRefused`, comparing the dates of the version names): seed oldest first.

Every seed writes the `pinned` selection that rebuilds the seeded version with the `version_build` pipeline, to `selection_out`. The path is relative to the repository root, not to `packages/segdata-etl`.

### Promote pool parts

Publishing is irreversible, as for a version. Get explicit approval before you run `promote`.

```bash
uv run --package segdata-etl segdata promote --stage-dir <stage> --pool <family>
```

A unit published with its staged `ingest.json` bytes is skipped, so a rerun writes only what is left.

### Build a version from a selection

Run the pipeline from `packages/segdata-etl`, then promote from the repository root.

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=version_build \
  --params=selection=<selection.yaml>,stage_dir=<stage>
cd ../..
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset <dataset> --version <v>
```

`selection` is required. It is relative to the repository root, not to `packages/segdata-etl`, for example `configs/datasets/<dataset>.yaml`. `stage_dir` is required and must be absolute, for the reason given in [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool). `cache_dir` (default `outputs/segdata-cache`, relative to `packages/segdata-etl`) is optional.

`<v>` is the `version:` line it prints, and `<dataset>` is the selection's `dataset`.

It refuses a dirty or unpushed git tree, and a selection file, or a file it names, that git does not track. With a clean tree, a tracked file matches `HEAD`, so the selection and its files must be committed at `HEAD`.

The selection resolves against the bucket, so promote its parts and registry first. It prints the `version:` and `manifest_sha256:` lines.

The selection file is a `SelectionConfig` (`segdata_etl/pool/selection.py`).

- **`exclusions`** leaves out the group `s<source_id>` of each source of kind `rejected` or `content_error`. A source of kind `private`, `deleted` or `no_confirmed` keeps its latest ingest. A `pinned` selection that names an excluded group raises `ValueError`. Only a `coralnet` family selection may name `exclusions`; any other family raises `ValueError`.

If the registry was ingested with a new taxonomy pin, set the selection's `taxonomy` to it and commit before the `version_build` run; otherwise it raises `ValueError`.

### Compare a republished version

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=verify_republish \
  --params=dataset=<dataset>,\
old_version=<v>,old_manifest_sha256=<sha>,\
new_version=<v2>,new_manifest_sha256=<sha2>,\
stage_dir=<stage>,cache_dir=<cache>
```

Every param except `cache_dir` (default `outputs/segdata-cache`, relative to `packages/segdata-etl`) is required; a missing one fails the run with an error naming it.

It prints one line per table that either version holds, out of `images.parquet`, `points.parquet`, `labels.parquet` and `stats/label_counts.parquet`:

| Verdict | Meaning |
|---|---|
| `identical` | Same bytes. |
| `logically equal` | Same schema, and the same rows once both sides are sorted by the table's keys. |
| `differs (only_old=N only_new=M)` | `N` distinct rows are only in the old table and `M` only in the new one. Nulls compare equal. Tables of different schemas share no row. |

The run fails with `TablesDiffer`, a non-zero exit, when a table differs. It does not compare the manifests, so `stats.dropped` is not checked.

## Ingest an external dataset

The `<name>_raw_ingest` pipeline loads the raw release of an external dataset into S3. `<name>` is `catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals` or `benthos_yuval`. The code is in `segdata_etl/pipelines/raw_ingest/` and `segdata_etl/ingest/`. It writes the `external_validation_datasets/<name>/` prefix, which training does not read. The `<name>_pool_ingest` pipeline reads that prefix and stages the pool parts that a version resolves from; see [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool).

### Write order and safety

A run writes in this order:

1. Before it reads the raw data, the run checks that the parquet, `classes.json`, `colors.json` and `manifest.json` are not on S3. If one is there, the run stops with `FileExistsError`. Pass `--params=overwrite=true` to replace them.
2. The run reads the raw release. Catlin Seaview and Moorea drop each image that does not decode, and the manifest counts them as `damaged_images`. Pacific stops with `RuntimeError` if any image does not decode. Benthos decodes its two mosaics and writes the tiles to `workdir`.
3. The run uploads the images. An image whose key is already on S3 is skipped, whatever its content. Pass `--params=skip_existing=false` to upload every image again. `overwrite` does not change how images are uploaded, except for the Benthos `labels/` tiles: with `overwrite=true`, Benthos uploads them again even if their keys exist. Label pixel values are the IDs in `classes.json`, so a rewritten `classes.json` must not keep old masks.
4. The run writes the parquet, then `classes.json`, then `colors.json`, then `manifest.json`.

`manifest.json` is written last, so a prefix without it holds an incomplete run. If a run stops before step 4, run it again: the images already on S3 are skipped. If it stops during step 4, run it again with `overwrite=true`.

There is no dry run.

### Run an ingest

Run from `packages/segdata-etl`. `uv run --package segdata-etl` installs the package and its dependencies on first use. S3 access uses the default boto3 credential chain.

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=<name>_raw_ingest --params=data_dir=<abs raw tree>
cd ../..
```

It needs write access to the ingest bucket, `dev-datamermaid-sm-sources`. The bucket and prefix come from the catalog (`conf/base/catalog.yml`) and have no params; the pool ingest reads only `external_validation_datasets/<name>/` in that bucket. For a value the shell could mangle, quote the whole option: `--params="data_dir=<abs raw tree>"`. The run worked when `manifest.json` exists under the prefix.

| Param | Default | Effect |
|---|---|---|
| `data_dir` | none, required | The raw tree, as an absolute path. |
| `overwrite` | `false` | A YAML bool. Replaces an existing release. Without it, a run whose release files exist refuses before it reads the raw tree. |
| `skip_existing` | `true` | A YAML bool. Skips images already stored. |
| `workers` | `16` | Worker count. |
| `workdir` | `outputs/external-datasets/benthos_yuval` | `benthos_yuval` only: where the tiles are written. |

The raw files to download and their layout are in [External datasets](#external-datasets).

## External datasets

The source, citation, licence and rebuild steps of each dataset that training reads. [Stage and publish a dataset](#stage-and-publish-a-dataset) stages the published version.

Run the raw ingest again only when the prefix is lost or the source publishes a new release.

### Catlin Seaview

Point-annotated photo-quadrats from nine reef regions.

**Source:** Seaview Survey Photo-quadrat and Image Classification Dataset (González-Rivero et al., 2019), at [data.qld.edu.au/public/Q1281](http://data.qld.edu.au/public/Q1281/).
**Licence:** CC BY-NC-SA 4.0. See the UQ eSpace record UQ:734799 (doi:10.14264/uql.2019.930).

| Region code | Place | Images | Annotations | Label classes present | Damaged JPG files |
|---|---|---|---|---|---|
| ATL | Atlantic | 1407 | 92900 | 67 | 0 |
| IND_CHA | Indian Ocean, Chagos Archipelago | 686 | 52450 | 42 | 0 |
| IND_MDV | Indian Ocean, Maldives | 1612 | 144100 | 38 | 0 |
| PAC_AUS | Pacific Ocean, Australia | 2657 | 186420 | 29 | 0 |
| PAC_IDN_PHL | Pacific Ocean, Indonesia and Philippines | 1608 | 118600 | 67 | 30 |
| PAC_SLB | Pacific Ocean, Solomon Islands | 732 | 59200 | 55 | 0 |
| PAC_TLS | Pacific Ocean, Timor-Leste | 864 | 71600 | 59 | 0 |
| PAC_TWN | Pacific Ocean, Taiwan | 638 | 50000 | 54 | 0 |
| PAC_USA | Pacific Ocean, USA (Hawaii) | 1153 | 83100 | 39 | 0 |
| **Total** | | **11357** | **858370** | **194** | **30** |

The release has 11,387 images. The per-region image counts sum to 11,357.

**Rebuild:**

The run does not download. Download `http://data.qld.edu.au/public/Q1281/tabular-data.zip` and, for each region in the table, `http://data.qld.edu.au/public/Q1281/annotated-images/<region>.zip`. Unzip them into one directory with these commands, once for `tabular-data.zip` and once for each of the nine region zips (`ATL`, `IND_CHA`, `IND_MDV`, `PAC_AUS`, `PAC_IDN_PHL`, `PAC_SLB`, `PAC_TLS`, `PAC_TWN`, `PAC_USA`):

```bash
unzip -q tabular-data.zip -d <abs raw tree>
unzip -q <region>.zip -d <abs raw tree>
```

The layout is:

```text
<data-dir>/tabular-data/annotations_<region>.csv
<data-dir>/<region>/<quadrat_id>.jpg
```

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=catlin_seaview_raw_ingest --params=data_dir=<abs raw tree>
cd ../..
```

Pass that directory as `data_dir`. The run refuses when a region that has annotations has no `<id>.jpg` directly under `data_dir/<region>/`, which catches a missing directory or a zip unzipped one level too deep.

To check the result, read `manifest.json` under the prefix: `images_uploaded` is 11357 and `dropped.damaged_images` is 30, as in the region table.

### Moorea Labeled Corals

Point-annotated photo-quadrats from the Moorea Coral Reef LTER, 2008 to 2010.

**Source:** Beijbom O., Edmunds P.J., Kline D.I., Mitchell G.B., Kriegman D., "Automated Annotation of Coral Reef Survey Images", IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2012. The data is the EDI package [knb-lter-mcr.5006](https://portal.edirepository.org/nis/mapbrowse?scope=knb-lter-mcr&identifier=5006), a subset of the MCR LTER packaged for computer vision research. It has 2055 images from three habitats, with random point annotations (row, col, label). Nine labels account for 96% of the points: Crustose Coralline Algae (CCA), Turf algae, Macroalgae, Sand, Acropora, Pavona, Montipora, Pocillopora and Porites. Less abundant genera are also present.
**Licence:** CC BY 4.0, as stated by the EDI data package.

| Year | Images | Annotations (9 classes) | Annotations (20 classes) | Label classes present | Damaged or missing images |
|---|---|---|---|---|---|
| 2008 | 671 | 131260 | 133045 | 26 | 0 |
| 2009 | 695 | 132112 | 133072 | 21 | 0 |
| 2010 | 689 | 113256 | 120324 | 26 | 53 |
| **Total** | **2055** | **376628** | **386441** | **29** | **53** |

**Rebuild:** the EDI package needs a login, so download it by hand from the source link. Unzip it so that the layout is:

```text
<data-dir>/<year>/<image>.<jpg|jpeg|png|tif|tiff>
<data-dir>/<year>/<image>.<ext>.txt      # one "row;col;label" line per point
```

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=moorea_labeled_corals_raw_ingest --params=data_dir=<abs raw tree>
cd ../..
```

Pass the directory as `data_dir`.

### Pacific Labeled Corals

Point-annotated photo-quadrats from three Pacific reef sites, with up to seven annotators for each point.

**Source:** Beijbom, O., Edmunds, P. J., Roelfsema, C., Smith, J., Kline, D. I., Neal, B. P., Dunlap, M. J., Moriarty, V., Fan, T.-Y., Tan, C.-J., Chan, S., Treibitz, T., Gamst, A., Mitchell, B. G., Kriegman, D. (2015). Towards Automated Annotation of Benthic Survey Images: Variability of Human Experts and Operational Modes of Automation. PLOS ONE 10(7): e0130312. [doi:10.1371/journal.pone.0130312](https://doi.org/10.1371/journal.pone.0130312). The data is on Dryad at [doi:10.5061/dryad.m5pr3](https://datadryad.org/dataset/doi:10.5061/dryad.m5pr3). It has four sites that share one 20-class label set. The `moorea` site is not loaded, because the same images are in [Moorea Labeled Corals](#moorea-labeled-corals).
**Licence:** CC0 1.0 (Dryad).

| Site | Images | Annotations (points) | Label classes present |
|---|---|---|---|
| `heron_reef` | 2,797 | 64,328 | 5 |
| `line_islands` | 732 | 55,200 | 20 |
| `nanwan_bay` | 890 | 36,260 | 20 |
| **Total** | 4,419 | 155,788 | 20 |

Heron Reef has 5 classes because, in Beijbom et al.: *"Corals were not resolved to genus level in the original Heron Reef label-set and all `Archived` coral annotations were therefore mapped to the generic 'other scleractinians' label for this location."*

Each site has two subsets:

- `reference`: the survey images, with one label for each point, `archived`, from the original ecological survey.
- `evaluation`: 200 images for each site, 10 points for each image. Each point has seven labels: `archived`, `host` (the same local expert, annotating again for the study), and `visitor1` to `visitor5` (five visiting experts).

All images in the Dryad release decode.

**Rebuild:** Dryad has no stable download API, so download the package by hand from the source link. Unzip it so that the layout is:

```text
<data-dir>/<site>/labelmap.txt                    # labelid,name
<data-dir>/<site>/<subset>/imagemap.txt           # imageid,imagefile (the second column is named `image` in some files)
<data-dir>/<site>/<subset>/annotations.txt        # imageid,row,col,archived[,host,visitor1..visitor5]
<data-dir>/<site>/<subset>/imgs/<file>.JPG
```

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=pacific_labeled_corals_raw_ingest --params=data_dir=<abs raw tree>
cd ../..
```

Pass the directory as `data_dir`.

### Benthos

Dense label masks over two reef photomosaics, cut into tiles.

**Source:** Yuval, M., Alonso, I., Eyal, G., Tchernov, D., Loya, Y., Murillo, A. C., Treibitz, T. (2021). Repeatable Semantic Reef-Mapping through Photogrammetry and Label-Augmentation. Remote Sensing 13(4): 659. [doi:10.3390/rs13040659](https://doi.org/10.3390/rs13040659). The data is on Dryad at [doi:10.5061/dryad.8cz8w9gm3](https://datadryad.org/dataset/doi:10.5061/dryad.8cz8w9gm3). Cite the data as: Yuval, M., Alonso, I., Murillo, A. C., Treibitz, T. (2021). Repeatable semantic reef-mapping through photogrammetry and label-augmentation. Dryad. doi:10.5061/dryad.8cz8w9gm3. It has fully labelled photomosaics of three sites, over eight classes (`Algae`, `Calcareous Algae`, `Coral`, `Other`, `Rock`, `Sand`, `Soft Coral`, `Sponge`). Pixels outside the labelled area are `unlabeled`.
**Licence:** CC0 1.0 (Dryad).

| Site | Region | Depth (m) | Mosaic size (px) | Loaded |
|---|---|---|---|---|
| `RS24` | IUI Eilat reef, Gulf of Aqaba, Red Sea | 24–28 | 11070x11786 | Yes |
| `CR_DoubleWreck` | Double-Wreck reef, St. Eustatius, Caribbean | 20 | 24192x3982 | Yes |
| `MD_spartan` | Spartan Reef, offshore Haifa, Mediterranean | 20 | — | No |

`MD_spartan` is excluded because it is a rocky Mediterranean site with no scleractinian coral community.

**Rebuild:** the Dryad download needs a login, so download these six files by hand from the source link into one directory:

| File | Content |
|---|---|
| `RS24.png` | RGB mosaic of `RS24`. |
| `ManualRS24.png` | Label mask of `RS24`. |
| `CR_DoubleWreck.png` | RGB mosaic of `CR_DoubleWreck`. |
| `ManualDW.png` | Label mask of `CR_DoubleWreck`. |
| `dictionary_labels.txt` | `{class_name: mask_value}` for `ManualRS24.png`. |
| `dictionary_labelsDW.txt` | `{class_name: mask_value}` for `ManualDW.png`. |

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=benthos_yuval_raw_ingest --params=data_dir=<abs raw tree>
cd ../..
```

Pass the directory as `data_dir`. The run writes the tiles to `workdir` (default `outputs/external-datasets/benthos_yuval`) before it uploads them.

### Coralscapes V2

Dense label masks over 95 classes for video frames of Red Sea reefs.

**Source:** CoralscapesV2: Panoptic and Fine-Grained Visual Scene Understanding in Coral Reefs (ECCV 2026 Workshop on Marine Vision), [arXiv:2609.12826](https://arxiv.org/abs/2609.12826). It extends [Coralscapes](https://huggingface.co/datasets/EPFL-ECEO/coralscapes) from 39 to 95 classes. Each of the 95 classes maps onto one of the 39 Coralscapes classes. The ingest reads the `instances` configuration of the Hugging Face dataset [`josauder/coralscapesV2`](https://huggingface.co/datasets/josauder/coralscapesV2) at a pinned revision. The dataset card gives 2433 frames at 1024x2048 px from 41 dive sites.
**Licence:** Apache 2.0, as stated on the Hugging Face dataset card.

| Split | Images | Dive sites |
|---|---|---|
| `train` | 1790 | 34 |
| `validation` | 170 | 3 |
| `test` | 473 | 5 |

**Rebuild:** there is no raw ingest. The `coralscapes_v2_pool_ingest` pipeline reads the Hugging Face dataset. See [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool).

### UCSD Mosaics

Dense label masks over 34 classes, in 512x512 patches cut from reef mosaics of 16 dive sites in Palau and the Northern Line Islands.

**Source:** the data has three layers of processing. Cite all three works:

1. Edwards et al. 2017 released the large-area mosaics as a supplementary PDF ([MOESM5](https://static-content.springer.com/esm/art%3A10.1007%2Fs00338-017-1624-3/MediaObjects/338_2017_1624_MOESM5_ESM.pdf)). The masks in that PDF are JPEG-compressed and some legend colors are shared, so the labels cannot be recovered from it.
2. Alonso et al. 2019 (CoralSeg) made pixel-accurate masks for the same mosaics and cut them into 512x512 patches. They published the train and test patches. The validation patches are not available, so the patches do not cover the full mosaics.
3. Raine et al. 2024 removed corrupted pixels from the top rows of the Alonso masks. This variant, GT-Clean, is the one in the mirror.

```bibtex
@article{edwards2017largearea,
  title   = {Large-area imaging reveals biologically driven non-random spatial patterns of corals at a remote reef},
  author  = {Edwards, Clinton B. and others},
  journal = {Coral Reefs},
  volume  = {36},
  year    = {2017}
}

@article{alonso2019coralseg,
  title   = {CoralSeg: Learning coral segmentation from sparse annotations},
  author  = {Alonso, I{\~n}igo and Yuval, Matan and Eyal, Gal and Treibitz, Tali and Murillo, Ana C.},
  journal = {Journal of Field Robotics},
  volume  = {36},
  year    = {2019}
}

@inproceedings{raine2024human,
  title     = {Human-in-the-loop segmentation of multi-species coral imagery},
  author    = {Raine, Scarlett and Marchant, Ross and Kusy, Brano and Maire, Frederic and Sunderhauf, Niko and Fischer, Tobias},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {2723--2732},
  year      = {2024}
}
```

**Licence:** CC BY-NC 4.0, under UC San Diego Library's copyright terms. Use of the data, directly or through the mirror, carries the same terms and the obligation to cite the three works above.

| Site | Hugging Face split | Patches | Train | Test |
|---|---|---|---|---|
| FR3 | `fr3` | 220 | 184 | 36 |
| FR5 | `fr5` | 262 | 225 | 37 |
| FR7 | `fr7` | 415 | 353 | 62 |
| FR9 | `fr9` | 310 | 258 | 52 |
| PAL132 | `pal132` | 323 | 274 | 49 |
| PAL239 | `pal239` | 292 | 244 | 48 |
| PAL36 | `pal36` | 259 | 221 | 38 |
| PAL69 | `pal69` | 304 | 269 | 35 |
| PALStrawn | `palstrawn` | 477 | 413 | 64 |
| PALWave13 | `palwave13` | 314 | 272 | 42 |
| PALWave14 | `palwave14` | 318 | 275 | 43 |
| PALWave37 | `palwave37` | 297 | 251 | 46 |
| PALWave38 | `palwave38` | 242 | 198 | 44 |
| PALWave39 | `palwave39` | 254 | 217 | 37 |
| PALWave4 | `palwave4` | 145 | 126 | 19 |
| PALWave40 | `palwave40` | 238 | 194 | 44 |
| **Total** | | **4670** | **3974** | **696** |

The ingest reads the Hugging Face dataset [`josauder/UCSD-mosaics-mirror`](https://huggingface.co/datasets/josauder/UCSD-mosaics-mirror) at a pinned revision. It has one split for each dive site, named by the lowercased site ID. The columns are `image` (RGB, 512x512), `label` (single channel, 512x512, values 0 to 34), `filename`, `site` and `original_split` (`train` or `test` in GT-Clean). `classes.json` at the top of the repo lists the 34 classes with `id`, `raw_legend_id`, `name`, `description` and `color_rgb`. Label value 0 is the ignore label. It includes the `Unidentified` row of the source legend (raw mosaic ID 34).

**Rebuild:** there is no raw ingest. The `ucsd_mosaics_pool_ingest` pipeline reads the Hugging Face dataset. See [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool). The mirror was uploaded by hand. The data and the processing are the GT-Clean release, unchanged. No script in this repository builds or uploads it.

### CoralNet sources

Point-annotated images from the public sources on [CoralNet](https://coralnet.ucsd.edu/), an online repository of coral reef images with expert point annotations. A source groups the images of one project, survey, site or contributor.

**Rebuild:** [`coralnet-scraper`](../coralnet-scraper/README.md) downloads the sources to S3. The [CoralNet](#coralnet) and [CoralNet dataset versions](#coralnet-dataset-versions) sections of this README build and stage them. The order of the steps is in the [CoralNet data runbook](../../docs/runbooks/coralnet-data.md).

### MERMAID

Point-annotated images confirmed by users of the [MERMAID platform](https://datamermaid.org/). Users upload images and confirm annotations, so the dataset grows over time. Each image has 25 points on a 5x5 grid. The labels are MERMAID benthic attributes, the target label space of the project.

**Source:** the bucket `coral-reef-training` holds `mermaid/mermaid_confirmed_annotations.parquet` (columns include `image_id`, `row`, `col`, `benthic_attribute_name`, `updated_on`, `region_id` and `region_name`) and `mermaid/<image_id>.png`, or `mermaid/<image_id>.jpg` when no `.png` exists. Some `.png` objects hold JPEG data. A check on 2026-07-24 found 14,258 JPEG and 2,423 PNG objects among the 16,681 that the parquet references. The parquet changes in place, so `annotation_date_cutoff` freezes a part: it keeps only annotations with `updated_on` on or before that date, in UTC.

**Rebuild:** this repository does not write the parquet or the images. The MERMAID platform exports them. To stage a version of newer annotations, see [Update the MERMAID data](../../docs/runbooks/training-datasets.md#update-the-mermaid-data).

## Taxonomy snapshot

`segdata taxonomy` stages the MERMAID benthic hierarchy, from `/v1/benthicattributes/` and the growth forms in `/v1/choices/`, as `taxonomy/mermaid-benthic/<version>/` under `<stage>/mermaid-ic-datasets/`. The command prints the version and its manifest sha256, which are the taxonomy pin for every pool ingest except `coralnet`, for the `split_build` pipeline, and for the `taxonomy` key of a selection.

Run it from a clean, pushed checkout. It needs network access to `api.datamermaid.org` and S3 read access to `mermaid-ic-datasets`, where it checks that the version name is free. `<version>` in the promote command is the `version:` it prints.

```bash
uv run --package segdata-etl segdata taxonomy --stage-dir <stage>
uv run --package segdata-etl segdata promote --stage-dir <stage> --taxonomy mermaid-benthic --version <version>
```

Publishing is irreversible: get approval first, as for [Promote a version](#promote-a-version).

A taxonomy pin that is only staged or cached is refused by every pool ingest except `coralnet`, by the `version_build` pipeline of a `mapped` selection, by the `split_build` pipeline, and by `promote` of a dataset version that pins it.

## Tests

```bash
uv run --package segdata-etl --group tests pytest packages/segdata-etl/tests
```

Pass one directory to run one suite.

`pytest-socket` blocks every host except localhost.
