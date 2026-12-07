# segdata-etl

Publishes the datasets that segmentation training reads, as the versioned datasets and taxonomy that `segdata_spec` defines in `mermaid-ic-datasets`.

See [Add a dataset](../../docs/runbooks/training-datasets.md#add-a-dataset).

| Command | Does |
|---|---|
| `segdata build coralnet <stage>` | Builds the CoralNet annotations and images tables from a scrape (see [CoralNet](#coralnet)). |
| `segdata ingest <name>` | Loads a raw external release into the `external_validation_datasets/<name>/` prefix. It is not `segdata pool ingest` (see [Ingest an external dataset](#ingest-an-external-dataset)). |
| `segdata pool ingest <dataset>` | Stages one pool part per group and the label registry of `mermaid`, an ingested external dataset or a Hugging Face dense dataset. It is not `segdata ingest` (see [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool)). |
| `segdata promote` | Uploads a staged dataset or taxonomy version to `mermaid-ic-datasets` (see [Promote a version](#promote-a-version)). |
| `segdata promote --pool <family>` | Uploads a family's staged pool parts and label registries (see [Promote pool parts](#promote-pool-parts)). |
| `segdata pool ingest coralnet` | Stages one pool part per changed CoralNet source of a build run, and the label registry (see [Ingest CoralNet into the pool](#ingest-coralnet-into-the-pool)). |
| `segdata pool snapshot-mappings coralnet` | Writes the live MERMAID LabelMapping API's CoralNet rows as a snapshot JSON (see [Write the curated selection](#write-the-curated-selection)). |
| `segdata pool seed` | Splits a dataset version into per-group pool parts and a label registry (see [Seed the pool from a version](#seed-the-pool-from-a-version)). |
| `segdata version build` | Stages a schema version 3 version resolved from pool parts by a committed selection (see [Build a version from a selection](#build-a-version-from-a-selection)). |
| `segdata pool verify-republish` | Compares an old version's tables with its republished version (see [Compare a republished version](#compare-a-republished-version)). |
| `segdata features attach` | Stages existing feature vectors as a feature set of a published version, for `segdata promote` (see [Attach a feature set](#attach-a-feature-set)). |
| `segdata taxonomy` | Stages the MERMAID benthic taxonomy as a version (see [Taxonomy snapshot](#taxonomy-snapshot)). |
| `segdata split build`, `segdata split leakage` | Builds and checks the CoralNet split (see [CoralNet split](#coralnet-split)). |

## Scope

**Does not own:** downloading CoralNet. That is [`coralnet-scraper`](../coralnet-scraper/README.md). Nor the MERMAID parquet or the Hugging Face datasets, except as the sources of the `mermaid`, `coralscapes_v2` and `ucsd_mosaics` pool ingests.
A root `uv sync` does not install the package.

```bash
uv run --package segdata-etl segdata <command> ...
```

## CoralNet

**End to end:** to recreate or update the CoralNet data, scrape through training, follow the [CoralNet data runbook](../../docs/runbooks/coralnet-data.md).

### Outputs

Files are written locally to `outputs/coralnet-dataset/<version>/` (change the base with `--output-dir`):

| File | Written by |
|---|---|
| `coralnet_annotations_<version>.parquet` | `build-annotations` |
| `coralnet_id2name_<version>.json` | `build-annotations` |
| `coralnet_images_<version>.parquet` | `build-images` |

### Run

Run from the repository root.

```bash
uv run --package segdata-etl segdata build coralnet <stage>
```

Run the stages in this order, or run `all` to do both in one invocation with one version tag:

| Stage | Reads | Flags in addition to the common ones |
|---|---|---|
| `build-annotations` | The source CSVs on S3 | `--source-ids 1,2,3`: the sources to read. Default: every `s<id>/` folder under the prefix. |
| `build-images` | The annotations parquet, and the image headers on S3 | `--annotations <path>` (required) |
| `all` | As above | `--source-ids` |

Common flags, on every stage:

| Flag | Default | Effect |
|---|---|---|
| `--version-tag` | `YYYYMMDD_<sha>` | Run version tag. It names the run only. |
| `--overwrite` | off | Let an upload replace an existing key under `etl-outputs/coralnet/<version>/`. Without it, an upload to an existing key raises `RuntimeError`. A `pool ingest coralnet` that reads this run then reads different data. |
| `--upload-to-s3` | off | Upload each output file to `etl-outputs/coralnet/<version>/`. |

Each invocation computes its own default version tag. If you run the stages one at a time, pass the same `--version-tag` to each so the outputs share one run directory.

### Check a build for completeness

The exclusion kinds and their checks are in `src/segdata_etl/datasets/coralnet/annotations.py`.

A source folder without a marker is excluded as `not_complete`. To mark such sources, run `coralnet-scrape verify-existing`; see the scraper's [Run](../coralnet-scraper/README.md#run).

#### Known exclusions

`src/segdata_etl/datasets/coralnet/data/known_exclusions.csv` lists them, one row per source: `source_id`, `kind` and `reason`, sorted by `source_id`. `kind` is one of `private`, `deleted`, `no_confirmed`, `content_error` or `rejected`.

`rejected` keeps a complete source out of the build until someone checks its data. Put the issue that tracks the check in the reason. To let the source back in, delete its row.

At the end, `build-annotations` logs two summaries.

- At INFO level, the excluded sources that the file lists.
- At ERROR level, the excluded sources that it does not list. Rows ready to paste follow, as `<source_id>,<kind>,<exclusion kind>`. Replace `<kind>` with the CoralNet reason, and the exclusion kind with a reason, before you add a row.

A listed source that the build included is logged at WARNING as a stale entry. Remove its row.

Exit codes:

| Stage | Exit code 1 when |
|---|---|
| `build-annotations` | A source that `known_exclusions.csv` does not list is excluded, or no annotation rows are built. |
| `build-images` | Any image has no dimensions, except a `not_found` image that the pool holds or that its marker lists as skipped. |
| `all` | Any step returns 1. Every step runs. |

The output files are written before the exit code is set, so a run with exit code 1 still leaves its outputs.

#### Environment variables

Nothing loads `.env` for you: neither the package nor `uv run`. Copy the variables from `.env.example` into `.env`, then export them in your shell before the command:

```bash
set -a; source .env; set +a
```

S3 access uses the default boto3 credential chain, for example `AWS_PROFILE`.

### Known gaps

Duplicate images (the same photo in several sources) are removed only for the sources that `image_blacklist.parquet` lists. A source that is not in that file keeps its duplicates. Tracked in issue #231.

## CoralNet dataset versions

CoralNet reaches training in two steps: `segdata pool ingest coralnet` stages a build run as parts of the `coralnet` [dataset pool](#dataset-pool) family, and `segdata version build` stages the `coralnet-raw` and `coralnet` dataset versions from those parts. `segdata promote` publishes each. For the order to run them in, see [Publish CoralNet dataset versions](../../docs/runbooks/coralnet-data.md#publish-coralnet-dataset-versions).

### Stage directory, version name and publish guard

These rules apply to every `pool ingest`, `version build` and `segdata taxonomy --stage-dir`.

**Stage.** `--stage-dir` is a local directory. No stage command writes to S3.
**Publish guard.** `segdata_spec.git.publishable_repo` raises `PublishRefused` when tracked files have uncommitted changes, when no remote branch contains HEAD, or when the repository root has no `uv.lock`. The repository root is the nearest directory at or above the package that holds `.git` and `uv.lock`, so run the commands from a git checkout.
**Pin.** On success `version build` and `taxonomy` print `version: <version>` and `manifest_sha256: <sha256>`. These two values are the pin that the next command takes. `segdata promote` publishes the staged version under the same name, so the pin of a staged version is the pin of the published one.

### Ingest CoralNet into the pool

```bash
uv run --package segdata-etl segdata pool ingest coralnet --stage-dir <stage> --build-run <run>
```

| Flag | Default | Effect |
|---|---|---|
| `--build-run` | `20260623_nogit` | Build run under `etl-outputs/coralnet/` to ingest. |

The command reads `coralnet_annotations_<run>.parquet`, `coralnet_images_<run>.parquet` and `coralnet_id2name_<run>.json` from `etl-outputs/coralnet/<run>/` in `MERMAID_CORALNET_BUCKET`, which is required: the command raises `ValueError` when it is unset. It reads each source's `image_list.csv` and lists its `images/` folder under `MERMAID_CORALNET_PREFIX`. See [Environment variables](#environment-variables).

A part is staged only when its tables or image store differ from the group's newest part, staged or published. A source whose tables equal it logs `part <ingest_id> unchanged`. A source left with no image or no point stages no new part: the command logs its drop counts, goes on with the other sources, and exits 1.

Run a full corpus on an EC2 host in `us-east-1`. The full reads dominate the run time and the transfer.

Publish the parts and the registry with `segdata promote --stage-dir <stage> --pool coralnet`; see [Promote pool parts](#promote-pool-parts).

#### Resume an ingest

The probe results are checkpointed per source in `<stage>/checkpoints/coralnet-<build-run>-<sha7>/s<source-id>.parquet`, where `<sha7>` is the first 7 characters of the HEAD commit. A rerun of the same command with the same `--stage-dir` and commit probes only the images that the checkpoint lacks.

#### Delete scrape originals

To delete originals safely:

1. Ingest the build run and publish the parts with `promote --pool coralnet`.
2. Delete only the originals whose `image_id` the group's latest published part holds.

A part staged before the deletion still plans copies from the scrape. Promote it before you delete, or ingest again after.

### Build CoralNet versions

The command, its flags, the selection keys and the exclusion rules are in [Build a version from a selection](#build-a-version-from-a-selection).

`coralnet-raw.yaml` takes the `latest` policy and the `exclusions` file `packages/segdata-etl/src/segdata_etl/datasets/coralnet/data/known_exclusions.csv`. Give the curated selection the same policy and exclusions, and build both from the same published pool state: `segdata split build` requires the curated and raw versions to list the same ingests.

```bash
uv run --package segdata-etl segdata version build --selection configs/datasets/coralnet-raw.yaml --stage-dir <stage>
```

#### Write the curated selection

The curated selection names its curation inputs and a label-mapping snapshot, both committed, and a published taxonomy:

1. Publish a `mermaid-benthic` taxonomy version; see [Taxonomy snapshot](#taxonomy-snapshot).
2. Write a snapshot of the live MERMAID LabelMapping API (`/v1/classification/labelmappings/?provider=CoralNet` on `api.datamermaid.org`) to `configs/datasets/coralnet/label_mappings_<YYYYMMDD>.json`, where `<YYYYMMDD>` is the UTC date of the fetch. The command does not create the folder:

   ```bash
   mkdir -p configs/datasets/coralnet
   uv run --package segdata-etl segdata pool snapshot-mappings coralnet --out configs/datasets/coralnet/label_mappings_<YYYYMMDD>.json
   ```

   The file holds `fetched_at`, `sha256` (a digest of the records) and `records` by CoralNet label id. An unreachable API or an HTTP error stops the command before it writes the file.
3. Compute the sha256 of the snapshot file's bytes, for example with `shasum -a 256 configs/datasets/coralnet/label_mappings_<YYYYMMDD>.json`.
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

5. Commit the snapshot and the selection, and push.

## CoralNet split

The committed result is `configs/splits/coralnet.csv` with its provenance in `configs/splits/coralnet.meta.yaml`. The committed `coralnet.meta.yaml` records the provenance of the committed split (whitelists, builder commit, manual overrides), not the `pins` and `inputs` layout that `build` writes. The file format and coverage check are in [segdata-spec](../segdata-spec/README.md#splits).

### Build a split

Run `segdata split build --help` for the defaults.

`build` refuses a tree where tracked files differ from `HEAD` before it writes anything, and needs no push. Point `--out-dir` at a scratch directory, not `configs/splits/`, then copy the reviewed output in by hand.

```bash
uv run --package segdata-etl segdata split build \
  --version <v> --manifest-sha256 <sha> \
  --raw-version <v> --raw-manifest-sha256 <sha> \
  --taxonomy-version <v> --taxonomy-manifest-sha256 <sha> \
  --cache-dir <cache> \
  --near-dup-labels <labels.csv> --metadata <metadata.csv> \
  --test-sources <test.txt> --exclude-sources <exclude.txt> \
  --training-config <training.yaml> \
  --out-dir <scratch-dir>
```

### Check a split for leakage

The check reports:
images of val that also appear in train, and images of test that also appear in train or val, per group;
pairs of groups in different splits that share an image;
`split_group` values that span more than one split. Blank values are skipped.

The command prints the report. With `--out-dir` it also writes `leakage_per_source.csv`, `leakage_pairs.csv` and `leakage_split_groups.csv`. It exits 1 if any of the three findings is non-empty, and 0 otherwise.

```bash
uv run --package segdata-etl segdata split leakage \
  --split-file configs/splits/coralnet.csv \
  --version <v> --manifest-sha256 <sha> \
  --cache-dir <cache> --out-dir <report-dir>
```

## Stage and publish a dataset

The [Dataset pool](#dataset-pool) section gives the flow and the rules every ingest follows. CoralNet has its own ingest: [Ingest CoralNet into the pool](#ingest-coralnet-into-the-pool).

### Ingest a dataset into the pool

`<dataset>` is `mermaid`, `catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals`, `benthos_yuval`, `coralscapes_v2` or `ucsd_mosaics`. The pool family is the dataset name.

`segdata pool ingest` and `segdata ingest` are different commands. `segdata ingest <name>` loads a raw release into `s3://<bucket>/external_validation_datasets/<name>/` (see [Ingest an external dataset](#ingest-an-external-dataset)). `segdata pool ingest <name>` reads that prefix and stages pool parts under `--stage-dir`. The Hugging Face datasets and MERMAID have no `segdata ingest` step.

Run from the repository root. S3 access uses the default boto3 credential chain. Each ingest refuses a dirty or unpushed git tree before any S3 call, and writes nothing to S3.

```bash
uv run --package segdata-etl segdata pool ingest <dataset> --stage-dir <stage> ...
uv run --package segdata-etl segdata promote --stage-dir <stage> --pool <dataset>
```

Run `segdata pool ingest <dataset> --help` for each dataset's flags.

Each ingest exits 0 when every group's part is staged or reused, and 1 when a group lost every image.

#### MERMAID ingest

The ingest needs the pinned `mermaid-benthic` taxonomy, and refuses a pin that is not published in `mermaid-ic-datasets` (`PublishRefused`), even when `--cache-dir` already holds it.

#### MERMAID feature set

The vectors are the pyspacer feature vectors that the MERMAID platform keeps beside each image, `s3://coral-reef-training/mermaid/<image_id>_featurevector`. Pass that path as the source template:

```bash
uv run --package segdata-etl segdata features attach mermaid \
  --version <v> --manifest-sha256 <sha> \
  --family <family> \
  --source-template 's3://coral-reef-training/mermaid/{image_id}_featurevector' \
  --extractor-spec <spec.json> --stage-dir <stage>
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset mermaid --version <v>
```

The flags, the extractor spec and the checks are in [Attach a feature set](#attach-a-feature-set).

#### Make a version

`version build` reads a selection YAML that you commit, for example at `configs/datasets/<dataset>.yaml`, and stages the version that the published parts resolve to. For these datasets the selection has `label_mode: identity` and `family` equal to the dataset name. Its `kind` is `points` for `mermaid`, `catlin_seaview`, `moorea_labeled_corals` and `pacific_labeled_corals`, and `dense` for `benthos_yuval`, `coralscapes_v2` and `ucsd_mosaics`. For a dataset whose registry records a taxonomy pin, the selection's `taxonomy` must equal that pin. The keys are in [Build a version from a selection](#build-a-version-from-a-selection).

```bash
uv run --package segdata-etl segdata version build --selection <selection.yaml> --stage-dir <stage>
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset <dataset> --version <v>
```

`version build` prints the `version` and `manifest_sha256` of the staged version, which are its pin. Publish the parts and the registry with `promote --pool` before you run `version build`: the selection resolves against the bucket.

### Promote a version

Publishing is irreversible. `mermaid-ic-datasets` denies overwrite and delete, so a promoted version stays as it is. Get explicit approval before you run `promote`.

```bash
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset <dataset> --version <version>
```

If `promote` stops, run it again: it continues from the objects already written. When every staged unit is already published, `promote` refuses the version as already published.

## Attach a feature set

`segdata features attach` stages feature vectors that already exist as a feature set of a published dataset version. Use it for a published version that has no feature set for the family, such as a `mermaid` version.

```bash
uv run --package segdata-etl segdata features attach <dataset> \
  --version <v> --manifest-sha256 <sha> \
  --family <family> --source-template <s3://bucket/key-template> \
  --extractor-spec <spec.json> --stage-dir <stage>
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset <dataset> --version <v>
```

It refuses a dirty or unpushed git tree before any S3 call, and records the command line in the set's manifest as its ETL provenance.

Run `segdata features attach --help` for the flags.

### Source template

CoralNet has no template source. mermaid-classifier's `scripts/build_feature_set.py` writes CoralNet vectors straight into the family, so a CoralNet attach adopts every image's family file and never resolves the template. An image whose family file lacks points has no source at its point-hashed key: the attach stops, or leaves the image out with `--allow-missing`.

### Resume

A staged set is never staged again; to restage it, delete its folder from the stage directory first.

## Dataset pool

The layout, the `ingest.json` models and the rules are in the [segdata-spec README](../segdata-spec/README.md#pool).

The flow:

1. `segdata pool seed` stages the parts and the registry of a published or staged version. `segdata pool ingest <dataset>` stages them from the source instead: [Ingest CoralNet into the pool](#ingest-coralnet-into-the-pool) for CoralNet, and [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool) for the other datasets.
2. `segdata promote --pool <family>` publishes them.
3. `segdata version build` stages a version from the parts that a committed selection names.
4. `segdata promote --dataset` publishes that version.
5. `segdata pool verify-republish` compares its tables with the old version's.

### Seed the pool from a version

```bash
uv run --package segdata-etl segdata pool seed --dataset <dataset> \
  --version <v> --manifest-sha256 <sha> --stage-dir <stage> --selection-out <selection.yaml>
```

It refuses a dirty or unpushed git tree, a family that holds a staged or published part whose source is not a seed, since a seed would hide those parts, and a version of the same dataset dated before the one the family's newest registry was seeded from (`PublishRefused`, comparing the dates of the version names): seed oldest first.

Run `segdata pool seed --help` for the flags.

### Promote pool parts

Publishing is irreversible, as for a version. Get explicit approval before you run `promote`.

```bash
uv run --package segdata-etl segdata promote --stage-dir <stage> --pool <family>
```

A unit published with its staged `ingest.json` bytes is skipped, so a rerun writes only what is left.

### Build a version from a selection

```bash
uv run --package segdata-etl segdata version build --selection <selection.yaml> --stage-dir <stage>
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset <dataset> --version <v>
```

It refuses a dirty or unpushed git tree, and a selection file, or a file it names, that git does not track. With a clean tree, a tracked file matches `HEAD`, so the selection and its files must be committed at `HEAD`.

The selection resolves against the bucket, so promote its parts and registry first. It names the version as in [Stage directory, version name and publish guard](#stage-directory-version-name-and-publish-guard) and prints the `version:` and `manifest_sha256:` lines.

The selection file is a `SelectionConfig` (`segdata_etl/pool/selection.py`).

- **`exclusions`** leaves out the group `s<source_id>` of each source of kind `rejected` or `content_error`. A source of kind `private`, `deleted` or `no_confirmed` keeps its latest ingest. A `pinned` selection that names an excluded group raises `ValueError`.

### Compare a republished version

```bash
uv run --package segdata-etl segdata pool verify-republish --dataset <dataset> \
  --old-version <v> --old-manifest-sha256 <sha> \
  --new-version <v2> --new-manifest-sha256 <sha2> --stage-dir <stage>
```

It prints one line per table that either version holds, out of `images.parquet`, `points.parquet`, `labels.parquet` and `stats/label_counts.parquet`:

| Verdict | Meaning |
|---|---|
| `identical` | Same bytes. |
| `logically equal` | Same schema, and the same rows once both sides are sorted by the table's keys. |
| `differs (only_old=N only_new=M)` | `N` distinct rows are only in the old table and `M` only in the new one. Nulls compare equal. Tables of different schemas share no row. |

It exits 1 when a table differs, else 0. It does not compare the manifests, so `stats.dropped` is not checked.

## Ingest an external dataset

`segdata ingest <name>` loads the raw release of an external dataset into S3. `<name>` is `catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals` or `benthos_yuval`. The code is in `segdata_etl/ingest/`. It writes the `external_validation_datasets/<name>/` prefix, which training does not read. `segdata pool ingest <name>` reads that prefix and stages the pool parts that a version resolves from; see [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool). The [External datasets](#external-datasets) section lists the raw files to download for each release.

### Published files

Every ingest command writes the same set of files under `s3://<bucket>/<prefix>/`:

| Key | Content |
|---|---|
| `<name>_annotations.parquet` | The annotations. The columns differ for each dataset; `manifest.json` lists them. |
| `images/...` | The images. The key layout differs for each dataset; `manifest.json` gives it as `s3.image_key_template`. |
| `labels/<site>/<image_id>.png` | Benthos only. Dense label masks, with pixel values from `classes.json`. |
| `classes.json` | Label name to class ID. `unlabeled` is 0. The other names are sorted alphabetically and numbered from 1. |
| `colors.json` | Label name to an RGB triple. `unlabeled` is `[0, 0, 0]`. The colors come from a generator with seed 1337, so a rerun gives the same colors. |
| `manifest.json` | A description of the published dataset (below). |

`manifest.json` has these keys:

| Key | Content |
|---|---|
| `dataset_name` | The dataset name. |
| `source.citation`, `source.raw_data_url`, `source.license` | Where the raw release comes from, and its licence. All three are required. |
| `created_at_utc` | When the run wrote the manifest. |
| `s3.bucket`, `s3.prefix`, `s3.annotations_parquet`, `s3.image_key_template` | Where the files are. |
| `schema.parquet_columns` | Each parquet column and what it holds. |
| `ingestion` | What the run did: `dropped` (drop name to count), `images_uploaded` and `details`, which differ for each dataset (see [Ingestion keys](#ingestion-keys)). |

The manifest is a typed model, `IngestManifest` in `segdata_etl/common/manifest.py`. `segdata pool ingest` validates it with `IngestManifest.model_validate_json`, and raises a `ValueError` in two cases: the manifest is not the shape `segdata ingest` writes (the message names the manifest's S3 path and says to re-run `segdata ingest <name>`), or its `dataset_name` or `s3.prefix` does not match the dataset being ingested. The bucket is not compared. Re-ingest a prefix that holds an older manifest before you run `segdata pool ingest` on it.

The defaults are `--bucket dev-datamermaid-sm-sources` and `--prefix external_validation_datasets/<name>`.

### Write order and safety

A run writes in this order:

1. Before it reads the raw data, the run checks that the parquet, `classes.json`, `colors.json` and `manifest.json` are not on S3. If one is there, the run stops with `FileExistsError`. Pass `--overwrite` to replace them.
2. The run reads the raw release and checks that every image decodes. JPEGs are decoded at reduced scale (about 1/8 per edge) to bound memory. The full scan data is still read, so truncated JPEGs are still caught. Other formats are fully decoded. Catlin Seaview and Moorea drop each damaged image and its annotations, and record it in `ingestion.dropped` and `ingestion.details`. An image over Pillow's decompression-bomb limit (about 179 megapixels) stops the run with `DecompressionBombError` before anything is written to S3. Benthos lifts that limit only while it decodes its two mosaics. Pacific stops with an error before it writes to S3.
3. The run uploads the images. An image whose key is already on S3 is skipped, whatever its content. Pass `--no-skip-existing-s3` to upload every image again. `--overwrite` does not change how images are uploaded, except for the Benthos `labels/` tiles: with `--overwrite`, Benthos uploads them again even if their keys exist. Label pixel values are the IDs in `classes.json`, so a rewritten `classes.json` must not keep old masks.
4. The run writes the parquet, then `classes.json`, then `colors.json`, then `manifest.json`.

`manifest.json` is written last, so a prefix without it holds an incomplete run. If a run stops before step 4, run it again: the images already on S3 are skipped. If it stops during step 4, run it again with `--overwrite`.

`--dry-run` writes nothing to S3. It still reads S3 for the step 1 check and for the list of existing images, so it needs credentials and fails where the real run fails. It does not stop local work: Catlin Seaview still downloads its zips, and Benthos still writes its tiles.

### Ingestion keys

Every dataset records `ingestion.images_uploaded`: the number of images this run sent to S3, not counting images skipped because their keys exist. `ingestion.dropped` maps each drop name to a count; `segdata pool ingest` records it on the label registry, not in a part. `ingestion.details` holds the rest.

| Dataset | `dropped` | `details` |
|---|---|---|
| `catlin_seaview` | `damaged_images`: the number of dropped images. | `damaged_images`: the dropped images for each region. `case_merged_labels`: raw label to merged label, for labels merged by letter case. |
| `moorea_labeled_corals` | `damaged_images`: the number of dropped images. `off_annotations`: annotations dropped because their label is `off`. | `damaged_images`: the dropped images. `case_merged_labels`: raw label to merged label, for labels merged by letter case. |
| `pacific_labeled_corals` | `annotations_unknown_archived`: annotations dropped because their `archived` label ID is not in the label table. `annotations_unmapped_imageid`: annotations dropped because their image ID is not in the image map. The run logs each count as a warning. | `excluded_sites`. |
| `benthos_yuval` | Empty. | `excluded_sites`, `tile_size`, `label_key_template`, `num_tiles` (a count for each site) and `labels_uploaded`. |

### Run an ingest

Run from the repository root. `uv run --package segdata-etl` installs the package and its dependencies on first use. S3 access uses the default boto3 credential chain.

```bash
uv run --package segdata-etl segdata ingest <name> --data-dir <raw dir>
```

Flags on every ingest command:

| Flag | Default | Effect |
|---|---|---|
| `--bucket` | `dev-datamermaid-sm-sources` | Destination bucket. |
| `--prefix` | `external_validation_datasets/<name>` | Destination key prefix. |
| `--workers` | 16 | Threads for decoding and uploading images. |
| `--dry-run` | off | Write nothing to S3. |
| `--no-skip-existing-s3` | off | Upload every image, also those already on S3. |
| `--overwrite` | off | Replace the parquet and the JSON files if they exist. Benthos also uploads the `labels/` tiles again. |
| `-v`, `--verbose` | off | Debug logging. |

Flags for each ingest command:

| Dataset | Flags |
|---|---|
| `catlin_seaview` | `--data-dir`: a raw tree already on disk. Without it, the run downloads the zips into `--workdir` (default `outputs/external-datasets/catlin_seaview/`). `--force-download` downloads and extracts the zips again. |
| `moorea_labeled_corals` | `--data-dir` (required): the unzipped EDI package. |
| `pacific_labeled_corals` | `--data-dir` (required): the unzipped Dryad package. |
| `benthos_yuval` | `--data-dir` (required): the six Dryad files. `--workdir` (default `outputs/external-datasets/benthos_yuval/`): where the tiles are written before upload. |

The raw files to download and their layout are in [External datasets](#external-datasets).

## External datasets

The source, citation, licence and rebuild steps of each dataset that training reads. [Stage and publish a dataset](#stage-and-publish-a-dataset) stages the published version. The flags of `segdata ingest` are in [Run an ingest](#run-an-ingest).

The four ingested datasets (Catlin Seaview, Moorea, Pacific, Benthos) go through two steps before a version. `segdata ingest` writes the checked raw release to `s3://dev-datamermaid-sm-sources/external_validation_datasets/<name>/`. `segdata pool ingest <name>` stages pool parts from that prefix, a different command from `segdata ingest`. Run the ingest again only when the prefix is lost or the source publishes a new release. Every ingest accepts `--dry-run`, which writes nothing to S3. If the parquet or a JSON file is already on S3, the run stops; `--overwrite` replaces them. A prefix whose `manifest.json` is not the shape `segdata ingest` writes is refused with a `ValueError`; re-run `segdata ingest <name>` for it.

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

**Ingest prefix:** `external_validation_datasets/catlin_seaview/` holds `catlin_seaview_annotations.parquet` (columns `region`, `image_id`, `row`, `col`, `source_label_name`), `images/<region>/<image_id>.jpg`, `classes.json`, `colors.json` and `manifest.json`. `manifest.json` lists the damaged images that the run dropped, by region, in `ingestion.details`.

**Rebuild:**

```bash
uv run --package segdata-etl segdata ingest catlin_seaview
```

Without `--data-dir`, the run downloads `tabular-data.zip` and one zip for each region from `http://data.qld.edu.au/public/Q1281/` into `--workdir` (default `outputs/external-datasets/catlin_seaview/`), and extracts them there. A rerun uses the zips already on disk. To use a raw tree that you downloaded before, pass `--data-dir`:

```text
<data-dir>/tabular-data/annotations_<region>.csv
<data-dir>/<region>/<quadrat_id>.jpg
```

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

**Ingest prefix:** `external_validation_datasets/moorea_labeled_corals/` holds `moorea_labeled_corals_annotations.parquet` (columns `year`, `image_id`, `image_ext`, `row`, `col`, `source_label_name`) and `images/<year>/<image_id><image_ext>`. `source_label_name` is the label after case merging: spellings that differ only in case become one label, and the mixed-case spelling is kept. The parquet also has `raw_label_name`, the spelling in the raw file. Points labelled `OFF` (in any case) are not in the parquet. `manifest.json` records the damaged images and the merged spellings in `ingestion.details`, and the number of `OFF` points in `ingestion.dropped`.

**Rebuild:** the EDI package needs a login, so download it by hand from the source link. Unzip it so that the layout is:

```text
<data-dir>/<year>/<image>.<jpg|jpeg|png|tif|tiff>
<data-dir>/<year>/<image>.<ext>.txt      # one "row;col;label" line per point
```

```bash
uv run --package segdata-etl segdata ingest moorea_labeled_corals --data-dir <data-dir>
```

The run drops each damaged image and its annotations.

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

**Ingest prefix:** `external_validation_datasets/pacific_labeled_corals/` holds `pacific_labeled_corals_annotations.parquet` and `images/<site>/<subset>/<image_id><image_ext>`. The parquet has the columns `site`, `subset`, `image_id`, `image_ext`, `row`, `col` and `archived`, and the annotator columns `host` and `visitor1` to `visitor5`, which are empty outside the `evaluation` subsets.

**Rebuild:** Dryad has no stable download API, so download the package by hand from the source link. Unzip it so that the layout is:

```text
<data-dir>/<site>/labelmap.txt                    # labelid,name
<data-dir>/<site>/<subset>/imagemap.txt           # imageid,imagefile (the second column is named `image` in some files)
<data-dir>/<site>/<subset>/annotations.txt        # imageid,row,col,archived[,host,visitor1..visitor5]
<data-dir>/<site>/<subset>/imgs/<file>.JPG
```

```bash
uv run --package segdata-etl segdata ingest pacific_labeled_corals --data-dir <data-dir>
```

The run stops before it writes to S3 if the three `labelmap.txt` files differ, or if an image does not decode.

### Benthos

Dense label masks over two reef photomosaics, cut into tiles.

**Source:** Yuval, M., Alonso, I., Eyal, G., Tchernov, D., Loya, Y., Murillo, A. C., Treibitz, T. (2021). Repeatable Semantic Reef-Mapping through Photogrammetry and Label-Augmentation. Remote Sensing 13(4): 659. [doi:10.3390/rs13040659](https://doi.org/10.3390/rs13040659). The data is on Dryad at [doi:10.5061/dryad.8cz8w9gm3](https://datadryad.org/dataset/doi:10.5061/dryad.8cz8w9gm3). It has fully labelled photomosaics of three sites, over eight classes (`Algae`, `Calcareous Algae`, `Coral`, `Other`, `Rock`, `Sand`, `Soft Coral`, `Sponge`). Pixels outside the labelled area are `unlabeled`.
**Licence:** CC0 1.0 (Dryad).

| Site | Region | Depth (m) | Mosaic size (px) | Loaded |
|---|---|---|---|---|
| `RS24` | IUI Eilat reef, Gulf of Aqaba, Red Sea | 24–28 | 11070x11786 | Yes |
| `CR_DoubleWreck` | Double-Wreck reef, St. Eustatius, Caribbean | 20 | 24192x3982 | Yes |
| `MD_spartan` | Spartan Reef, offshore Haifa, Mediterranean | 20 | — | No |

`MD_spartan` is excluded because it is a rocky Mediterranean site with no scleractinian coral community.

**Ingest prefix:** `external_validation_datasets/benthos_yuval/` holds `benthos_yuval_annotations.parquet` (one row for each class present in a tile; columns include `site`, `image_id`, `source_label_name`, `tile_height` and `tile_width`), `images/<site>/<image_id>.png` (RGB tiles), `labels/<site>/<image_id>.png` (single-channel masks, with pixel values from `classes.json`) and `classes.json`. Each mosaic is cut into 2048x2048 tiles with no overlap. `image_id` is `<y0>_<x0>`, the pixel position of the tile's top-left corner in the mosaic. The tiles on the bottom and right edges are smaller than 2048 and are not padded.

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
uv run --package segdata-etl segdata ingest benthos_yuval --data-dir <data-dir>
```

The run writes the tiles to `--workdir` (default `outputs/external-datasets/benthos_yuval/`) before it uploads them.

### Coralscapes V2

Dense label masks over 95 classes for video frames of Red Sea reefs.

**Source:** CoralscapesV2: Panoptic and Fine-Grained Visual Scene Understanding in Coral Reefs (ECCV 2026 Workshop on Marine Vision), [arXiv:2609.12826](https://arxiv.org/abs/2609.12826). It extends [Coralscapes](https://huggingface.co/datasets/EPFL-ECEO/coralscapes) from 39 to 95 classes. Each of the 95 classes maps onto one of the 39 Coralscapes classes. The ingest reads the `instances` configuration of the Hugging Face dataset [`josauder/coralscapesV2`](https://huggingface.co/datasets/josauder/coralscapesV2) at a pinned revision. The dataset card gives 2433 frames at 1024x2048 px from 41 dive sites.
**Licence:** Apache 2.0, as stated on the Hugging Face dataset card.

| Split | Images | Dive sites |
|---|---|---|
| `train` | 1790 | 34 |
| `validation` | 170 | 3 |
| `test` | 473 | 5 |

**Rebuild:** there is no `segdata ingest` step. `segdata pool ingest coralscapes_v2` reads the Hugging Face dataset. See [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool).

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

The ingest reads the Hugging Face dataset [`josauder/UCSD-mosaics-mirror`](https://huggingface.co/datasets/josauder/UCSD-mosaics-mirror) at a pinned revision. It has one split for each dive site, named by the lowercased site ID. The columns are `image` (RGB, 512x512), `label` (single channel, 512x512, values 0 to 34) and `original_split` (`train` or `test` in GT-Clean). `classes.json` at the top of the repo lists the 34 classes with `id`, `raw_legend_id`, `name`, `description` and `color_rgb`. Label value 0 is the ignore label. It includes the `Unidentified` row of the source legend (raw mosaic ID 34).

**Rebuild:** there is no `segdata ingest` step. `segdata pool ingest ucsd_mosaics` reads the Hugging Face dataset. See [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool). The mirror was uploaded by hand. The data and the processing are the GT-Clean release, unchanged. No script in this repository builds or uploads it.

### CoralNet sources

Point-annotated images from the public sources on [CoralNet](https://coralnet.ucsd.edu/), an online repository of coral reef images with expert point annotations. A source groups the images of one project, survey, site or contributor. The labels are CoralNet Label IDs, mapped to MERMAID benthic attributes by `segdata version build` from a committed label-mapping snapshot.

**Rebuild:** [`coralnet-scraper`](../coralnet-scraper/README.md) downloads the sources to S3. The [CoralNet](#coralnet) and [CoralNet dataset versions](#coralnet-dataset-versions) sections of this README build and stage them. The order of the steps is in the [CoralNet data runbook](../../docs/runbooks/coralnet-data.md).

### MERMAID

Point-annotated images confirmed by users of the [MERMAID platform](https://datamermaid.org/). Users upload images and confirm annotations, so the dataset grows over time. Each image has 25 points on a 5x5 grid. The labels are MERMAID benthic attributes, the target label space of the project.

**Source:** the bucket `coral-reef-training` holds `mermaid/mermaid_confirmed_annotations.parquet` (columns include `image_id`, `row`, `col`, `benthic_attribute_name`, `updated_on`, `region_id` and `region_name`) and `mermaid/<image_id>.png`. Image keys are `mermaid/<image_id>.png`, or `.jpg` for an image that has no `.png` object. Some `.png` objects hold JPEG data. A check on 2026-07-24 found 14,258 JPEG and 2,423 PNG objects among the 16,681 that the parquet references. The parquet changes in place, so `--annotation-date-cutoff` freezes a part: it keeps only annotations with `updated_on` on or before that date, in UTC.

**Rebuild:** this repository does not write the parquet or the images. The MERMAID platform exports them. To stage a version of newer annotations, see [Update the MERMAID data](../../docs/runbooks/training-datasets.md#update-the-mermaid-data).

## Taxonomy snapshot

`segdata taxonomy` stages the MERMAID benthic hierarchy, from `/v1/benthicattributes/` and the growth forms in `/v1/choices/`, as `taxonomy/mermaid-benthic/<version>/` under `<stage>/mermaid-ic-datasets/`. It writes no S3 object. The version string follows the same `YYYYMMDD-<sha7>[-N]` form, and is named against the stage and the bucket, so the staged name is the name `promote` publishes. The command prints the version and its manifest sha256, which are the taxonomy pin for `segdata pool ingest` of the external and Hugging Face datasets and for a selection of `segdata version build`.

```bash
uv run --package segdata-etl segdata taxonomy --stage-dir <stage>
uv run --package segdata-etl segdata promote --stage-dir <stage> --taxonomy mermaid-benthic --version <version>
```

| Flag | Effect |
|---|---|
| `--stage-dir <dir>` | Required. Fetch the API and stage a version in this local directory. |
| `-v`, `--verbose` | Debug logging. |

`promote --taxonomy` takes the place of `--dataset`; the two flags are mutually exclusive. It checks the staged tables against the staged manifest, refuses a version already in the bucket or a destination key that holds other content, then writes the tables and `manifest.json` last. Publishing is irreversible: get approval first, as for [Promote a version](#promote-a-version).

A taxonomy pin that is only staged or cached is refused by `segdata pool ingest` of the external and Hugging Face datasets, `segdata version build`, `segdata split build` and `promote` of a dataset that pins it.

## Tests

```bash
uv run --package segdata-etl --group tests pytest packages/segdata-etl/tests
```

The CoralNet suite is in `packages/segdata-etl/tests/coralnet/`, the raw-release ingest suite in `packages/segdata-etl/tests/ingest/`, the dataset pool ingest suite in `packages/segdata-etl/tests/datasets/`, the pool suite in `packages/segdata-etl/tests/pool/`, the split suite in `packages/segdata-etl/tests/splits/`, the shared helper suite (copy plans, feature vectors, ingested prefixes, labels, staging and versions) in `packages/segdata-etl/tests/common/`, the curated label loader and S3 object suite in `packages/segdata-etl/tests/uniform/` and the label map suite in `packages/segdata-etl/tests/label_maps/`. `test_promote.py`, `test_promote_taxonomy.py`, `test_features_attach.py`, `test_taxonomy.py` and `test_wheel.py` sit directly in `packages/segdata-etl/tests/`. Pass one directory to run one suite.

The CoralNet tests are offline and use no network. The ingest and pool ingest tests use an in-memory S3 fake (`FakeS3`, defined in `tests/s3_fake.py`) and synthetic raw trees. `pytest-socket` blocks every host except localhost.
