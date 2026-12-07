# segdata-etl

Publishes the datasets that segmentation training reads, as the versioned datasets and taxonomy that `segdata_spec` defines in `mermaid-ic-datasets`. It builds the CoralNet annotation and image tables from a scrape, loads four external raw releases, stages every dataset as pool parts and a label registry, stages versions from them, and builds the CoralNet split. Import package: `segdata_etl`; console script: `segdata`.

A new data source is an ETL module in `segdata_etl/datasets/` that publishes a version with its label mapping. `mermaidseg` does not change. See [Add a dataset](../../docs/runbooks/training-datasets.md#add-a-dataset).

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

**Owns:** turning a CoralNet scrape into the annotations and images tables and the id2name JSON; checking each raw external release and writing it to its S3 prefix; staging the pool parts and label registries of `mermaid`, the four external datasets, `coralscapes_v2` and `ucsd_mosaics`, the dataset versions that committed selections resolve from the pool, and the MERMAID benthic taxonomy, and promoting them to `mermaid-ic-datasets`. The CoralNet code is in `segdata_etl/datasets/coralnet/` (the CLI stages are in `build.py`). The curation inputs, `image_blacklist.parquet` and `annotation_overrides.parquet`, are package data in `segdata_etl/datasets/coralnet/curate/data/`. The raw-release ingest modules are in `segdata_etl/ingest/`. The pool ingest modules are in `segdata_etl/datasets/`, with the shared external steps in `datasets/external.py`, the shared dense Hugging Face ingest of `coralscapes_v2` and `ucsd_mosaics` in `datasets/hf_dense.py`, and the curated label maps in `label_maps/curated/<name>.csv`. The staging that every pool ingest shares is in `pool/ingest.py`, and the pool index and keying of changed images in `pool/index.py`. `promote` is in `segdata_etl/promote.py`, and `features attach` in `segdata_etl/features.py`. The taxonomy snapshot is `segdata_etl/taxonomy.py`. The shared helpers are in `segdata_etl/common/`: `images.py`, `jpeg_header.py`, `release.py` (the `ingest` S3 writes, and the shared `INGEST_BUCKET`, `ingest_prefix(name)`, `MANIFEST_NAME` and `CLASSES_NAME`), `ingested.py` (the reader of an ingest prefix), `versions.py` (the image store and source fingerprint helpers that the ingests share), `labels.py`, `manifest.py` (the typed ingest manifest), and, for staging, `s3_objects.py` and `stage.py`:
  - `s3_objects.py`: write-once S3 copy and put. Each write sends `IfNoneMatch="*"`; a key that already holds the same content counts as done, and other content raises `ObjectConflict`. Also `make_s3_client`, the client every `segdata` command uses: adaptive retries, and for a command with `--workers` a connection pool of the worker count plus 4.
  - `stage.py`: the version naming, the default cache directory and the shared staging step. `stage_version` names the version, stages it with `segdata_spec.stage`, writes the copy and upload plans and prints the `version:` and `manifest_sha256:` lines.
**Does not own:** downloading CoralNet. That is [`coralnet-scraper`](../coralnet-scraper/README.md). Nor the MERMAID parquet or the Hugging Face datasets, except as the sources of the `mermaid`, `coralscapes_v2` and `ucsd_mosaics` pool ingests.
**Boundary:** The root `tests/test_package_boundaries.py` enforces these rules (run with the root suite): `segdata_etl` does not import `mermaidseg`; `mermaidseg` and `scripts` import neither `segdata_etl` nor `coralnet_scraper`; `coralnet_scraper` imports neither `mermaidseg` nor `segdata_etl`. Only `segdata_etl/datasets/coralnet/` may import `coralnet_scraper`, for its configuration and S3 key layout. The boundary test enforces this, so `common/`, `ingest/` and the dataset ingest modules stay free of it. The `segdata` CLI loads the CoralNet build code, and with it `coralnet_scraper` and `ibis`, only when a `build coralnet` stage or `pool ingest coralnet` runs. The argparse wiring is in `datasets/coralnet/commands.py`, which imports neither. A root `uv sync` does not install the package.

```bash
uv run --package segdata-etl segdata <command> ...
```

`<name>` is `catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals` or `benthos_yuval`. `<dataset>` is one of those, `mermaid`, `coralscapes_v2` or `ucsd_mosaics`. `build coralnet` takes a stage after it (see [Run](#run)). Staged pool parts, versions and taxonomies are published with `segdata promote`.

## CoralNet

Builds the CoralNet annotations and images tables, and the label names, from a scrape on S3. [CoralNet dataset versions](#coralnet-dataset-versions) stages them for training.

**End to end:** to recreate or update the CoralNet data, scrape through training, follow the [CoralNet data runbook](../../docs/runbooks/coralnet-data.md).

### Inputs

The build reads the per-source folders that the scraper writes under `s3://<bucket>/<prefix>/s<source_id>/`: `annotations.csv`, `image_list.csv`, `labelset.csv` and `images/<image_id>.jpg`. See the [scraper's S3 layout](../coralnet-scraper/README.md#s3-layout).

### Outputs

Each run has a version tag. The default tag is the UTC date and the short git commit, `YYYYMMDD_<sha>`, or `YYYYMMDD_nogit` outside a git checkout. `--version-tag` sets it.

Files are written locally to `outputs/coralnet-dataset/<version>/` (change the base with `--output-dir`):

| File | Written by | Content |
|---|---|---|
| `coralnet_annotations_<version>.parquet` | `build-annotations` | Confirmed point annotations of the included sources: `source_id`, `image_id`, `row`, `col`, `coralnet_id`, `status`. |
| `coralnet_id2name_<version>.json` | `build-annotations` | Label ID (as a string) to label name, merged from the included sources' `labelset.csv`. |
| `coralnet_images_<version>.parquet` | `build-images` | One row per annotated image, from its JPEG header: `source_id`, `image_id`, `s3_key`, `width`, `height`, `longest_edge`, `file_size`, `needs_resize`, `header_status`, `error_message`. `needs_resize` is true when the longest edge is more than 2048 pixels. |

With `--upload-to-s3`, each file is also uploaded to `s3://<bucket>/etl-outputs/coralnet/<version>/<file>`. An upload whose key already exists raises `RuntimeError` and stops the command, whether or not `--version-tag` is given. Pass `--overwrite` to replace existing keys.

### Run

Run from the repository root. `uv run --package segdata-etl` installs the package and its dependencies on first use:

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
| `--output-dir` | `outputs/coralnet-dataset` | Local base directory. Files go under `<output-dir>/<version>/`. |
| `--upload-to-s3` | off | Upload each output file to `etl-outputs/coralnet/<version>/`. |
| `--workers` | `MERMAID_CORALNET_ETL_WORKERS`, else 16 | Concurrent S3 workers. Must be at least 1. |
| `-v`, `--verbose` | off | Debug logging. |

Each invocation computes its own default version tag. If you run the stages one at a time, pass the same `--version-tag` to each so the outputs share one run directory.

### Check a build for completeness

`build-annotations` excludes a source when it fails a check. Each excluded source has exactly one kind, the first check it failed:

| Kind | Meaning |
|---|---|
| `not_complete` | The source has no `_complete.json` [completion marker](../coralnet-scraper/README.md#verification). The scraper writes it only after it verifies the source, so the build reads none of the source's CSVs. |
| `annotations_missing` | `annotations.csv` is not on S3. |
| `image_list_missing` | `image_list.csv` is not on S3. |
| `labelset_missing` | `labelset.csv` is not on S3. |
| `csv_read_failed` | A CSV exists but could not be read. |
| `columns_missing` | A CSV lacks a required column. `annotations.csv` needs `Name`, `Row`, `Column`, `Label ID`; `image_list.csv` needs `Name`, `Image Page`; `labelset.csv` needs `Label ID`, `Name`. |
| `annotations_empty` | `annotations.csv` has no rows. |
| `image_list_incomplete` | An annotation row matches no `image_list.csv` row by `Name`. |
| `label_unnamed` | A Label ID used by the source is not named by any included source's labelset. |

A source folder without a marker is excluded as `not_complete`. To mark such sources, run `coralnet-scrape verify-existing`; see the scraper's [Run](../coralnet-scraper/README.md#run).

Rows with a non-numeric `Row`, `Column` or `Label ID` are dropped with a warning; they do not exclude the source. A Label ID with two different names across the included sources raises `ValueError` and stops the build.

#### Known exclusions

Some sources are excluded on purpose, for example sources that are now private or deleted on CoralNet. `src/segdata_etl/datasets/coralnet/data/known_exclusions.csv` lists them, one row per source: `source_id`, `kind` and `reason`, sorted by `source_id`. `kind` is one of `private`, `deleted`, `no_confirmed`, `content_error` or `rejected`. The file is edited by hand and reviewed in git.

`rejected` keeps a complete source out of the build until someone checks its data. `build-annotations` drops it without reading it and logs it as a listed exclusion of kind `rejected`. Put the issue that tracks the check in the reason. To let the source back in, delete its row. A selection that names the file as its `exclusions` leaves out the `rejected` and `content_error` sources; see [Build a version from a selection](#build-a-version-from-a-selection).

At the end, `build-annotations` logs two summaries. Each gives the number of sources, then one line per kind with the sorted source ids, for example `labelset_missing: [3, 4]`:

- At INFO level, the excluded sources that the file lists.
- At ERROR level, the excluded sources that it does not list. Rows ready to paste follow, as `<source_id>,<kind>,<exclusion kind>`. Replace `<kind>` with the CoralNet reason, and the exclusion kind with a reason, before you add a row.

A listed source that the build included is logged at WARNING as a stale entry. Remove its row.

`build-images` logs the image count per `header_status`. `ok`, `sof_not_found_extended` and `pil_fallback` carry dimensions. `not_found`, `corrupt`, `s3_error` and `worker_exception` do not. `segdata pool ingest coralnet` keeps a `not_found`, `s3_error` or `worker_exception` image that the group's pool index holds, and drops it otherwise. It drops a `corrupt` image even when the pool holds it. See [Ingest CoralNet into the pool](#ingest-coralnet-into-the-pool).

Two kinds of `not_found` image are expected and do not set exit code 1:

- An image in the dataset pool. For each source with a `not_found` image, `build-images` lists the pool's `images/coralnet/s<source_id>/` in `mermaid-ic-datasets`, and logs the pooled ones as `not_found in the scrape bucket but pooled: <n>`.
- An image that its source's marker lists in `skipped_image_ids`, logged as `not_found and skipped by the scraper: <n>`.

`build-images` reads the marker of each source it builds. A marker that cannot be read (an S3 error other than not-found, malformed JSON, or JSON that is not an object) raises `RuntimeError`.

Exit codes:

| Stage | Exit code 1 when |
|---|---|
| `build-annotations` | A source that `known_exclusions.csv` does not list is excluded, or no annotation rows are built. |
| `build-images` | Any image has no dimensions, except a `not_found` image that the pool holds or that its marker lists as skipped. |
| `all` | Any step returns 1. Every step runs. |

Every stage also ends with a non-zero code on an uncaught error, such as invalid configuration or an upload refused as above. The output files are written before the exit code is set, so a run with exit code 1 still leaves its outputs.

#### Environment variables

Nothing loads `.env` for you: neither the package nor `uv run`. Copy the variables from `.env.example` into `.env`, then export them in your shell before the command:

```bash
set -a; source .env; set +a
```

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `MERMAID_CORALNET_BUCKET` | yes | none | Bucket that holds the scrape and the uploads. Shared with the scraper. |
| `MERMAID_CORALNET_PREFIX` | no | `coralnet-public-images` | Key prefix of the scrape. Shared with the scraper. |
| `MERMAID_CORALNET_ETL_WORKERS` | no | `16` | Concurrent S3 workers. Must be an integer of at least 1. `--workers` overrides it. |

S3 access uses the default boto3 credential chain, for example `AWS_PROFILE`.

### Known gaps

Duplicate images (the same photo in several sources) are removed only for the sources that `image_blacklist.parquet` lists. A source that is not in that file keeps its duplicates. Tracked in issue #231.

## CoralNet dataset versions

CoralNet reaches training in two steps: `segdata pool ingest coralnet` stages a build run as parts of the `coralnet` [dataset pool](#dataset-pool) family, and `segdata version build` stages the `coralnet-raw` and `coralnet` dataset versions from those parts. `segdata promote` publishes each. For the order to run them in, see [Publish CoralNet dataset versions](../../docs/runbooks/coralnet-data.md#publish-coralnet-dataset-versions).

| Command | Stages | Built from |
|---|---|---|
| `segdata pool ingest coralnet` | One pool part per changed source, with `copies.jsonl`, and the label registry | A build run under `etl-outputs/coralnet/<run>/`, the original images of the scrape, and each group's pool index. |
| `segdata version build --selection configs/datasets/coralnet-raw.yaml` | `coralnet-raw`, tables only | The published parts and registry, with the registry's labels. |
| `segdata version build --selection configs/datasets/coralnet.yaml` | `coralnet`, tables only | The same parts and registry, curated, with labels mapped by a committed label-mapping snapshot. See [Write the curated selection](#write-the-curated-selection). |

### Stage directory, version name and publish guard

These rules apply to every `pool ingest`, `version build` and `segdata taxonomy --stage-dir`.

**Stage.** `--stage-dir` is a local directory. A command writes each object at `<stage>/mermaid-ic-datasets/<key>`, which is the segdata cache layout. No stage command writes to S3.
**Version name.** A dataset or taxonomy version is named `YYYYMMDD-<sha7>`: the UTC date and the first 7 characters of the HEAD commit. If the stage or the bucket already holds that version of the dataset, the command takes the lowest free suffix: `-2`, then `-3`, and so on. The bucket is read to check the name. A pool part is named by its ingest_id; see [Pool](../segdata-spec/README.md#pool).
**Publish guard.** `segdata_spec.git.publishable_repo` raises `PublishRefused` when tracked files have uncommitted changes, when no remote branch contains HEAD, or when the repository root has no `uv.lock`. The repository root is the nearest directory at or above the package that holds `.git` and `uv.lock`, so run the commands from a git checkout. Each entrypoint calls `publishable_repo(Path(__file__).resolve().parent)` once at CLI entry and passes the `Publishable` on to staging, so an unpublishable tree is refused before any S3 call.
**Pin.** On success `version build` and `taxonomy` print `version: <version>` and `manifest_sha256: <sha256>`. These two values are the pin that the next command takes. `segdata promote` publishes the staged version under the same name, so the pin of a staged version is the pin of the published one.

### Ingest CoralNet into the pool

`segdata pool ingest coralnet` (`segdata_etl/datasets/coralnet/ingest.py`) stages one pool part for each source of a build run whose content changed, and the family's label registry.

```bash
uv run --package segdata-etl segdata pool ingest coralnet --stage-dir <stage> --build-run <run>
```

| Flag | Default | Effect |
|---|---|---|
| `--stage-dir` | required | Local directory the parts are staged in. Pass the same directory to `promote --pool coralnet`. |
| `--build-run` | `20260623_nogit` | Build run under `etl-outputs/coralnet/` to ingest. |
| `--cache-dir` | `outputs/segdata-cache` | Local cache for the fetched pool parts and registry. The stage directory is read first. |
| `--source-ids 1,2,3` | every source in the build run | Ingest only these sources. |
| `--workers` | `MERMAID_CORALNET_ETL_WORKERS`, else 16 | Concurrent S3 workers. |
| `-v`, `--verbose` | off | Debug logging. |

The command reads `coralnet_annotations_<run>.parquet`, `coralnet_images_<run>.parquet` and `coralnet_id2name_<run>.json` from `etl-outputs/coralnet/<run>/` in `MERMAID_CORALNET_BUCKET`, which is required: the command raises `ValueError` when it is unset. It reads each source's `image_list.csv` and lists its `images/` folder under `MERMAID_CORALNET_PREFIX`. See [Environment variables](#environment-variables).

Before it probes any image, the command reads the `_complete.json` marker of each source in the build run. A source with no marker, or a marker with no `completed_at`, raises `RuntimeError` naming the sources, and nothing is staged. The marker's `completed_at` is the revision recorded on the source's part.

Each source is group `s<source_id>`. Its images are compared with the group's pool index: every staged and published part of the group, each image taking its row from the newest part (by `created_at`) that holds it. A part staged earlier in the stage directory is in the index.

| Image | Outcome |
|---|---|
| Listed in the scrape, and its ETag equals the index row's source fingerprint | The row is reused. No request. |
| Absent from the scrape listing, and in the index | The row is reused. No request. |
| `not_found`, `s3_error` or `worker_exception` in the build, and in the index | Kept with the index row's width and height, then sorted by the other rows of this table. A `corrupt` image is dropped as `no_dimensions` even when the index holds it. |
| Listed in the scrape and not matched above | Probed: a HEAD, plus a full read when the original is multipart or has no CRC64NVME checksum, to compute the ETag, size and CRC64NVME its copy will carry. Bytes equal to the index row keep its key. Other bytes get the key `s<source_id>/<image_id>~<first 8 hex digits of the CRC64NVME>.<ext>`, so a published object is never replaced. |
| Probed, not in the index, and an object of its id is in `images/coralnet/s<source_id>/` | A returning image. A HEAD of its unsuffixed key compares the size and CRC64NVME: equal bytes keep the unsuffixed key, other bytes get the suffixed key. |
| In neither the scrape listing nor the index | Dropped as `pooled_unindexed` when `images/coralnet/s<source_id>/` holds an object of its id, else as `source_missing`. |

A reused row whose width and height differ from the build's is dropped as `size_changed`: its bytes changed without a new probe. After the rows are settled, a point outside its image's final width and height is dropped as `points_out_of_bounds`, and an image left with no point as `all_points_out_of_bounds`; it is neither in the part nor copied.

`copies.jsonl`, staged beside the part's tables, plans one server-side copy from the scrape bucket for each image whose key is new: not a key of a published part, and not a returning image's matching unsuffixed key. No image is copied during the ingest.

An image is kept when it has dimensions (or is `not_found`, `s3_error` or `worker_exception` and in the part), has at least one annotation, has its original or its part row, and is a JPEG or PNG. The media type is JPEG when `header_status` is `ok`; otherwise the command reads the first 8 bytes of the original.

A part is staged only when its tables or image store differ from the group's newest part, staged or published. A source whose tables equal it logs `part <ingest_id> unchanged`. A source left with no image or no point stages no new part: the command logs its drop counts, goes on with the other sources, and exits 1. A group with an earlier published part keeps that part as its latest. If a source's content reverts on the same UTC day to an older part that is not the newest, the new part would take that part's ingest_id, and the command raises `ObjectExists` and stops. A new registry whose ingest_id another registry of the family holds is refused the same way. The label registry is staged before the first source, so it and the parts of the sources before that one stay staged.

The part's `stats.dropped`:

| Key | Unit | Counts |
|---|---|---|
| `no_dimensions` | images | Images whose `header_status` carries no dimensions, except `not_found`, `s3_error` and `worker_exception` images the index holds, and skipped and unindexed images. `corrupt` images count here even when the index holds them. |
| `skipped_by_scraper` | images | Annotated `not_found` images that the index lacks, that no object of `images/coralnet/s<source_id>/` matches, and that the source's marker lists in `skipped_image_ids`. Their points are dropped too. |
| `pooled_unindexed` | images | Images, `not_found` in the build or in neither the scrape listing nor the index, whose id the image store holds in `images/coralnet/s<source_id>/` while no part describes them. A `promote` that stopped after it copied images leaves such images. The ingest logs a warning with their ids: run `promote --pool` again, then this ingest. |
| `size_changed` | images | Reused index rows whose width and height differ from the build's. |
| `points_out_of_bounds` | points | Point rows outside their image's final width and height, whether the image was probed or reused. |
| `all_points_out_of_bounds` | images | Images whose every point is counted in `points_out_of_bounds`. |
| `no_annotations` | images | Images with dimensions and no annotation. |
| `annotations_without_image` | annotation rows | Annotations whose image is not in the images parquet. |
| `source_missing` | images | Kept images in neither the scrape nor the index, and not in the image store, or whose original is gone at the probe. |
| `unsupported_format` | images | Originals that are neither JPEG nor PNG. |
| `source_name_missing` | images | Images with a null `source_name`. These images stay in the part. |

**Label registry.** The command merges the build's id2name into the family's newest label registry, staged or published, at `pool/coralnet/_labels/<ingest_id>/`. The registry records no taxonomy pin. Every earlier id keeps its row. A renamed label keeps its id and takes the new name. New CoralNet ids are added and the rows are kept in id order, so a new id may fall between earlier ones. The registry is staged before any source part, and only when its content changes.

Run a full corpus on an EC2 host in `us-east-1`. The full reads dominate the run time and the transfer.

Publish the parts and the registry with `segdata promote --stage-dir <stage> --pool coralnet`; see [Promote pool parts](#promote-pool-parts). `promote` copies the planned originals from the scrape bucket, so keep the originals until the parts are published.

#### Resume an ingest

The probe results are checkpointed per source in `<stage>/checkpoints/coralnet-<build-run>-<sha7>/s<source-id>.parquet`, where `<sha7>` is the first 7 characters of the HEAD commit. A rerun of the same command with the same `--stage-dir` and commit probes only the images that the checkpoint lacks.

The checkpoint is written after every 20th batch of 1000 probes, and once after the last batch. A crash loses the probes since the last write. A new commit starts a new checkpoint.

#### Delete scrape originals

A pooled image needs no scrape original: the scraper counts it as present (see [Pool images](../coralnet-scraper/README.md#pool-images)), `build-images` accounts for it, and the ingest reuses its part row. To delete originals safely:

1. Ingest the build run and publish the parts with `promote --pool coralnet`.
2. Delete only the originals whose `image_id` the group's latest published part holds.

A part staged before the deletion still plans copies from the scrape. Promote it before you delete, or ingest again after.

### Build CoralNet versions

`segdata version build` stages a CoralNet version from a committed selection in `configs/datasets/`. The command, its flags, the selection keys and the exclusion rules are in [Build a version from a selection](#build-a-version-from-a-selection).

| Selection | Dataset | `label_mode` | Labels |
|---|---|---|---|
| `configs/datasets/coralnet-raw.yaml` | `coralnet-raw` | `identity` | The registry's native names; the MERMAID columns are null. |
| `configs/datasets/coralnet.yaml` | `coralnet` | `mapped` | The registry's labels mapped by a committed snapshot of the MERMAID LabelMapping API, checked against a pinned `mermaid-benthic` taxonomy. |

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

#### What a curated build does

1. Overrides. For each image in the `curate.overrides` parquet, the override points replace all of that image's points. Override points are in the pixel space of the image scaled to a longest edge of 2048. For an original whose longest edge is more than 2048, each point is mapped back to original coordinates: a point with the same label that scales to the same position gives its exact coordinates; otherwise the command takes the smallest original coordinate that scales to the override position. Overrides of smaller images are used as they are. An override of an image whose key has a `~` suffix raises `ValueError`: its bytes changed after the overrides were written, and the overrides record no dimensions to check them against.
2. Blacklist. The command drops the images listed by `image_id` in the `curate.blacklist` parquet, and their points.
3. Labels. One row per label of the registry. The command reads the snapshot and joins its records to the labels by CoralNet label id. A label with no record, or a record with no target, stays unmapped: its MERMAID columns are null. `mermaid_growth_form` holds the record's growth form name, or null when the record has none. Each mapped record must have a benthic attribute id, and its benthic attribute id and growth form id must exist in the pinned taxonomy. Otherwise the command raises `ValueError` listing the labels or ids, and stages nothing. Write a newer snapshot or publish a newer taxonomy, then update the selection.

The manifest records the mapping under `label_mapping`: `source` is `mermaid_api`, `sha256` is the snapshot's records digest, `fetched_at` is the snapshot's fetch time, `n_labels` and `n_mapped` give the label count and the mapped count, `path` is the snapshot's repo-relative path and `git_ref` is the `HEAD` SHA it was read at. It records the selection's taxonomy pin under `taxonomy`.

`stats.dropped` of a curated version holds only these curation counts. The parts' and the registry's drops are not added:

| Key | Unit | Counts |
|---|---|---|
| `blacklisted_images` | images | Images dropped by the blacklist. |
| `override_images_not_in_raw` | images | Distinct override images that the resolved tables do not hold. Their overrides are dropped. |

The published `coralnet@20261124-cfc389d` holds the labels the `cleaned_up_rerun` model trained on. Its manifest records `label_mapping.source = cleaned_up_rerun_json`. `configs/data_config.yaml` holds its pins. To reproduce that training set, pin that version.

`promote --dataset` publishes a version once every part and its label registry are published with the `ingest.json` bytes the manifest pins. See [Build a version from a selection](#build-a-version-from-a-selection).

## CoralNet split

`segdata split build` assigns the curated CoralNet dataset to train, val and test by source group, and lists excluded sources as `excluded`. `segdata split leakage` checks a split file for images shared across splits. Both run only on demand: when you re-split on purpose, or check a version. Training never runs them. The committed result is `configs/splits/coralnet.csv` with its provenance in `configs/splits/coralnet.meta.yaml`. The committed `coralnet.meta.yaml` records the provenance of the committed split (whitelists, builder commit, manual overrides), not the `pins` and `inputs` layout that `build` writes. The file format and coverage check are in [segdata-spec](../segdata-spec/README.md#splits).

Both commands read pinned versions from `--bucket` (default `mermaid-ic-datasets`) through `--cache-dir`. They sync tables only, never images. Each needs `--version` and `--manifest-sha256` for the `coralnet` dataset.

### Build a split

`build` groups sources that must stay together: sources that share a byte-identical image in the raw version, sources with a near-duplicate pair labelled `dup` or `unsure`, and sources of one project (a shared admin, with nearby source IDs or locations). Groups of the `--test-sources` go to test. A group may go to val or test only if none of its sources shares an image with another source and it is small enough: the group's images must not exceed `--max-group-frac` of the image target of the smaller eval split. `--val-frac` and `--test-frac` are shares of images. Simulated annealing assigns the eligible groups, and the best of `--restarts` runs wins.

Required inputs:

| Flag | Content |
|---|---|
| `--version`, `--manifest-sha256` | Pin of the curated `coralnet` dataset. |
| `--raw-version`, `--raw-manifest-sha256` | Pin of the `coralnet-raw` version. |
| `--taxonomy-version`, `--taxonomy-manifest-sha256` | Pin of the `mermaid-benthic` taxonomy. |
| `--cache-dir` | Local segdata cache. |
| `--near-dup-labels` | Near-duplicate pair labels CSV. |
| `--metadata` | CSV with `source_id`, `admins`, `latitude`, `longitude`. |
| `--test-sources` | Source IDs fixed to test, one per line. |
| `--exclude-sources` | Source IDs kept out of train, val and test, one per line. Each one that is in the curated version is written to the split file as `excluded`. |
| `--training-config` | Training config. Its `training.class_subset` is the class space. |
| `--out-dir` | Output directory. |

The tuning flags are `--val-frac`, `--test-frac`, `--max-group-frac`, `--max-id-gap`, `--max-km`, `--min-class-points`, `--min-eval-points`, `--w-coverage`, `--w-size`, `--iters`, `--restarts` and `--seed`. Run `segdata split build --help` for the defaults.

Outputs, all in `--out-dir`:

| File | Content |
|---|---|
| `coralnet.csv` | The split file: `group`, `source_id`, `split_group`, `split`. `group` is `s<source_id>`. `split` is `train`, `val`, `test` or `excluded`. An `excluded` row has a blank `split_group`, and a blank `split_group` means none. An id in `--exclude-sources` that is not in the curated version has no row. |
| `coralnet.meta.yaml` | Pins, input file paths and sha256, excluded sources, parameters, git SHA (`git: {sha}`) and a summary. |
| `class_distribution.csv` | Points per class in each split. |
| `summary.json` | Sources, groups, images and points per split, plus classes missing from or thin in val and test. |

`build` refuses a tree where tracked files differ from `HEAD` before it writes anything, and needs no push. It writes its outputs only to `--out-dir` and the synced tables to `--cache-dir`. Point `--out-dir` at a scratch directory, not `configs/splits/`, then copy the reviewed output in by hand. The change is then reviewed in git.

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

`build` stops with a `ValueError` before it writes any output file when:

The curated and raw versions do not match. Two schema version 2, or two schema version 3, versions match when they list the same ingests. A schema version 1 `coralnet` version must declare the raw pin among its `parents`. Versions of different schema versions never match.
A raw image of a source in the split universe has no `crc64nvme`, so it cannot be matched as a duplicate. The universe is the curated sources minus `--exclude-sources`. The error gives the count and the sorted source ids.
A `--test-sources` id is not in the universe (for example, it is also in `--exclude-sources`). The error lists the sorted ids.

### Check a split for leakage

`leakage` reads a split file and the `images.parquet` of the pinned `coralnet` version. Two images are the same when their `crc64nvme` and `size` match. Groups the split file does not list, and rows with `split` `excluded`, are ignored. The check reports:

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

`leakage` stops with a `ValueError` before it prints the report when any image of a group that the split file lists has no `crc64nvme`. The error gives the count and the sorted group names.

## Stage and publish a dataset

`segdata pool ingest <dataset>` stages the pool parts and the label registry of MERMAID, the four ingested external datasets and the two Hugging Face dense datasets. `segdata promote --pool <dataset>` publishes them. `segdata version build` stages a version from the parts, and `segdata promote --dataset` publishes the version. The [Dataset pool](#dataset-pool) section gives the flow and the rules every ingest follows. CoralNet has its own ingest: [Ingest CoralNet into the pool](#ingest-coralnet-into-the-pool).

### Ingest a dataset into the pool

`<dataset>` is `mermaid`, `catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals`, `benthos_yuval`, `coralscapes_v2` or `ucsd_mosaics`. The pool family is the dataset name.

`segdata pool ingest` and `segdata ingest` are different commands. `segdata ingest <name>` loads a raw release into `s3://<bucket>/external_validation_datasets/<name>/` (see [Ingest an external dataset](#ingest-an-external-dataset)). `segdata pool ingest <name>` reads that prefix and stages pool parts under `--stage-dir`. The Hugging Face datasets and MERMAID have no `segdata ingest` step.

Run from the repository root. S3 access uses the default boto3 credential chain. Each ingest refuses a dirty or unpushed git tree before any S3 call, and writes nothing to S3. It stages each part under `<stage>/mermaid-ic-datasets/pool/<dataset>/<group>/<ingest_id>/` and the label registry under `<stage>/mermaid-ic-datasets/pool/<dataset>/_labels/<ingest_id>/`. This is the [cache layout](../segdata-spec/README.md#cache-layout).

```bash
uv run --package segdata-etl segdata pool ingest <dataset> --stage-dir <stage> ...
uv run --package segdata-etl segdata promote --stage-dir <stage> --pool <dataset>
```

Flags on every `pool ingest <dataset>`:

| Flag | Default | Effect |
|---|---|---|
| `--stage-dir` | none (required) | Local directory the parts are staged in. Pass the same directory to `promote --pool`. |
| `--workers` | 16 | Concurrent S3 requests. The Hugging Face ingests accept the flag and do not use it. |
| `-v`, `--verbose` | off | Debug logging. |

Each dataset:

| Dataset | Flags | Source | Group | Plan file |
|---|---|---|---|---|
| `mermaid` | `--annotation-date-cutoff YYYY-MM-DD` (required): keep annotations with `updated_on` on or before that date (UTC); the whole day is included. `--annotations-uri` (default `s3://coral-reef-training/mermaid/mermaid_confirmed_annotations.parquet`). `--taxonomy-version` and `--taxonomy-manifest-sha256` (required): pin of the `mermaid-benthic` taxonomy. `--cache-dir` (default `outputs/segdata-cache`): local cache for the taxonomy and the fetched pool part and registry; the stage directory is read first. | Images `mermaid/<image_id>.png`, else `.jpg`, in `coral-reef-training`. | `mermaid` for every image. | `copies.jsonl` |
| `catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals`, `benthos_yuval` | `--taxonomy-version` and `--taxonomy-manifest-sha256` (required): pin of the `mermaid-benthic` taxonomy. `--cache-dir` (default `outputs/segdata-cache`): where the taxonomy and the family's label registry are synced. `--ingest-bucket` (default `dev-datamermaid-sm-sources`): bucket that holds the ingest prefix. | The prefix `external_validation_datasets/<dataset>/`. | Catlin: the region. Moorea: the year. Pacific and Benthos: the site. | `copies.jsonl`; Benthos also `uploads.jsonl` for its masks |
| `coralscapes_v2` | `--revision` (default `8a4567b2fbec14882e09aebff63a7a1ca5e24dca`). `--taxonomy-version` and `--taxonomy-manifest-sha256` (required): pin of the `mermaid-benthic` taxonomy. `--cache-dir` (default `outputs/segdata-cache`): local cache for the taxonomy and the fetched pool parts and registry. | `josauder/coralscapesV2`, `instances` config. Licence `apache-2.0`. | The HF split: `train`, `validation` or `test`. | `uploads.jsonl` |
| `ucsd_mosaics` | `--revision` (default `6a6483841f8ee20bd7d8ee2aa760f10d1e9db704`). The taxonomy pin and `--cache-dir`, as for `coralscapes_v2`. | `josauder/UCSD-mosaics-mirror`. Licence CC BY-NC 4.0, under UC San Diego Library's copyright terms. | The `site` column, lowercased. Two sites that differ only by case raise `ValueError`. | `uploads.jsonl` |

`mermaid`, `catlin_seaview`, `moorea_labeled_corals` and `pacific_labeled_corals` are points datasets: a part holds `images.parquet` and `points.parquet`. `benthos_yuval`, `coralscapes_v2` and `ucsd_mosaics` are dense datasets: a part holds `images.parquet` and `stats/label_counts.parquet`, the mask pixels of each image and label with label 0 left out. A group keeps its source's case, as in the Catlin region `IND_CHA` and the Benthos site `CR_DoubleWreck`.

The plan files sit beside a part's tables, and `promote --pool` runs them. `copies.jsonl` lists one server-side copy per image whose key is new. `uploads.jsonl` lists staged files to upload. The external ingests plan each image as a copy from the ingest prefix to `images/<dataset>/<group>/<image_id>[~<crc8>].<ext>`. Benthos also stages each mask byte for byte at `<group>/<image_id>[~<crc8>]_mask.png`. The Hugging Face ingests stage each image and mask byte for byte under `<stage>/mermaid-ic-datasets/images/<dataset>/`, as `<group>/<stem>[~<crc8>].<ext>` and `<group>/<stem>[~<crc8>]_label.png`. A key has the `~<crc8>` suffix when the bytes of an image or mask the pool or the image store already holds changed; see [Changed bytes](#rules-every-ingest-follows). An image or mask whose key is already pooled is neither copied nor uploaded.

Each ingest exits 0 when every group's part is staged or reused, and 1 when a group lost every image. See [Rules every ingest follows](#rules-every-ingest-follows).

#### MERMAID ingest

The ingest reads the annotations parquet, then HEADs `mermaid/<image_id>.png`, else `.jpg`, for each image. It stages one part of group `mermaid`. An image whose source ETag equals its row in the group's pool index reuses that row with no read. The index holds every staged and published part of the group, each image taking its row from the newest part that holds it. For any other image the ingest reads the header, and the whole object when its ETag is multipart or it has no CRC64NVME checksum.

An image key is `<image_id>.<ext>`. Bytes equal to the pooled or stored object keep its key. Other bytes of an image that the pool or the image store already holds get the key `<image_id>~<first 8 hex digits of the CRC64NVME>.<ext>`, so a published object is never replaced. `copies.jsonl` lists one copy from `coral-reef-training` to `mermaid-ic-datasets` for each key that no published part of the group names and the image store does not hold with the probed bytes. The ingest does not copy an image.

The labels are the BA+GF pairs, named `BA::GF`. The trailing `::` stays when there is no growth form. The registry keeps every earlier label, so a pair keeps its `label_id`, even when no point uses it now. A new pair is numbered from the registry's highest id plus 1. The match uses the benthic attribute id and the growth form id. The registry records growth form names, so the earlier names are resolved to ids in the taxonomy the earlier registry pins, or in the ingest's taxonomy when it pins none; a name that taxonomy lacks raises `ValueError`. A renamed benthic attribute or growth form keeps its id and updates the `name`, `mermaid_benthic_attribute` and `mermaid_growth_form` columns, the registry's `renamable` columns.

The ingest needs the pinned `mermaid-benthic` taxonomy, and refuses a pin that is not published in `mermaid-ic-datasets` (`PublishRefused`), even when `--cache-dir` already holds it. It refuses with `ValueError`, naming the ids, a label whose benthic attribute id or non-empty growth form id is not in the taxonomy. It records the pin on the label registry.

A MERMAID version is a points dataset. [MERMAID feature set](#mermaid-feature-set) attaches its feature vectors after the version is promoted.

#### Ingested external and Hugging Face datasets

The external and Hugging Face ingests need the pinned `mermaid-benthic` taxonomy, and refuse a pin that is not published in `mermaid-ic-datasets`, even when `--cache-dir` already holds it. They map the labels with the curated CSVs in `segdata_etl/label_maps/curated/`. Each curated target is looked up in the taxonomy, ignoring case. A target that is found takes the taxonomy's canonical name and its `mermaid_benthic_attribute_id`. A target that is not found keeps its curated value, with a null id. The registry records the taxonomy pin and, for the label mapping, its `path`, `git_ref` and `n_unresolved` (the count of targets with no taxonomy match).

A curated CSV has one key for the whole file, set by how the dataset is ingested, not by whether it has masks. The Hugging Face ingests (`coralscapes_v2`, `ucsd_mosaics`) key it by `label_id`, with a unique id in every row whose `name` must match the dataset's vocabulary. The ingests that read an ingest prefix (`catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals` and `benthos_yuval`) key it by lowercased `name`, and its rows have an empty `label_id`. Loading a file with mixed or wrong keys fails. The label ids are the dataset's own: the ids in `classes.json` of an ingest prefix, or the ids of the Hugging Face vocabulary.

The ingests of an ingest prefix read `manifest.json` and the other files that `segdata ingest` wrote. An ingest raises `ValueError` when the manifest is not the shape `segdata ingest` writes, or when its `dataset_name` or `s3.prefix` does not match the dataset. The message says to re-run `segdata ingest <name>`. The bucket is not compared. The part's `source` has type `ingest-prefix` and records the citation and licence from the ingest manifest. The release-level drops in the manifest's `ingestion.dropped` belong to no part. When that map is not empty, the label registry records them as `dropped`, and the ingest_id of each part it stages as `parts`. A version that selects exactly those parts adds the drops to its `stats.dropped`; see [Build a version from a selection](#build-a-version-from-a-selection).

Each image and each Benthos mask is keyed through its group's pool index: bytes equal to the pooled row keep its key, and changed bytes of an image or mask that the pool or the image store holds get the `~<crc8>` suffix. The Hugging Face ingests key each image and mask the same way.

Each Benthos mask must pass the dense check (`label_pixel_counts` in `hf_dense.py`) and list exactly the labels of its tile's ingested rows. The first mask that fails stops the whole ingest with a `ValueError` before anything is staged. The Hugging Face ingests drop such an image as `mask_invalid` instead.

The Hugging Face ingests fail when no file in the pinned revision matches the shard pattern, and when a `.parquet` under the shard directory does not match it. The shard directory is `instances/` for `coralscapes_v2` and `data/` for `ucsd_mosaics`.

The `stats.dropped` of each part counts what the ingest left out of that group. The version that `version build` stages sums them. The `image_unreadable_header` key is recorded for every group, even when it is 0:

| Dataset | Key | Count |
|---|---|---|
| `mermaid` | `annotation_after_cutoff` | Annotations updated after the cutoff. |
| `mermaid` | `image_deleted_at_source` | Images with neither a `.png` nor a `.jpg` object. |
| `mermaid` | `points_of_deleted_images` | Points of those images. |
| `mermaid` | `image_unreadable_header` | Images whose size cannot be read from the header. |
| `catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals`, `benthos_yuval` | `image_unreadable_header` | Images whose header cannot be read. Their points are dropped too. |
| `catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals` | `points_out_of_bounds` | Point rows outside their image. Recorded only for a group that lost a point. |
| `catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals` | `all_points_out_of_bounds` | Images whose every point is outside them; the image is neither in the part nor copied. Recorded only for a group that lost such an image. |
| `coralscapes_v2`, `ucsd_mosaics` | `image_unreadable_header` | Rows whose image is not a JPEG or PNG with a readable size, or whose mask is not a PNG. |
| `coralscapes_v2`, `ucsd_mosaics` | `mask_invalid` | Rows whose mask cannot be decoded, differs in size from the image, is not single-channel, or holds an id outside the vocabulary. |

#### MERMAID feature set

`segdata features attach` stages the feature vectors of a published `mermaid` version, and `segdata promote` publishes them. The vectors are the pyspacer feature vectors that the MERMAID platform keeps beside each image, `s3://coral-reef-training/mermaid/<image_id>_featurevector`. Pass that path as the source template:

```bash
uv run --package segdata-etl segdata features attach mermaid \
  --version <v> --manifest-sha256 <sha> \
  --family <family> \
  --source-template 's3://coral-reef-training/mermaid/{image_id}_featurevector' \
  --extractor-spec <spec.json> --stage-dir <stage>
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset mermaid --version <v>
```

The flags, the extractor spec and the checks are in [Attach a feature set](#attach-a-feature-set). An image under a `~<crc8>` key gets its feature vector at `<image_id>~<crc8>.featurevector`, so the vector of replaced bytes never takes the key of the earlier vector. A vector that no longer covers its image's points moves to a point-hashed key; see [Phases](#phases).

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

`promote` also takes `--workers` (default 16) and `-v`, `--verbose`.

A staged version has one of three shapes:

- A version with `copies.jsonl`, which names every key in `images.parquet` and plans server-side copies of its images from S3. A version that stages `uploads.jsonl` is refused with `PublishRefused`: only pool parts upload. `promote` writes every image and mask in the `INTELLIGENT_TIERING` storage class; tables and the manifest keep the bucket default.
- A version whose `copies.jsonl` leaves some keys unnamed. An unnamed key is carried: its image is already published. `promote` accepts carried keys only when the version has a parent on the same image store.
- A tables-only version, with no `copies.jsonl`. Every key is carried.

A schema version 3 version resolves from the pool and has no parent; see [Build a version from a selection](#build-a-version-from-a-selection) for what `promote` checks.

The version folder can also hold feature sets, one folder for each family under `features/`. Each one is a unit of its own; see [Feature sets in promote](#feature-sets-in-promote).

`promote` writes in this order:

1. Preflight, before any write. It checks the staged tables against `manifest.json`, and refuses a manifest whose `stats.n_images` is 0. It checks that `copies.jsonl`, when staged, names each image key in `images.parquet` at most once and no other key, with the same size and checksums. Every key that no plan names is carried. For a version with carried keys, it checks that a published parent has the same image store, then HEADs each carried key in the dataset bucket: each must exist with the row's ETag, size and CRC64NVME. It refuses a version whose `manifest.json` is already in the bucket with other bytes. When the manifest pins a taxonomy, it refuses the version unless that taxonomy's `manifest.json` is in the bucket with the pinned sha256. It then HEADs every planned destination key: each image and mask key, and each table key under `datasets/<dataset>/<version>/`. It refuses when a key already exists with a different ETag, size or CRC64NVME, and names up to five such keys. A key that exists with a matching fingerprint passes, so a rerun after a partial failure completes. The feature-set checks are under [Feature sets](#feature-sets-in-promote).
2. The images: server-side copies for `copies.jsonl`. A tables-only version writes none, and a carried key is never written.
3. The tables.
4. `manifest.json`.
5. Each staged feature set, in family order (see below).

Every write is write-once. A key that already holds the planned content counts as done, and other content stops the run with `ObjectConflict`. A version is visible only when its `manifest.json` exists. If `promote` stops, run it again: it continues from the objects already written.

A unit whose `manifest.json` is already published with the staged bytes is done, and `promote` skips it. A rerun therefore writes only what is left, for example the feature sets after the dataset. A unit published with other bytes is refused. When every staged unit is already published, `promote` refuses the version as already published.

#### Feature sets in promote

Each `features/<family>/` folder is a feature set. `promote` refuses a family folder that has no `manifest.json`, because the stage stopped before the set was complete. `segdata_spec.stage.stage_feature_set` wrote it and already checked the index against the version (see the [segdata-spec README](../segdata-spec/README.md#feature-sets)). A stage can hold feature sets without the dataset files: `promote` then reads the dataset manifest from the bucket, and refuses when the version is not published.

Preflight refuses, before any write, when:

- The set manifest pins another dataset manifest than the staged one, or than the published one when no dataset is staged.
- `index.parquet` differs from its entry in the set manifest (`ChecksumMismatch`).
- A line of the family's `copies.jsonl` names a key that is not in the index, names a key twice, names a bucket other than `mermaid-ic-datasets`, or differs from its index row in ETag, size or CRC64NVME.
- An index key that no line names is not already in `mermaid-ic-datasets` with its row's ETag, size and CRC64NVME. Such a key is carried, as a carried image is.
- The family's `_extractor_spec.json` is already in the bucket and names another extractor than the set manifest: `ExtractorMismatch`, listing each differing identity field. Stage the set under a new family name instead.
- A planned vector key or the index key already holds other content.

For each set, `promote` claims the family with `segdata_spec.features.claim_extractor`, which writes `_extractor_spec.json` from the set manifest's extractor. It then copies the vectors in the `STANDARD` storage class, puts `index.parquet`, and puts the set's `manifest.json` last.

## Attach a feature set

`segdata features attach` stages feature vectors that already exist as a feature set of a published dataset version. `segdata promote` then publishes the set. An image whose file already exists in the family, at `features/<store>/<family>/<image_id>[~<crc8>].featurevector` in `mermaid-ic-datasets` (`~<crc8>` is the suffix of an image key that has one), adopts that file when it covers the image's points. A file that covers all but some of them moves the image to a point-hashed key (see [Point-hashed keys](#point-hashed-keys)). Every other image's vector is copied in from the source that the template names. The layout of a feature set is in the [segdata-spec README](../segdata-spec/README.md#feature-sets). Use it for a published version that has no feature set for the family, such as a `mermaid` version. The command is in `segdata_etl/features.py`, and the shared gathering code in `segdata_etl/common/featurevector.py`.

```bash
uv run --package segdata-etl segdata features attach <dataset> \
  --version <v> --manifest-sha256 <sha> \
  --family <family> --source-template <s3://bucket/key-template> \
  --extractor-spec <spec.json> --stage-dir <stage>
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset <dataset> --version <v>
```

The command syncs the version's tables (not its images) to `--cache-dir` and writes nothing to S3. It reads the sources, the family files and the family's `_extractor_spec.json`. It refuses a dirty or unpushed git tree before any S3 call, and records the command line in the set's manifest as its ETL provenance.

| Flag | Default | Effect |
|---|---|---|
| `dataset` | required | Published dataset name. |
| `--version`, `--manifest-sha256` | required | Pin of the published version. The command stops with `PinMismatch` when the published manifest differs. |
| `--family` | required | Feature family, a lowercase key segment. Published sets are add-only, so a corrected set needs a new family. |
| `--source-template` | required | `s3://bucket/key` template that names the source vector of each image that adopts no family file. |
| `--extractor-spec` | required | JSON file with `class_path`, `crop_size`, `feature_dim`, `weights_uri` and `weights_sha256`. |
| `--stage-dir` | required | Local directory the set is staged in, under the version's folder. Pass the same directory to `promote`. |
| `--allow-missing` | off | Leave out of the set an image that has neither a family file nor a template source. Without it, such images stop the command. |
| `--workers` | 16 | Concurrent S3 requests. |
| `--cache-dir` | `outputs/segdata-cache` | Local cache for the synced tables. |
| `-v`, `--verbose` | off | Debug logging. |

### Source template

The template is a Python format string. Its fields are the `images.parquet` row's `image_id`, `key` and `group`, plus every key of the row's `attrs` JSON; a field that is none of these stops the command before any source call. The template is resolved only for images that adopt no family file. Fields must be plain names (no positional, indexed or dotted fields), and the result must be an `s3://bucket/key` URI. A template that resolves two of those images to the same source object is refused.

| Source | Template |
|---|---|
| MERMAID | `s3://coral-reef-training/mermaid/{image_id}_featurevector` |

CoralNet has no template source. mermaid-classifier's `scripts/build_feature_set.py` writes CoralNet vectors straight into the family, so a CoralNet attach adopts every image's family file and never resolves the template. An image whose family file lacks points has no source at its point-hashed key: the attach stops, or leaves the image out with `--allow-missing`.

### Phases

1. Refuse a set that is already published or staged. Read the version's `images.parquet` and `points.parquet`; a version without `points.parquet` is refused.
2. Read the family's `_extractor_spec.json`, if it exists. Stop with `ExtractorMismatch` when it names another extractor.
3. HEAD each image's family file in `mermaid-ic-datasets`, and read the files that exist. A file that is readable, `feature_dim` wide and matches its HEAD, and covers every point of its image, is adopted: the image's template source is never called and nothing is copied for it. A file that lacks points of its image, and has no other problem, is not adopted: the image moves to its point-hashed key (below), and steps 3 to 5 apply there. Any other problem in the file is refused in step 5.
4. Resolve the template for the other images and HEAD their sources. Absent sources are collected. Without `--allow-missing` they stop the command, which names the count and the first ten image ids.
5. For each `images.parquet` group in turn, GET the vectors of that group's images, adopted files and template sources alike, guarded by the HEAD ETag, and verify them. Only one group's points are held in memory at a time.
6. Stage the set: `index.parquet` with adopted and copied files together, the set's `manifest.json`, and `copies.jsonl` with one write-once copy for each verified template source, guarded by the source ETag.

### What is verified

A vector is usable when it is a readable npz, its `feat` array is `feature_dim` wide, and it holds every `(row, col)` point that `points.parquet` lists for its image. An adopted file must also have the ETag, size and CRC64NVME of its bytes, as a copy must; its index row records them. A file without a CRC64NVME checksum is refused: writers put feature files with `ChecksumAlgorithm='CRC64NVME'`. The command reads all vectors and reports every refused vector, by source key and reason, in one error before it stages anything. A source that changes between its HEAD and its read stops the command with `SourceChanged`.

With `--allow-missing`, the images with neither a family file nor a source vector are counted in the set's `n_missing` and have no index row.

### Point-hashed keys

An image's base key is `features/<store>/<family>/<image_id>[~<crc8>].featurevector`. When the base file lacks points of its image, because the image has more points than when the file was written, the image's key becomes `<image_id>[~<crc8>]~p<digest>.featurevector`. `<digest>` is the first 8 hex digits of the sha256 of the image's distinct points, sorted by `(row, col)`, as one `<row>,<col>` line each: the points (1, 3) and (2, 4) hash `1,3\n2,4\n`. The key changes with the points and with nothing else. A file already at that key is adopted under the same checks; otherwise the template source is copied there. The base file stays in the family. A file that covers its image's points keeps the base key.

### Resume

`promote` resumes the set as it resumes a dataset: after a stop, run it again, and the copies already in place count as done. A staged set is never staged again; to restage it, delete its folder from the stage directory first. A rerun of `attach` with a new stage adopts the family files that an earlier promote copied.

## Dataset pool

The pool holds a family's tables as write-once per-group parts and an append-only label registry. A schema version 2 or 3 dataset version resolves its tables from them. The layout, the `ingest.json` models and the rules are in the [segdata-spec README](../segdata-spec/README.md#pool). The code is in `segdata_etl/pool/`.

The flow:

1. `segdata pool seed` stages the parts and the registry of a published or staged version. `segdata pool ingest <dataset>` stages them from the source instead: [Ingest CoralNet into the pool](#ingest-coralnet-into-the-pool) for CoralNet, and [Ingest a dataset into the pool](#ingest-a-dataset-into-the-pool) for the other datasets.
2. `segdata promote --pool <family>` publishes them.
3. `segdata version build` stages a version from the parts that a committed selection names.
4. `segdata promote --dataset` publishes that version.
5. `segdata pool verify-republish` compares its tables with the old version's.

No command in this section writes to S3 except `promote`.

### Rules every ingest follows

These rules hold for `pool seed` and for every `pool ingest`.

- **Registry.** The labels must extend the family's newest staged or published registry (the [registry rule](../segdata-spec/README.md#pool), with the `external_ids` and `renamable` settings of the family in `pool/families.py`), or the command raises `SchemaValidationError` and stages nothing. A family that `pool/families.py` does not list raises `ValueError`. The registry is compared only with the family's newest registry, and staged only when its content differs from it; an older registry with the same content does not stop a new one. It may record a taxonomy pin. `pool ingest mermaid` and the ingests of the external and Hugging Face datasets record the pin they map to, and `pool seed` records the pin of a version that has one. `pool ingest coralnet` records none. `version build` raises `ValueError` for an identity selection whose `taxonomy` differs from its registry's pin. A registry that records no taxonomy is not checked.
- **Registry parts and drops.** `pool seed` and the external ingests whose release records drops stage the registry after planning every part's ingest_id, and the registry records them as `parts` (group to ingest_id) and, for an external ingest, the release-level drops as `dropped`. The other ingests record neither. The registry is staged before any part. A version adds a registry's drops to its `stats.dropped` only when it selects exactly the registry's parts. A seeded part records no drops: `pool seed` stages it without `dropped`, and the seeded version's drops sit on the seed registry (`seed.dropped`). A version built from seeded parts that a later `pool ingest` reused, with that ingest's registry, counts only the drops recorded on its parts and on that registry.
- **Ingest ids.** A new part or registry whose ingest_id a staged or published part of its group, or registry of its family, already holds raises `ObjectExists`. The id repeats when the content reverts on the same UTC day to an older ingest that is not the newest. On a later day the id is new.
- **Dense parts.** A dense part holds `stats/label_counts.parquet` in place of `points.parquet`. `version build` of a dense selection takes the version's label counts from the parts.
- **Group names.** A group matches `[A-Za-z0-9][A-Za-z0-9._-]*` with no `..`, so it keeps its source's case. A family stays a lowercase key segment, `[a-z0-9][a-z0-9._-]*`, and so does an image store segment. A group that differs only by case from another group of the ingest, or from a staged or published group of the family, is refused with `ValueError`, because their folders collide on a case-insensitive disk. A streamed ingest stages the groups before the refused one; every other ingest stages nothing.
- **Emptied group.** When an ingest leaves a group with no image, or a points group with no point, it stages no part for that group, logs the group's drop counts at ERROR and exits 1. It goes on with the other groups. A group with an earlier published part keeps that part as its latest.
- **Pool index.** A group's index holds every staged and published part of the group, each image taking its row from the newest part (by `created_at`) that holds it. An ingest compares the bytes it probes with the index rows.
- **Changed bytes.** Every `pool ingest` (CoralNet, MERMAID, external and Hugging Face) stores an image or mask whose bytes changed, when the pool or the image store already holds that image or mask, under a key with the suffix `~<crc8>`, the first 8 hex digits of its CRC64NVME: `<id>~<crc8>.<ext>`, a mask `<group>/<id>~<crc8>_mask.png`, a Hugging Face mask `<group>/<stem>~<crc8>_label.png`. A suffixed key never replaces a published object. A curated build refuses an override of such an image, and `features attach` gives its feature vector the same suffix.

### Seed the pool from a version

```bash
uv run --package segdata-etl segdata pool seed --dataset <dataset> \
  --version <v> --manifest-sha256 <sha> --stage-dir <stage> --selection-out <selection.yaml>
```

`pool seed` reads the version's tables from `--stage-dir`, else syncs them (not the images) into `--cache-dir`. It stages one part per `images.parquet` group, with that group's image and point rows verbatim and in version order. For a dense version, a part holds the group's image rows and label counts instead. The labels go to the family's label registry, with the version's pin, its `stats.dropped`, its label mapping, its taxonomy pin and the ingest_id of every group's part, reused parts included. The command plans the parts' ingest_ids, stages the registry, then stages the parts at the planned time. Each part keeps the version's image store, so no image is copied. The source recorded on each part and on the registry has type `segdata-seed`, the version's S3 prefix as its URI and the manifest sha256 as its revision.

Before it stages anything, the command checks that the family is one `pool/families.py` lists (else `ValueError`, also with `--dry-run`), that every group is a group key segment and no group differs only by case from another or from a staged or published group of the family (else `ValueError`), and that the labels extend the family's newest staged or published registry under the family's rules (else `SchemaValidationError`). It refuses a dirty or unpushed git tree, a family that holds a staged or published part whose source is not a seed, since a seed would hide those parts, and a version of the same dataset dated before the one the family's newest registry was seeded from (`PublishRefused`, comparing the dates of the version names): seed oldest first. A version with the same date as that one is not refused. A part whose content, kind and image store equal its group's newest part, staged or published, is reused, not staged again; so is a registry whose content equals the family's newest registry. A registry's content includes its label mapping, seed, taxonomy pin, parts and `dropped`, so the same labels with another label mapping give a new registry.

| Flag | Default | Effect |
|---|---|---|
| `--dataset` | required | Dataset of the version to seed. |
| `--version`, `--manifest-sha256` | required | Pin of the version, staged or published. |
| `--stage-dir` | required | Local directory the parts are staged in. Pass the same directory to `promote --pool`. |
| `--cache-dir` | `outputs/segdata-cache` | Local cache for the synced version and fetched pool objects. The stage directory is read first. |
| `--family` | the version's image store | Pool family. Without it, the family is the segment of the version's `images/<segment>/` image store. When the store has another form, the flag is required and the command raises `ValueError` (`...; pass --family`) without it. |
| `--selection-out` | off | Write the pinned selection YAML that names every part and the registry, for `version build`. |
| `--dry-run` | off | Print each group, marking an invalid one `(invalid key segment)`, and stage nothing. Exits 1 when a group is invalid. Groups that differ only by case raise `ValueError`. |
| `-v`, `--verbose` | off | Debug logging. |

### Promote pool parts

Publishing is irreversible, as for a version. Get explicit approval before you run `promote`.

```bash
uv run --package segdata-etl segdata promote --stage-dir <stage> --pool <family>
```

`--version` does not apply with `--pool`. `promote --pool` publishes every part and registry staged under `pool/<family>/`, the label registries before the groups' parts. Each is a unit of its own: its images when its folder holds copy or upload plans, then its tables, then `ingest.json` last. Seeded parts hold no plans, so every image key is carried. A part from a `pool ingest` holds `copies.jsonl`, `uploads.jsonl` or both for its new keys, and carries the rest. A carried key must already be in the image store with the row's ETag, size and CRC64NVME.

Preflight refuses, before any write, when nothing is staged for the family, a folder has no `ingest.json`, an `ingest.json` names another family, group or ingest_id than its folder, a table differs from `ingest.json`, a unit is published with other `ingest.json` bytes, a carried image is absent or differs, a planned image key holds other content, or a part's table key already holds other bytes. A unit published with its staged `ingest.json` bytes is skipped, so a rerun writes only what is left. `promote --pool` does not check the registry rule; `pool seed` does.

### Build a version from a selection

```bash
uv run --package segdata-etl segdata version build --selection <selection.yaml> --stage-dir <stage>
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset <dataset> --version <v>
```

`version build` (`segdata_etl/pool/build.py`) stages a schema version 3 version of a points or a dense dataset. It refuses a dirty or unpushed git tree, and a selection file, or a file it names, that git does not track. With a clean tree, a tracked file matches `HEAD`, so the selection and its files must be committed at `HEAD`.

The selection resolves against the bucket, so promote its parts and registry first. The build fetches each selected part and the registry into `--cache-dir`, unless `--stage-dir` holds them, and verifies them. It resolves the tables (see [Pool](../segdata-spec/README.md#pool)). With `curate`, it applies the overrides, then the blacklist, and refuses with `ValueError` an override of an image whose key has a `~` suffix. With `label_mode: mapped`, it maps the registry's labels by the `label_mapping` snapshot and checks the targets against the `taxonomy` pin, which must be published (else `PublishRefused`). The CoralNet details are in [What a curated build does](#what-a-curated-build-does). It computes `stats/label_counts.parquet` from the points of a points version, and takes it from the parts of a dense version. It names the version as in [Stage directory, version name and publish guard](#stage-directory-version-name-and-publish-guard) and prints the `version:` and `manifest_sha256:` lines. Every image key is carried, so the version has no copy or upload plan.

The manifest records `pool`, `ingests`, `labels_ingest` (`{ingest_id, sha256}`: the registry's ingest_id and the sha256 of its `ingest.json`) and `selection`. The selection record holds the file's path relative to the repo root, the `HEAD` SHA, a sha256 and its policy. The sha256 covers the selection YAML and every file it names (`exclusions`, `curate.overrides`, `curate.blacklist`, `label_mapping.path`): it hashes one `<path>:<sha256 of the file>` line per file, sorted. Its `source` takes `type`, `citation` and `license` from the selection, `s3://mermaid-ic-datasets/pool/<family>/` as its URI and the selection sha256 as its revision. `stats.dropped` sums the parts' dropped counts, plus the registry's drops when the selected parts are exactly the parts the registry records in `parts` (a subset, or any other part, adds none): the seed's dropped counts for a seeded registry, else the registry's own `dropped`. A curated version records only the curation's drops. `label_mapping` comes from the registry for an identity selection, and from the snapshot for a mapped one. A mapped version records its `taxonomy` pin.

| Flag | Default | Effect |
|---|---|---|
| `--selection` | required | Committed selection YAML. |
| `--stage-dir` | required | Local directory the version is staged in. |
| `--cache-dir` | `outputs/segdata-cache` | Local cache for the fetched pool objects. The stage directory is read first. |
| `-v`, `--verbose` | off | Debug logging. |

The selection file is a `SelectionConfig` (`segdata_etl/pool/selection.py`). Unknown keys are refused.

| Key | Required | Value |
|---|---|---|
| `dataset` | yes | Dataset the version is staged as. |
| `family` | yes | Pool family to resolve from. |
| `kind` | yes | `points` or `dense`. A dense selection resolves masks and the parts' label counts. `curate` needs `points`. |
| `policy` | yes | `latest` or `pinned`. |
| `pinned` | no | Map of group to ingest_id; empty by default. Under `pinned`, an empty map resolves no part and `version build` refuses it. Under `latest`, it must be empty. |
| `labels_ingest` | under `pinned` | ingest_id of the label registry. Under `latest`, the newest published registry when absent. |
| `taxonomy` | under `mapped` | Taxonomy pin: `name`, `version`, `manifest_sha256`. Under `identity`, it must equal the pin that the registry records, when the registry records one; else `version build` raises `ValueError`. The manifest records it. |
| `label_mode` | yes | `identity` keeps the registry's labels. `mapped` maps them by `label_mapping` onto `taxonomy`. |
| `exclusions` | no | Repo-relative path of a known-exclusions CSV, in the format of [Known exclusions](#known-exclusions). |
| `curate` | no | `mapped` only: `overrides` and `blacklist`, the repo-relative paths of the annotation-overrides and image-blacklist parquets. |
| `label_mapping` | under `mapped` | `mapped` only: `path`, the repo-relative path of a label-mapping snapshot, and `sha256`, the sha256 of its bytes. A snapshot whose bytes differ raises `PinMismatch`. |
| `source` | yes | `type`, and optional `citation` and `license`. |

Every file the selection names must be tracked by git and clean.

- **`latest`** takes each group's published part with the newest `created_at`.
- **`pinned`** takes exactly the groups and ingest_ids in `pinned`. Each must be published, else `ManifestNotFound`.
- **`exclusions`** leaves out the group `s<source_id>` of each source of kind `rejected` or `content_error`. A source of kind `private`, `deleted` or `no_confirmed` keeps its latest ingest. A `pinned` selection that names an excluded group raises `ValueError`.

`promote --dataset` refuses a version 2 version and accepts a version 3 version once every part it names is published with the `ingest.json` bytes its ref pins and has the manifest's `kind` and `image_store`, its label registry is published with the `ingest.json` bytes that `labels_ingest.sha256` pins, and each image and mask key is in the image store with the row's ETag, size and CRC64NVME. It does not look for a parent.

### Compare a republished version

```bash
uv run --package segdata-etl segdata pool verify-republish --dataset <dataset> \
  --old-version <v> --old-manifest-sha256 <sha> \
  --new-version <v2> --new-manifest-sha256 <sha2> --stage-dir <stage>
```

The command reads each version from `--stage-dir`, else syncs its tables into `--cache-dir` (default `outputs/segdata-cache`). It prints one line per table that either version holds, out of `images.parquet`, `points.parquet`, `labels.parquet` and `stats/label_counts.parquet`:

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
