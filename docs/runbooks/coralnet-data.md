# Recreate and update the CoralNet data

This runbook takes you from an empty bucket, or an older scrape, to published CoralNet dataset versions that training pins. It has four stages:

1. `coralnet-scraper` downloads the public CoralNet sources to S3.
2. The `coralnet_build` Kedro pipeline builds the annotations table, the images table and the label names from that scrape.
3. The `coralnet_pool_ingest` Kedro pipeline stages the changed sources as parts of the dataset pool, and `segdata promote --pool coralnet` publishes them.
4. The `version_build` Kedro pipeline stages the `coralnet-raw` and `coralnet` dataset versions from committed selections, and `segdata promote --dataset` publishes each. `segdata taxonomy` stages the `mermaid-benthic` taxonomy that the curated version pins.

The package READMEs are the reference for flags, environment variables, exclusion kinds and exit codes; this page gives the order and links to them.

- [Before you start](#before-you-start)
- [Recreate the data from scratch](#recreate-the-data-from-scratch)
- [Update the data](#update-the-data)
- [Tune the request rate](#tune-the-request-rate)
- [Train on a published version](#train-on-a-published-version)
- [Publish CoralNet dataset versions](#publish-coralnet-dataset-versions)
- [When something fails](#when-something-fails)
- [Known gaps](#known-gaps)

## Before you start

- **AWS credentials.** Both packages use the default boto3 credential chain, for example `AWS_PROFILE`.
- **CoralNet login.** The scraper reads `CORALNET_USERNAME` and `CORALNET_PASSWORD` when both are set. Otherwise it prompts on the terminal. Only the scraper run logs in; `verify-existing` and `invalidate` read no credentials.
- **Environment.** Copy the CoralNet variables from `.env.example` into `.env`. Nothing loads `.env` for you, so export it in each shell before you run a command:

  ```bash
  set -a; source .env; set +a
  ```

  See the scraper's [environment variables](../../packages/coralnet-scraper/README.md#environment-variables) and the build's [environment variables](../../packages/segdata-etl/README.md#environment-variables).
- **Bucket.** Set `MERMAID_CORALNET_BUCKET` to the bucket that holds the scrape. The scraper and the build also read the dataset pool in `mermaid-ic-datasets`, so the credentials must read that bucket too.
- **Request rate.** The scraper sends requests without a rate limit unless you set one. To choose a limit, see [Tune the request rate](#tune-the-request-rate).
- **Dataset pool.** An image in the pool counts as present for the scraper, so a published image needs no scrape object. See [Pool images](../../packages/coralnet-scraper/README.md#pool-images).

Run every command from the repository root.

## Recreate the data from scratch

### Scrape CoralNet

1. Run the scraper:

   ```bash
   uv run --package coralnet-scraper coralnet-scrape
   ```

2. Read the failure summary at the end of the log. It lists the failed sources by error kind.
3. Check the exit code. 0 means every source downloaded or was skipped. 1 means a login failure, a failed source, or an uncaught error.

See [Run](../../packages/coralnet-scraper/README.md#run) for the flags, the failure kinds and the exit codes. If a source failed, go to [When something fails](#when-something-fails).

### Build the dataset

Pick a version tag for the run, for example `20261118_coralnet`. Then run both stages in one invocation:

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=coralnet_build --params=source_ids=all,version_tag=<run>
cd ../..
```

The run uploads its files to `etl-outputs/coralnet/<run>/` and refuses an existing key. To re-run one stage, or to build only some sources, see [Run](../../packages/segdata-etl/README.md#run).

Use an unused tag; see [Run](../../packages/segdata-etl/README.md#run).

### Check the build

1. Read the summary that each stage logs: the excluded sources from the annotations stage (it excludes a source with no `_complete.json` as `not_complete`), and the count per `header_status` from the images stage. Exclusions that [`known_exclusions.csv`](../../packages/segdata-etl/README.md#known-exclusions) lists are expected. Any other exclusion fails the run before it uploads, and the log prints rows to paste; add a row only when the exclusion is permanent, for example a source that is now private or deleted on CoralNet. To keep a complete source out until its data is checked, add it as `rejected` with the tracking issue in the reason.
2. Check that the run finished. A failed annotations stage stops the images stage. A failed stage leaves its local files under `outputs/coralnet-dataset/<run>/` and uploads nothing.
3. Confirm that `etl-outputs/coralnet/<run>/` in the bucket holds three files:
   - `coralnet_annotations_<run>.parquet`
   - `coralnet_id2name_<run>.json`
   - `coralnet_images_<run>.parquet`

See [Outputs](../../packages/segdata-etl/README.md#outputs) and [Check a build for completeness](../../packages/segdata-etl/README.md#check-a-build-for-completeness).

## Update the data

The scraper and the build count an image in the dataset pool as present, so the steps below take no extra flags after the first publish.

### Add new sources

Run the scraper without flags. It skips each source that has a `_complete.json` marker on S3, so it downloads new sources and finishes any source that is incomplete.

### Pick up new annotations or images in existing sources

The scraper skips complete sources, so it does not see changes to them. To pick up the changes:

1. List the sources whose live image count differs from the count in their marker. This deletes nothing:

   ```bash
   uv run --package coralnet-scraper coralnet-scrape invalidate --changed --dry-run
   ```

2. Check the sources in the `Would invalidate <n> sources` line, then delete their markers:

   ```bash
   uv run --package coralnet-scraper coralnet-scrape invalidate --changed
   ```

3. Run the scraper without flags. It redoes the invalidated sources. Image objects already on S3 are skipped.

`--changed` compares image counts only, so it does not see an annotation change that leaves the count the same. To redo specific sources, use `invalidate --source-ids <id>,<id>,...`. To redo every source, use `invalidate --all --yes`, which forces a full re-export of every source. Run each with `--dry-run` first. See [Resume](../../packages/coralnet-scraper/README.md#resume).

### Rebuild under a new version tag

After any scrape, build again with a version tag that you have not used before:

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=coralnet_build --params=source_ids=all,version_tag=<new-run>
cd ../..
```

The annotations and images stages read every source and every annotated image again. Then [publish new dataset versions](#publish-coralnet-dataset-versions) from the new run.

Use an unused tag; see [Run](../../packages/segdata-etl/README.md#run).

## Tune the request rate

Find the highest request rate at which CoralNet answers without 429s, retries or transport failures. The scraper has no rate limit by default.

1. Pick about 10 public sources of mid size (a few hundred to a few thousand images each) as a test set. Run the scraper on them into a scratch prefix with the default settings (no rate limit, default workers):

   ```bash
   MERMAID_CORALNET_PREFIX=scratch/rate-tuning uv run --package coralnet-scraper coralnet-scrape --source-ids <id>,<id>,...
   ```

   The run includes image traffic because the scratch prefix is empty. Before each further iteration, delete the scratch prefix from the bucket: a source with a marker is skipped, so deleting the prefix makes each run download the same sources again.
2. Read the [run report](../../packages/coralnet-scraper/README.md#run-report) at `s3://<bucket>/scratch/rate-tuning/_runs/<UTC time>-<short id>.json`. Note the `429` and 5xx counts, the `timeout` and `connection` counts under `transport.retries`, the failed sources, and `transport.mean_rate_per_s`.
3. If there is any 429, if retried requests exceed 1% of `transport.requests`, or if any source failed for a transport reason, set `--requests-per-second` to half the observed `transport.mean_rate_per_s`, which counts retries too. If timeouts dominate, also halve `--scraper-workers`. Repeat from step 1.
4. Stop at the first setting with no 429, retries under 1% of requests and no transport failures. Record it in the table below, and set the values in `.env`: `MERMAID_CORALNET_REQUESTS_PER_SECOND`, `MERMAID_CORALNET_SCRAPER_WORKERS` and, if you changed it, `MERMAID_CORALNET_EXPORT_WORKERS`.
5. Run this procedure again if a later run reports 429s or the circuit breaker stops it.

Results:

| Date | Requests per second | Scraper workers | Export workers | Run report path | Outcome |
|---|---|---|---|---|---|
| | | | | | |

## Train on a published version

Training pins a published `coralnet` version in `configs/data_config.yaml`. The sync downloads the version and resizes its images to 2048 px at sync time. See [Get the training datasets](training-datasets.md).

### Pin the version

1. Publish the version. See [Publish CoralNet dataset versions](#publish-coralnet-dataset-versions).
2. Set `version` and `manifest_sha256` of `datasets.coralnet` in `configs/data_config.yaml` to the pin that the `version_build` run printed for the curated version. The data config selects the groups of each split from `configs/splits/coralnet.csv`: `train: {use: [train, val]}` trains on the train and val groups, and `test: {use: [test]}` selects the test groups.
3. Regenerate the derived configs. See [Regenerate the derived configs](derived-configs.md).
4. Sync the cache. See [Get the data](training-datasets.md#get-the-data).

A new version changes model outputs (see [Experiments in AGENTS.md](../../AGENTS.md#experiments)). Run the evaluation, and put the metrics and the baseline they compare against in the PR.

### Add new sources to the splits

The split file `configs/splits/coralnet.csv` assigns each CoralNet group (`s<source_id>`) to `train`, `val`, `test` or `excluded`. A sync fails on any group of the pinned version that the file does not list. A group that is `excluded` stays in the version and is not used by a `use:` selection. To add sources:

1. Publish a `coralnet` version that holds them, and pin it.
2. Append rows to `configs/splits/coralnet.csv` by hand. This keeps existing train, val and test membership. Each row has `group` `s<id>`, the `source_id`, its `split`, and a `split_group` that is either a new id not used elsewhere or blank.
3. Run the `split_leakage` pipeline on the file against the new version. The full command is in [CoralNet split](../../packages/segdata-etl/README.md#coralnet-split).
4. Regenerate the derived configs. See [Regenerate the derived configs](derived-configs.md).

The `split_build` pipeline assigns every source again, so existing train, val and test membership changes, the test set included. Use it only to re-split on purpose. That changes model inputs, so it needs review. If you rebuild, copy `<out_dir>/coralnet.csv` and its meta over the committed files.

### Map new labels

The labels of a `coralnet` version are in its `labels.parquet`. The `version_build` pipeline fills them from the label-mapping snapshot that the curated selection names, a committed copy of the MERMAID LabelMapping API (`/v1/classification/labelmappings/?provider=CoralNet`). Rows are keyed by CoralNet label id, and the label registry names each id, so a label renamed in CoralNet still maps. A label that has no snapshot record, or a record with no target, has null MERMAID columns in `labels.parquet`, and training ignores their points (label 0 is the ignore index). To map them, add the missing rows in MERMAID and fill in the target of rows that have none. Then write a new snapshot, commit it, and update the selection's `label_mapping`; see [Write the curated selection](../../packages/segdata-etl/README.md#write-the-curated-selection).

The version's manifest records the mapping under `label_mapping`: the snapshot's path, commit, records digest and fetch time, the label count and the mapped count. A new snapshot can map differently from an older one, because the API answer changes. Compare the class set of the new run with the baseline run before you compare metrics.

### Duplicates in new sources

`image_blacklist.parquet` and `annotation_overrides.parquet` in `packages/segdata-etl/src/segdata_etl/datasets/coralnet/curate/data/` cover only the sources they were built from. Duplicates are removed only from the curated `coralnet` version, and only the images `image_blacklist.parquet` lists, so duplicate images in new sources stay. See the build's [Known gaps](../../packages/segdata-etl/README.md#known-gaps).

## Publish CoralNet dataset versions

This procedure takes a CoralNet build into the dataset pool in `s3://mermaid-ic-datasets/`, then publishes dataset versions from the pool: `coralnet-raw`, and a curated `coralnet` version whose labels a committed snapshot of the MERMAID LabelMapping API maps. The flags, the tables and the resume rules are in [CoralNet dataset versions](../../packages/segdata-etl/README.md#coralnet-dataset-versions).

### Preconditions

- A build run in `etl-outputs/coralnet/<run>/`. See [Build the dataset](#build-the-dataset). `coralnet_pool_ingest` takes it as the required `build_run`.
- A git checkout of this repository. Commit and push before you stage: every stage command refuses a tree with uncommitted changes to tracked files, and a HEAD that no remote branch contains. `promote` does not check the tree; it publishes what was staged. `coralnet_pool_ingest` checks this before it probes any image.
- The environment from [Before you start](#before-you-start). `coralnet_pool_ingest` requires `MERMAID_CORALNET_BUCKET` (it raises `ValueError` when unset) and reads `MERMAID_CORALNET_PREFIX`.
- AWS credentials that read the scrape bucket and `mermaid-ic-datasets`. `promote` also needs credentials that write `mermaid-ic-datasets`.
- Network access to `api.datamermaid.org`, for the taxonomy and for `kedro run --pipelines=coralnet_mappings_snapshot`.
- A local stage directory, `<stage>` below. Every pool ingest, `version_build` and `taxonomy` command writes there and nothing to S3. Use one stage directory for the whole procedure. It must be an absolute path; the `version_build` run takes it as `stage_dir`, and the reason is in [Ingest a dataset into the pool](../../packages/segdata-etl/README.md#ingest-a-dataset-into-the-pool).

`version_build` and `taxonomy` print `version:` and `manifest_sha256:`. Record both: they are the pin that the next step takes. `promote` publishes the version you staged, under the same name, so the pin of a staged version is the pin of the published one.

Publishing is irreversible: the bucket denies overwrite and delete. Get approval before each `promote`.

### Ingest the build into the pool

Run this step on an EC2 host in `us-east-1`, not a laptop. A full corpus reads far more than a laptop link carries. Run it from `packages/segdata-etl` in a checkout on that host:

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=coralnet_pool_ingest --params=build_run=<run>,source_ids=all,stage_dir=<stage>
cd ../..
```

`build_run` and `source_ids` are required; `source_ids` takes `all` or a quoted `;`-joined list. See [Ingest CoralNet into the pool](../../packages/segdata-etl/README.md#ingest-coralnet-into-the-pool).

The pipeline compares each source with its group's pool index, which holds every staged and published part of the group. It reuses each index row whose image is unchanged or gone from the scrape, and probes the rest with a HEAD, plus a full read of each original that is multipart or has no CRC checksum. It stages one part, with `copies.jsonl`, for each source whose content changed, and the label registry when it changed. No image is copied and nothing is written to S3. `workers` sets the concurrency.

Check the log: it names each source's part as `staged` or `unchanged`. An `EmptiedGroups` error means at least one source was left with no image or no point; it names the source and its drop counts. No new part is staged for it. A group with an earlier published part keeps that part as its latest, so `latest` selections still resolve it. The other sources are staged.

The probe results are checkpointed under `<stage>/checkpoints/`. If the run stops, run the same command again with the same `stage_dir`: it probes only the images the checkpoint lacks. See [Resume an ingest](../../packages/segdata-etl/README.md#resume-an-ingest).

### Publish the pool parts

```bash
uv run --package segdata-etl segdata promote --stage-dir <stage> --pool coralnet
```

`promote --pool` writes the label registry first, then, part by part, copies the part's planned originals into `s3://mermaid-ic-datasets/images/coralnet/` and writes its tables and `ingest.json`. See [Promote pool parts](../../packages/segdata-etl/README.md#promote-pool-parts).

After this step, the scrape originals of the published images can be deleted. See [Delete scrape originals](../../packages/segdata-etl/README.md#delete-scrape-originals).

### Build and publish coralnet-raw

`configs/datasets/coralnet-raw.yaml` is the committed raw selection. Stage the version, and record the pin it prints:

```bash
cd packages/segdata-etl
KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=version_build \
  --params=selection=configs/datasets/coralnet-raw.yaml,stage_dir=<stage>
cd ../..
```

`selection` is relative to the repository root, although the command runs from `packages/segdata-etl`.

Then publish it:

```bash
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset coralnet-raw --version <raw>
```

### Publish the taxonomy

The curated selection pins a `mermaid-benthic` taxonomy version, and the `version_build` pipeline checks each mapped benthic attribute id and growth form id against it, so publish one before you write the selection. A taxonomy that lacks an id the snapshot maps stops the `version_build` run: stage and publish a newer one. Stage it, and record the pin it prints:

```bash
uv run --package segdata-etl segdata taxonomy --stage-dir <stage>
```

Then publish it under the same name:

```bash
uv run --package segdata-etl segdata promote --stage-dir <stage> --taxonomy mermaid-benthic --version <tax>
```

The `version_build` pipeline refuses a taxonomy pin that is only staged. See [Taxonomy snapshot](../../packages/segdata-etl/README.md#taxonomy-snapshot).

### Build and publish the curated version

1. Write the label-mapping snapshot `configs/datasets/coralnet/label_mappings_<YYYYMMDD>.json` and the curated selection `configs/datasets/coralnet.yaml`, which names it, then commit and push both. The steps and the YAML are in [Write the curated selection](../../packages/segdata-etl/README.md#write-the-curated-selection). To reuse a selection that is already committed with a snapshot that still maps every label you need, skip this step.
2. Stage the curated version from the same published pool state as the raw version:

   ```bash
   cd packages/segdata-etl
   KEDRO_DISABLE_TELEMETRY=1 uv run --package segdata-etl kedro run --pipelines=version_build \
     --params=selection=configs/datasets/coralnet.yaml,stage_dir=<stage>
   cd ../..
   ```

   The build applies `annotation_overrides.parquet`, then `image_blacklist.parquet`, both package data in `packages/segdata-etl/src/segdata_etl/datasets/coralnet/curate/data/`, and maps the labels from the snapshot. It reads no API. Its manifest records the snapshot's path, digest, fetch time and commit, and the taxonomy pin.
3. Publish it:

   ```bash
   uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset coralnet --version <curated>
   ```

`promote --dataset` publishes a version only when every part it names and its label registry are published with the `ingest.json` bytes that the manifest pins. It HEAD-checks every image key first.

### Find the published versions

| What | Where |
|---|---|
| `coralnet-raw` version | `s3://mermaid-ic-datasets/datasets/coralnet-raw/<version>/` |
| `coralnet` curated version | `s3://mermaid-ic-datasets/datasets/coralnet/<version>/` |
| `coralnet` v1 (`cleaned_up_rerun` labels) | `s3://mermaid-ic-datasets/datasets/coralnet/20261124-cfc389d/` (manifest sha256 in `configs/data_config.yaml`) |
| Taxonomy | `s3://mermaid-ic-datasets/taxonomy/mermaid-benthic/<version>/` |
| Pool parts | `s3://mermaid-ic-datasets/pool/coralnet/s<source_id>/<ingest_id>/` |
| Label registry | `s3://mermaid-ic-datasets/pool/coralnet/_labels/<ingest_id>/` |
| Original images | `s3://mermaid-ic-datasets/images/coralnet/s<source_id>/<image_id>.jpg` or `.png`, or `<image_id>~<suffix>.<ext>` for an image whose bytes changed |
| Staged versions and parts | The same keys under `<stage>/mermaid-ic-datasets/` |

`coralnet@20261124-cfc389d` holds the labels the `cleaned_up_rerun` model trained on. Its manifest records `label_mapping.source = cleaned_up_rerun_json`. `configs/data_config.yaml` holds its pins. To reproduce that training set, pin that version.

Each version folder holds `manifest.json` and the tables. The `split_build` pipeline takes the `coralnet` and `coralnet-raw` pins, and requires both to list the same ingests; see [CoralNet split](../../packages/segdata-etl/README.md#coralnet-split).

### When a publish fails

| Failure | What to do |
|---|---|
| Exit 2 with a usage error, for example a missing `--stage-dir` | Fix the flags the message names. Nothing ran. |
| `FileNotFoundError: no git root holding uv.lock` | Run the command from a git checkout of this repository. |
| `PublishRefused: HEAD <sha> is not contained in any remote branch` | Push the branch and run again. An ingest rerun probes only the images the checkpoint lacks. |
| `PublishRefused: working tree has uncommitted changes to tracked files` | Commit or discard the changes and run again. |
| `PublishRefused: selection ... is not committed` or `selection input ... is not committed` (`version_build`) | Commit the selection and every file it names, push, and run again. |
| `PublishRefused: ... is already published in mermaid-ic-datasets` (`promote`) | That version or part is already in the bucket. With other bytes, nothing was written: pin the published version. With the same bytes (a rerun after a successful `promote`), there is nothing left to publish. |
| `PublishRefused: taxonomy ... is not published` | The taxonomy pin is only staged or cached. [Publish the taxonomy](#publish-the-taxonomy) first. |
| `RuntimeError: sources ... have no completion marker with a completed_at` (`coralnet_pool_ingest`) | A source in the build run has no `_complete.json`, or its marker has no `completed_at`. Nothing was staged. Get the source marked by the scraper and rebuild, or ingest with a `source_ids` list that leaves it out. |
| `coralnet_pool_ingest` raises `EmptiedGroups` | No new part is staged for the source. A group with an earlier published part keeps that part as its latest, so `latest` selections still resolve it. The other sources are staged. Read the logged drop counts; for `source_missing`, rescrape the source (`invalidate --source-ids <id>`, then the scraper), rebuild, and ingest again. |
| `ObjectExists` from `coralnet_pool_ingest` | The ingest stops. The label registry and the sources before this one are staged; the later sources are not. If the message names a reused ingest_id, the source's content reverted on the same UTC day to an older part of its group, or the new label registry took the ingest_id of an older registry: run the ingest again on a later UTC day with the same `stage_dir`, before you promote. Otherwise a staged file differs from what the run would write: stage again into a fresh `stage_dir`. |
| `SchemaValidationError` from `coralnet_pool_ingest` | The merged labels fail the label registry rule against the newest registry. Nothing was staged. Check the build's `coralnet_id2name_<run>.json` against the registry. |
| `SourceChanged` (`coralnet_pool_ingest`, or `promote --pool`) | An original was replaced between its HEAD and its read or copy. Run the ingest again, then promote. |
| `ObjectConflict` from `promote --pool` | A destination key under `images/coralnet/` holds an object with a different ETag, size or CRC64NVME than the plan. Find out what wrote it; `promote` does not replace it. |
| `PublishRefused: ... planned keys already hold other content` (`promote --pool`) | As for `ObjectConflict`, found in preflight. Nothing was written. |
| `PublishRefused: ... carried keys are absent ... or hold other content` (`promote`) | A reused image is not in the image store as its row records. Nothing was written. Publish the parts it comes from first. |
| `PublishRefused: ... is not published` (`promote --dataset`) | A part or the label registry the version names is not published. [Publish the pool parts](#publish-the-pool-parts) first. Nothing was written. |
| `PublishRefused: ... does not match its ref` (`promote --dataset`) | A part or the label registry in the bucket holds other `ingest.json` bytes than the manifest pins. Nothing was written. Build the version again from the published parts and registry. |
| `coralnet_pool_ingest` warns that images were dropped as `pooled_unindexed` | The image store holds those images but no part describes them, as when a `promote --pool` stopped after it copied images. Run `promote --pool` again, then `coralnet_pool_ingest` again. |
| `PublishRefused: ... is not staged` (`promote`) | The `--stage-dir`, `--dataset` or `--version` is wrong, or a staged file changed after staging. Stage the version again. |
| `ChecksumMismatch: staged table ... does not match its manifest` or `... is missing` (`promote`) | A staged file changed after staging. Stage the version again. |
| `PublishRefused: plan keys differ from images.parquet` (`promote`) | `copies.jsonl` names a key that is not in `images.parquet`, or names a key twice. Stage again. |
| `ManifestNotFound` from `version_build` | A pinned part, or the label registry, is not published. Publish it, or fix the selection. |
| `ValueError: pinned groups ... are excluded` (`version_build`) | A `pinned` selection names a group that its exclusions file leaves out. Remove the group from `pinned`. |
| `ValueError: overrides name images whose bytes changed since` (`version_build`) | An overridden image has a `~`-suffixed key: its bytes changed after the overrides were written. Check the image, then update or remove its override. |
| `PinMismatch: label mapping ... does not match its sha256` (`version_build`) | The snapshot's bytes differ from `label_mapping.sha256` in the selection. Recompute the sha256 of the committed snapshot and update the selection. |
| `ValueError` from `version_build` listing benthic attribute or growth form ids missing from the taxonomy | The snapshot maps a label to an attribute or growth form that the pinned taxonomy lacks. Nothing was staged. Stage and publish a newer taxonomy, then pin it in the selection. |
| `PinMismatch` | A pin's sha256 does not match the manifest in the store. Copy the pin again from the output of the command that published it. |
| `coralnet_mappings_snapshot` stops on a connection error or an HTTP error from `api.datamermaid.org` | The label mapping could not be fetched. No snapshot was written. Check network access, then run again. |
| HTTP or connection error from `api.datamermaid.org` (taxonomy) | Run again when the API answers. |
| `split_build` raises `ValueError: ... resolve from different ingests` | The curated and raw versions were built from different pool states. Build both again from the same published parts. |

## When something fails

| Failure | What to do |
|---|---|
| Scraper exit 1: `RuntimeError` or `HTTPError` traceback from the login | For `RuntimeError`, check `CORALNET_USERNAME` and `CORALNET_PASSWORD`. For `HTTPError`, check that CoralNet is up. Then run again. |
| Scraper exit 1: a source failed with `source_inaccessible:<reason>` | The source is missing or private on CoralNet. Running again does not help. The failure does not stop the run. |
| Scraper stopped with `Run stopped early: circuit_open` (exit 1) | CoralNet is likely down or rejecting requests, so the [circuit breaker](../../packages/coralnet-scraper/README.md#retries-and-circuit-breaker) stopped the run. By default the run first pauses 600 s (`--breaker-cooldown`) and probes the next source; it stops when the probe fails too. Failures such as `overview_forbidden` (HTTP 403) count toward the breaker. Wait, then check the transport tallies in the [run report](../../packages/coralnet-scraper/README.md#run-report). Run the same command again. If the tallies show 429 retries, lower `--requests-per-second`. |
| Scraper exit 1: a source failed with any other kind, except `verification_failed` | The source has no marker, so run the scraper again without flags. To retry only that source, add `--source-ids <id>`. |
| Scraper exit 1: a source failed with `verification_failed` | The log lists the [verification codes](../../packages/coralnet-scraper/README.md#verification). The source has no marker and its `_partial/` is discarded. Run the scraper again without flags. If the same codes repeat, check the source on CoralNet. |
| Scraper exit 1: a source failed with `pool_listing_failed` | The scraper could not list the source's images in `mermaid-ic-datasets`. Check that the credentials read that bucket, then run the same command again. The failure does not stop the run. |
| Scraper exit 1: a source failed with `overview_total_missing` | The source's overview page showed no "Total images" count. Check the source page on CoralNet, then run again. The source is retried on each run until it verifies. |
| Scraper stopped because CoralNet listed fewer sources than the previous run (exit 1, no run report) | Check that CoralNet lists the public sources. If the drop is real, run the scraper with `--allow-source-drop`. |
| Scraper run was killed or the machine stopped | Run the same command again. Finished stages and pages are kept in `_partial/`. |
| The annotations stage excluded a source with `annotations_missing` | Run the scraper again without flags, then rebuild. If the source has a marker, run `invalidate --source-ids <id>` first. |
| The annotations stage excluded a source with `image_list_missing` | Run `invalidate --source-ids <id>`, run the scraper without flags, then rebuild. |
| The annotations stage excluded a source with `labelset_missing` | Check the source on CoralNet. If it has no labels, the scraper writes no `labelset.csv` and the exclusion is expected. If it has labels, the labelset step failed (`labelset_failed` in the scraper summary): run `invalidate --source-ids <id>`, run the scraper without flags, then rebuild. |
| The annotations stage excluded a source with `csv_read_failed` | Rebuild first. If it repeats, run `invalidate --source-ids <id>`, run the scraper without flags, then rebuild. |
| The annotations stage excluded a source with `columns_missing` or `annotations_empty` | The CSV on S3 is bad, or, for `annotations_empty`, the source may have no annotations. Run `invalidate --source-ids <id>`, run the scraper without flags to export it again, then rebuild. |
| The annotations stage excluded a source with `image_list_incomplete` or `label_unnamed` | The source CSVs do not agree with each other. Run `invalidate --source-ids <id>`, run the scraper without flags, then rebuild. |
| The images stage reports `not_found` images that are neither pooled nor skipped by the scraper | The image object is in neither the scrape nor the dataset pool. Run `invalidate --source-ids <id>` for its source and run the scraper without flags to upload it, then rebuild. |
| A source fails `images_upload_failed` or `image_objects_missing` on every run, for the same few images | Check those image pages on CoralNet. If CoralNet cannot serve them, mark the source without them: `coralnet-scrape --skip-images <sid>:<id>,... --skip-reason "<why>" verify-existing --source-ids <sid>`. The marker records the images, and the build drops only them. |
| The images stage reports `s3_error` or `worker_exception` | Rebuild. `coralnet_pool_ingest` keeps such an image that the group's pool index holds, and drops it otherwise. |
| The images stage reports `corrupt` | The object on S3 is bad. Delete the corrupt image objects, run `coralnet-scrape invalidate --source-ids <id>`, then run `coralnet-scrape`. `invalidate` deletes the marker and `_partial/`, so the scraper runs the walk and the export again. Only the deleted images download again, because the image stage skips non-empty objects. `coralnet_pool_ingest` drops a `corrupt` image even when the pool index holds it, so fix the object and rebuild first. |

After a scrape, always rebuild under a new version tag.

## Known gaps

Duplicates are removed only from the curated `coralnet` version, and only the images `image_blacklist.parquet` lists. See the build's [Known gaps](../../packages/segdata-etl/README.md#known-gaps).
