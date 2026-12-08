# Recreate and update the CoralNet data

This runbook takes you from an empty bucket, or an older scrape, to published CoralNet dataset versions that training pins.

- [Before you start](#before-you-start)
- [Recreate the data from scratch](#recreate-the-data-from-scratch)
- [Update the data](#update-the-data)
- [Tune the request rate](#tune-the-request-rate)
- [Train on a published version](#train-on-a-published-version)
- [Publish CoralNet dataset versions](#publish-coralnet-dataset-versions)
- [When something fails](#when-something-fails)

## Before you start

- **CoralNet login.** The scraper reads `CORALNET_USERNAME` and `CORALNET_PASSWORD` when both are set. Otherwise it prompts on the terminal.
- **Environment.** Copy the CoralNet variables from `.env.example` into `.env`. Nothing loads `.env` for you, so export it in each shell before you run a command:

  ```bash
  set -a; source .env; set +a
  ```

  See the scraper's [environment variables](../../packages/coralnet-scraper/README.md#environment-variables) and the build's [environment variables](../../packages/segdata-etl/README.md#environment-variables).
- **Bucket.** Set `MERMAID_CORALNET_BUCKET` to the bucket that holds the scrape. The name is a site value; get it from a maintainer. The scraper and the build also read the dataset pool in `mermaid-ic-datasets`, so the credentials must read that bucket too.
- **Request rate.** The scraper sends requests without a rate limit unless you set one. To choose a limit, see [Tune the request rate](#tune-the-request-rate).

Run every command from the repository root.

## Recreate the data from scratch

### Scrape CoralNet

1. Run the scraper:

   ```bash
   uv run --package coralnet-scraper coralnet-scrape
   ```

2. Read the failure summary at the end of the log. It lists the failed sources by error kind.
3. Check the exit code. 0 means every source downloaded or was skipped. 1 means a login failure, a failed source, an uncaught error, the circuit breaker stopping the run, or a source listing that is empty or under 95% of the previous run's.

See [Run](../../packages/coralnet-scraper/README.md#run) for the flags, the failure kinds and the exit codes. If a source failed, go to [When something fails](#when-something-fails).

### Build the dataset

Pick a version tag for the run, for example `20261118_coralnet`. Then run both stages in one invocation:

```bash
uv run --package segdata-etl segdata build coralnet all --version-tag <run> --upload-to-s3
```

The step order and the flags of each step are in [Run](../../packages/segdata-etl/README.md#run).

Use an unused tag; see [Run](../../packages/segdata-etl/README.md#run).

### Check the build

1. Read the summary that each stage logs: the excluded sources from `build-annotations` (it excludes a source with no `_complete.json` as `not_complete`), and the count per `header_status` from `build-images`. Exclusions that [`known_exclusions.csv`](../../packages/segdata-etl/README.md#known-exclusions) lists are expected. Any other exclusion sets exit code 1 and prints rows to paste; add a row only when the exclusion is permanent, for example a source that is now private or deleted on CoralNet.
2. Check the exit code. Exit code 1 from `all` means at least one stage reported failures.
3. Confirm that `etl-outputs/coralnet/<run>/` in the bucket holds three files:
   - `coralnet_annotations_<run>.parquet`
   - `coralnet_id2name_<run>.json`
   - `coralnet_images_<run>.parquet`

See [Outputs](../../packages/segdata-etl/README.md#outputs) and [Check a build for completeness](../../packages/segdata-etl/README.md#check-a-build-for-completeness).

## Update the data

### Add new sources

Run the scraper without flags.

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

3. Run the scraper without flags.

`--changed` compares image counts only, so it does not see an annotation change that leaves the count the same. To redo specific sources, use `invalidate --source-ids <id>,<id>,...`. To redo every source, use `invalidate --all --yes`, which forces a full re-export of every source. Run each with `--dry-run` first. See [Resume](../../packages/coralnet-scraper/README.md#resume).

### Rebuild under a new version tag

After any scrape, build again with a version tag that you have not used before:

```bash
uv run --package segdata-etl segdata build coralnet all --version-tag <new-run> --upload-to-s3
```

Then [publish new dataset versions](#publish-coralnet-dataset-versions) from the new run.

## Tune the request rate

Find the highest request rate at which CoralNet answers without 429s, retries or transport failures.

1. Pick about 10 public sources of mid size (a few hundred to a few thousand images each) as a test set, with no objects under `s3://mermaid-ic-datasets/images/coralnet/s<id>/`. The scraper does not fetch pooled images, so a source that is already in the pool measures only page and export requests. Run the scraper on them into a scratch prefix with the default settings (no rate limit, default workers):

   ```bash
   MERMAID_CORALNET_PREFIX=scratch/rate-tuning uv run --package coralnet-scraper coralnet-scrape --source-ids <id>,<id>,...
   ```

   Before each further iteration, delete the scratch prefix from the bucket: a source with a marker is skipped, so deleting the prefix makes each run download the same sources again.
2. Read the [run report](../../packages/coralnet-scraper/README.md#run-report) at `s3://<bucket>/scratch/rate-tuning/_runs/<UTC time>-<short id>.json`. Note the `429` and 5xx counts, the `timeout` and `connection` counts under `transport.retries`, the failed sources, and `transport.mean_rate_per_s`.
3. If there is any 429, if retried requests exceed 1% of `transport.requests`, or if any source failed for a transport reason, set `--requests-per-second` to half the observed `transport.mean_rate_per_s`, which counts retries too. If timeouts dominate, also halve `--scraper-workers`. Repeat from step 1.
4. Stop at the first setting with no 429, retries under 1% of requests and no transport failures. The run report's `settings` records the values. Set them in `.env`: `MERMAID_CORALNET_REQUESTS_PER_SECOND`, `MERMAID_CORALNET_SCRAPER_WORKERS` and, if you changed it, `MERMAID_CORALNET_EXPORT_WORKERS`.
5. Run this procedure again if a later run reports 429s or the circuit breaker stops it.

## Train on a published version

Training pins a published `coralnet` version in `configs/data_config.yaml`. See [Get the training datasets](training-datasets.md).

### Pin the version

1. Publish the version. See [Publish CoralNet dataset versions](#publish-coralnet-dataset-versions).
2. Set `version` and `manifest_sha256` of `datasets.coralnet` in `configs/data_config.yaml` to the pin that `segdata version build` printed for the curated version.
3. Regenerate the derived configs. See [Regenerate the derived configs](derived-configs.md).
4. Sync the cache. See [Get the data](training-datasets.md#get-the-data).

### Add new sources to the splits

The split file `configs/splits/coralnet.csv` assigns each CoralNet group (`s<source_id>`) to `train`, `val`, `test` or `excluded`. A sync fails on any group of the pinned version that the file does not list. To add sources:

1. Publish a `coralnet` version that holds them, and pin it.
2. Append rows to `configs/splits/coralnet.csv` by hand. This keeps existing train, val and test membership. Each row has `group` `s<id>`, the `source_id`, its `split`, and a `split_group` that is either a new id not used elsewhere or blank.
3. Run `segdata split leakage` on the file against the new version. The full command is in [CoralNet split](../../packages/segdata-etl/README.md#coralnet-split).
4. Regenerate the derived configs. See [Regenerate the derived configs](derived-configs.md).

`segdata split build` assigns every source again, so existing train, val and test membership changes, the test set included. Use it only to re-split on purpose. That changes model inputs, so it needs review.

### Map new labels

A label that has no snapshot record, or a record with no target, has null MERMAID columns in `labels.parquet`, and training ignores their points (label 0 is the ignore index). To map them, add the missing rows in MERMAID and fill in the target of rows that have none. Then write a new snapshot, commit it, and update the selection's `label_mapping`; see [Write the curated selection](../../packages/segdata-etl/README.md#write-the-curated-selection).

A new snapshot can map differently from an older one, because the API answer changes. Compare the class set of the new run with the baseline run before you compare metrics.

### Duplicates in new sources

`image_blacklist.parquet` and `annotation_overrides.parquet` in `packages/segdata-etl/src/segdata_etl/datasets/coralnet/curate/data/` cover only the sources they were built from. Duplicates are removed only from the curated `coralnet` version, and only the images `image_blacklist.parquet` lists, so duplicate images in new sources stay. See the build's [Known gaps](../../packages/segdata-etl/README.md#known-gaps).

## Publish CoralNet dataset versions

This procedure takes a CoralNet build into the dataset pool in `s3://mermaid-ic-datasets/`, then publishes dataset versions from the pool: `coralnet-raw`, and a curated `coralnet` version whose labels a committed snapshot of the MERMAID LabelMapping API maps. The flags, the tables and the resume rules are in [CoralNet dataset versions](../../packages/segdata-etl/README.md#coralnet-dataset-versions).

### Preconditions

- A build run in `etl-outputs/coralnet/<run>/`. See [Build the dataset](#build-the-dataset). `pool ingest coralnet` ingests `20260623_nogit` unless you pass `--build-run`.
- A git checkout of this repository. Commit and push before you stage: every stage command refuses a tree with uncommitted changes to tracked files, and a HEAD that no remote branch contains.
- The environment from [Before you start](#before-you-start).
- AWS credentials that read the scrape bucket and `mermaid-ic-datasets`. `promote` also needs credentials that write `mermaid-ic-datasets`.
- Network access to `api.datamermaid.org`, for the taxonomy and for `pool snapshot-mappings coralnet`.
- A local stage directory, `<stage>` below. Use one stage directory for the whole procedure.

`version build` and `taxonomy` print `version:` and `manifest_sha256:`. Record both: they are the pin that the next step takes.

Publishing is irreversible: the bucket denies overwrite and delete. Get approval before each `promote`.

### Ingest the build into the pool

Run this step on an EC2 host in `us-east-1`, not a laptop. Run it from the repository root of a checkout on that host:

```bash
uv run --package segdata-etl segdata pool ingest coralnet --stage-dir <stage> --build-run <run>
```

Check the log: it names each source's part as `staged` or `unchanged`. Exit code 1 means at least one source was left with no image or no point; the log lists its drop counts.

If the run stops, run the same command again with the same `--stage-dir` and at the same commit: it probes only the images the checkpoint lacks. A rerun at another commit probes every image again. See [Resume an ingest](../../packages/segdata-etl/README.md#resume-an-ingest).

### Publish the pool parts

```bash
uv run --package segdata-etl segdata promote --stage-dir <stage> --pool coralnet
```

See [Promote pool parts](../../packages/segdata-etl/README.md#promote-pool-parts).

After this step, you can delete the scrape originals whose `image_id` the group's latest published part holds. See [Delete scrape originals](../../packages/segdata-etl/README.md#delete-scrape-originals).

### Build and publish coralnet-raw

`configs/datasets/coralnet-raw.yaml` is the committed raw selection. Stage the version, and record the pin it prints:

```bash
uv run --package segdata-etl segdata version build --selection configs/datasets/coralnet-raw.yaml --stage-dir <stage>
```

Then publish it:

```bash
uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset coralnet-raw --version <raw>
```

### Publish the taxonomy

The curated selection pins a `mermaid-benthic` taxonomy version, and `version build` checks each mapped benthic attribute id and growth form id against it, so publish one before you write the selection. Stage it, and record the pin it prints:

```bash
uv run --package segdata-etl segdata taxonomy --stage-dir <stage>
```

Then publish it under the same name:

```bash
uv run --package segdata-etl segdata promote --stage-dir <stage> --taxonomy mermaid-benthic --version <tax>
```

See [Taxonomy snapshot](../../packages/segdata-etl/README.md#taxonomy-snapshot).

### Build and publish the curated version

1. Write the label-mapping snapshot `configs/datasets/coralnet/label_mappings_<YYYYMMDD>.json` and the curated selection `configs/datasets/coralnet.yaml`, which names it, then commit and push both. The steps and the YAML are in [Write the curated selection](../../packages/segdata-etl/README.md#write-the-curated-selection).
2. Stage the curated version from the same published pool state as the raw version:

   ```bash
   uv run --package segdata-etl segdata version build --selection configs/datasets/coralnet.yaml --stage-dir <stage>
   ```
3. Publish it:

   ```bash
   uv run --package segdata-etl segdata promote --stage-dir <stage> --dataset coralnet --version <curated>
   ```

### The version behind `final_nov16_2026`

`final_nov16_2026` was trained from a pre-versioning cache that no published version reproduces exactly. The closest is `coralnet@20261124-cfc389d`: it applies the same name mapping, blacklist and overrides, but holds more annotations in the same sources. The 585 trained sources are its 500 train sources plus 85 that are now excluded. See [`configs/attestations/final_nov16_2026.yaml`](../../configs/attestations/final_nov16_2026.yaml) for every difference.

### When a publish fails

| Failure | What to do |
|---|---|
| Exit 2 with a usage error, for example a missing `--stage-dir` | Fix the flags the message names. Nothing ran. |
| `FileNotFoundError: no git root holding uv.lock` | Run the command from a git checkout of this repository. |
| `PublishRefused: HEAD <sha> is not contained in any remote branch` | Push the branch and run again. An ingest rerun probes only the images the checkpoint lacks. |
| `PublishRefused: working tree has uncommitted changes to tracked files` | Commit or discard the changes and run again. |
| `PublishRefused: selection ... is not committed` or `selection input ... is not committed` (`version build`) | Commit the selection and every file it names, push, and run again. |
| `PublishRefused: ... is already published in mermaid-ic-datasets` (`promote`) | That version or part is already in the bucket. With other bytes, nothing was written: pin the published version. With the same bytes (a rerun after a successful `promote`), there is nothing left to publish. |
| `PublishRefused: taxonomy ... is not published` | The taxonomy pin is only staged or cached. [Publish the taxonomy](#publish-the-taxonomy) first. |
| `RuntimeError: sources ... have no completion marker with a completed_at` (`pool ingest`) | A source in the build run has no `_complete.json`, or its marker has no `completed_at`. Nothing was staged. Get the source marked by the scraper and rebuild, or ingest with `--source-ids` that leave it out. |
| `pool ingest` exits 1 and logs `no image or no point left, no part staged` | No new part is staged for the source. A group with an earlier published part keeps that part as its latest, so `latest` selections still resolve it. The other sources are staged. Read the logged drop counts; for `source_missing`, rescrape the source (`invalidate --source-ids <id>`, then the scraper), rebuild, and ingest again. |
| `ObjectExists` from `pool ingest` | The ingest stops. The label registry and the sources before this one are staged; the later sources are not. If the message names a reused ingest_id, the source's content reverted on the same UTC day to an older part of its group, or the new label registry took the ingest_id of an older registry: run the ingest again on a later UTC day with the same `--stage-dir`, before you promote. Otherwise a staged file differs from what the run would write: stage again into a fresh `--stage-dir`. |
| `SchemaValidationError` from `pool ingest` | The merged labels fail the label registry rule against the newest registry. Nothing was staged. Check the build's `coralnet_id2name_<run>.json` against the registry. |
| `SourceChanged` (`pool ingest`, or `promote --pool`) | An original was replaced between its HEAD and its read or copy. Run the ingest again, then promote. |
| `ObjectConflict` from `promote --pool` | A destination key under `images/coralnet/` holds an object with a different ETag, size or CRC64NVME than the plan. Find out what wrote it; `promote` does not replace it. |
| `PublishRefused: ... planned keys already hold other content` (`promote --pool`) | As for `ObjectConflict`, found in preflight. Nothing was written. |
| `PublishRefused: ... carried keys are absent ... or hold other content` (`promote`) | A reused image is not in the image store as its row records. Nothing was written. Publish the parts it comes from first. |
| `PublishRefused: s3://mermaid-ic-datasets/pool/... is not published` (`promote --dataset`) | A part or the label registry the version names is not published. [Publish the pool parts](#publish-the-pool-parts) first. Nothing was written. |
| `PublishRefused: ... does not match its ref` (`promote --dataset`) | A part or the label registry in the bucket holds other `ingest.json` bytes than the manifest pins. Nothing was written. Build the version again from the published parts and registry. |
| `pool ingest` warns that images were dropped as `pooled_unindexed` | The image store holds those images but no part describes them, as when a `promote --pool` stopped after it copied images. Run `promote --pool` again, then `pool ingest` again. |
| `PublishRefused: .../manifest.json is not staged and <dataset> <version> is not published in mermaid-ic-datasets` (`promote --dataset`), or `.../manifest.json is not staged` (`promote` of a taxonomy) | The `--stage-dir`, `--dataset` or `--version` is wrong. Run again with the stage dir and the dataset and version that `version build` printed. |
| `PublishRefused: ...: staged file ... does not match the plan` (`promote --pool`) | A staged upload changed after staging. Stage again into a fresh `--stage-dir`. |
| `ChecksumMismatch: staged table ... does not match its manifest` or `... is missing` (`promote`) | A staged file changed after staging. Stage the version again. |
| `PublishRefused: plan keys differ from images.parquet` (`promote`) | `copies.jsonl` names a key that is not in `images.parquet`, or names a key twice. Stage again. |
| `ManifestNotFound` from `version build` | A pinned part, or the label registry, is not published. Publish it, or fix the selection. |
| `ValueError: pinned groups ... are excluded` (`version build`) | A `pinned` selection names a group that its exclusions file leaves out. Remove the group from `pinned`. |
| `ValueError: overrides name images whose bytes changed since` (`version build`) | An overridden image has a `~`-suffixed key: its bytes changed after the overrides were written. Check the image, then update or remove its override. |
| `PinMismatch: label mapping ... does not match its sha256` (`version build`) | The snapshot's bytes differ from `label_mapping.sha256` in the selection. Recompute the sha256 of the committed snapshot and update the selection. |
| `ValueError` from `version build` listing benthic attribute or growth form ids missing from the taxonomy | The snapshot maps a label to an attribute or growth form that the pinned taxonomy lacks. Nothing was staged. Stage and publish a newer taxonomy, then pin it in the selection. |
| `PinMismatch` | A pin's sha256 does not match the manifest in the store. Copy the pin again from the output of the command that published it. |
| `pool snapshot-mappings coralnet` stops on a connection error or an HTTP error from `api.datamermaid.org` | The label mapping could not be fetched. No snapshot was written. Check network access, then run again. |
| HTTP or connection error from `api.datamermaid.org` (taxonomy) | Run again when the API answers. |
| `segdata split build` raises `ValueError: ... resolve from different ingests` | The curated and raw versions were built from different pool states. Build both again from the same published parts. |

## When something fails

| Failure | What to do |
|---|---|
| Scraper exit 1: `RuntimeError` or `HTTPError` traceback from the login | For `RuntimeError`, check `CORALNET_USERNAME` and `CORALNET_PASSWORD`. For `HTTPError`, check that CoralNet is up. Then run again. |
| Scraper exit 1: a source failed with `source_inaccessible:<reason>` | The source is missing or private on CoralNet. Running again does not help. The failure does not stop the run. |
| Scraper stopped with `Run stopped early: circuit_open` (exit 1) | CoralNet is likely down or rejecting requests, so the [circuit breaker](../../packages/coralnet-scraper/README.md#retries-and-circuit-breaker) stopped the run. Wait, then check the transport tallies in the [run report](../../packages/coralnet-scraper/README.md#run-report). Run the same command again. If the tallies show 429 retries, lower `--requests-per-second`. |
| Scraper exit 1: a source failed with any other kind, except `verification_failed` | The source has no marker, so run the scraper again without flags. To retry only that source, add `--source-ids <id>`. |
| Scraper exit 1: a source failed with `verification_failed` | The log lists the [verification codes](../../packages/coralnet-scraper/README.md#verification). The source has no marker and its `_partial/` is discarded. Run the scraper again without flags. If the same codes repeat, check the source on CoralNet. |
| Scraper exit 1: a source failed with `pool_listing_failed` | The scraper could not list the source's images in `mermaid-ic-datasets`. Check that the credentials read that bucket, then run the same command again. The failure does not stop the run. |
| Scraper exit 1: a source failed with `overview_total_missing` | The source's overview page showed no "Total images" count. Check the source page on CoralNet, then run again. The source is retried on each run until it verifies. |
| Scraper stopped because CoralNet listed under 95% of the sources the previous run listed, or none (exit 1, no run report) | Check that CoralNet lists the public sources. If the drop is real, run the scraper with `--allow-source-drop`. |
| Scraper run was killed or the machine stopped | Run the same command again. Finished stages and pages are kept in `_partial/`. |
| `build-annotations` excluded a source with `annotations_missing` | Run the scraper again without flags, then rebuild. If the source has a marker, run `invalidate --source-ids <id>` first. |
| `build-annotations` excluded a source with `image_list_missing` | Run `invalidate --source-ids <id>`, run the scraper without flags, then rebuild. |
| `build-annotations` excluded a source with `labelset_missing` | Check the source on CoralNet. If it has no labels, the scraper writes no `labelset.csv` and the exclusion is expected. If it has labels, the labelset step failed (`labelset_failed` in the scraper summary): run `invalidate --source-ids <id>`, run the scraper without flags, then rebuild. |
| `build-annotations` excluded a source with `csv_read_failed` | Rebuild first. If it repeats, run `invalidate --source-ids <id>`, run the scraper without flags, then rebuild. |
| `build-annotations` excluded a source with `columns_missing` or `annotations_empty` | The CSV on S3 is bad, or, for `annotations_empty`, the source may have no annotations. Run `invalidate --source-ids <id>`, run the scraper without flags to export it again, then rebuild. |
| `build-annotations` excluded a source with `image_list_incomplete` or `label_unnamed` | The source CSVs do not agree with each other. Run `invalidate --source-ids <id>`, run the scraper without flags, then rebuild. |
| `build-images` reports `not_found` images that are neither pooled nor skipped by the scraper | The image object is in neither the scrape nor the dataset pool. Run `invalidate --source-ids <id>` for its source and run the scraper without flags to upload it, then rebuild. |
| A source fails `images_upload_failed` or `image_objects_missing` on every run, for the same few images | Check those image pages on CoralNet. If CoralNet cannot serve them, mark the source without them: `coralnet-scrape --skip-images <sid>:<id>,... --skip-reason "<why>" verify-existing --source-ids <sid>`. The marker records the images, and the build drops only them. |
| `build-images` reports `s3_error` or `worker_exception` | Rebuild. |
| `build-images` reports `corrupt` | The object on S3 is bad. Delete the corrupt image objects, run `coralnet-scrape invalidate --source-ids <id>`, then run `coralnet-scrape`. `segdata pool ingest coralnet` drops a `corrupt` image even when the pool index holds it, so fix the object and rebuild first. |
