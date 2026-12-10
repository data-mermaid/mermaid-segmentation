# Recreate and update the CoralNet data

This runbook takes you from an empty bucket, or an older scrape, to a published CoralNet dataset version that training pins.

- [Before you start](#before-you-start)
- [Recreate the data from scratch](#recreate-the-data-from-scratch)
- [Update the data](#update-the-data)
- [Tune the request rate](#tune-the-request-rate)
- [Train on a published version](#train-on-a-published-version)
- [Publish a CoralNet dataset version](#publish-a-coralnet-dataset-version)
- [When something fails](#when-something-fails)

## Before you start

- **CoralNet login.** The scraper reads `CORALNET_USERNAME` and `CORALNET_PASSWORD` when both are set. Otherwise it prompts on the terminal.
- **Environment.** Copy the CoralNet variables from `.env.example` into `.env`. Nothing loads `.env` for you, so export it in each shell before you run a command:

  ```bash
  set -a; source .env; set +a
  ```

  See the scraper's [environment variables](../../packages/coralnet-scraper/README.md#environment-variables) and the build's [environment variables](../../packages/segdata-etl/README.md#environment-variables).
- **Bucket.** Set `MERMAID_CORALNET_BUCKET` to the bucket that holds the scrape. The name is a site value; get it from a maintainer. The scraper and the build also read the image store `images/coralnet/` in `mermaid-ic-datasets`, so the credentials must read that bucket too.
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

### Build and publish the dataset

Follow [Publish a CoralNet dataset version](#publish-a-coralnet-dataset-version).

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

### Build a new version

After any scrape, [publish a new dataset version](#publish-a-coralnet-dataset-version).

## Tune the request rate

Find the highest request rate at which CoralNet answers without 429s, retries or transport failures.

1. Pick about 10 public sources of mid size (a few hundred to a few thousand images each) as a test set, with no objects under `s3://mermaid-ic-datasets/images/coralnet/s<id>/`. The scraper does not fetch images that the image store holds, so a source that is already there measures only page and export requests. Run the scraper on them into a scratch prefix with the default settings (no rate limit, default workers):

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

1. Publish the version. See [Publish a CoralNet dataset version](#publish-a-coralnet-dataset-version).
2. Set `version` and `manifest_sha256` of `datasets.coralnet` in `configs/data_config.yaml` to the pin that `segdata build coralnet` printed.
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

A label that has no LabelMapping record, or a record with no target, has null MERMAID columns in `labels.parquet`, and training ignores their points (label 0 is the ignore index). To map them, add the missing rows in MERMAID and fill in the target of rows that have none. Then build and publish a new version: the build fetches the live API and stores its answer as `label_mappings.json` in the version.

The API answer changes over time, so a new version can map differently from an older one. Compare the class set of the new run with the baseline run before you compare metrics.

### Duplicates in new sources

`image_blacklist.parquet` and `annotation_overrides.parquet` in `packages/segdata-etl/src/segdata_etl/datasets/coralnet/curate/data/` cover only the sources they were built from, so duplicate images in new sources stay. See the build's [Known gaps](../../packages/segdata-etl/README.md#known-gaps).

## Publish a CoralNet dataset version

This procedure stages one curated `coralnet` version from the scrape and publishes it to `s3://mermaid-ic-datasets/`. The flags and the build rules are in [CoralNet](../../packages/segdata-etl/README.md#coralnet).

### Preconditions

- A scrape in `MERMAID_CORALNET_BUCKET`. See [Scrape CoralNet](#scrape-coralnet).
- A git checkout of this repository, committed and pushed. The build stages from any tree, but `publish` refuses a version staged from a tree with uncommitted changes to tracked files, or from a commit that no remote branch contains.
- The environment from [Before you start](#before-you-start).
- AWS credentials that read the scrape bucket and `mermaid-ic-datasets`. `publish` also needs credentials that write `mermaid-ic-datasets`.
- Network access to `api.datamermaid.org`, for the taxonomy and the label mappings.
- A local stage directory, `<stage>` below, as an absolute path. Use one stage directory for the whole procedure.

`build` and `taxonomy` print `version:` and `manifest_sha256:`. Record both: they are the pin that the next step takes.

Publishing is irreversible: the bucket denies overwrite and delete. Get approval before each `publish`.

### Publish the taxonomy

The build maps labels onto a published `mermaid-benthic` taxonomy and checks each mapped benthic attribute id and growth form id against it. Use the `taxonomy` pin of `configs/data_config.yaml`, or stage a newer one and record the pin it prints:

```bash
uv run --package segdata-etl segdata taxonomy --stage-dir <stage>
```

Then publish it under the same name:

```bash
uv run --package segdata-etl segdata publish --stage-dir <stage> --taxonomy mermaid-benthic --version <tax>
```

See [Taxonomy snapshot](../../packages/segdata-etl/README.md#taxonomy-snapshot).

### Stage the version

Run this step on an EC2 host in `us-east-1`, not a laptop. Run it from the repository root of a checkout on that host:

```bash
uv run --package segdata-etl segdata build coralnet --stage-dir <stage> \
  --taxonomy-version <tax> --taxonomy-manifest-sha256 <tax-sha> --source-ids all
```

`<tax>` and `<tax-sha>` are the taxonomy pin. To build some sources only, pass their ids joined by `;`, for example `--source-ids '3;12'`.

### Check the build

1. Read the exclusion summary in the log. Exclusions that [`known_exclusions.csv`](../../packages/segdata-etl/README.md#known-exclusions) lists are expected. The build excludes a source with no `_complete.json` as `not_complete`.
2. If the build stopped with `RuntimeError: sources not listed in known_exclusions.csv were excluded`, read the rows to paste in the log. Add a row only when the exclusion is permanent, for example a source that is now private or deleted on CoralNet. Otherwise fix the source; see [When something fails](#when-something-fails).
3. Read the `staged coralnet <version>: N images, dropped {...}` line. It counts the images and points dropped, by reason.

See [Check a build for completeness](../../packages/segdata-etl/README.md#check-a-build-for-completeness).

### Publish the version

```bash
uv run --package segdata-etl segdata publish --stage-dir <stage> --dataset coralnet --version <curated>
```

`<curated>` is the `version:` that the build printed. See [Publish a version](../../packages/segdata-etl/README.md#publish-a-version).

After this step, you can delete the scrape originals of the images that the published version holds. See [Delete scrape originals](../../packages/segdata-etl/README.md#delete-scrape-originals).

### The version behind `final_nov16_2026`

`final_nov16_2026` was trained from a pre-versioning cache that no published version reproduces exactly. The closest is `coralnet@20261124-cfc389d`: it applies the same name mapping, blacklist and overrides, but holds more annotations in the same sources. The 585 trained sources are its 500 train sources plus 85 that are now excluded. See [`configs/attestations/final_nov16_2026.yaml`](../../configs/attestations/final_nov16_2026.yaml) for every difference.

### When a build or publish fails

| Failure | What to do |
|---|---|
| Exit 2 with a usage error, for example a missing `--stage-dir` | Fix the flags the message names. Nothing ran. |
| `FileNotFoundError: no git root holding uv.lock` | Run the command from a git checkout of this repository. |
| `PublishRefused: ... was staged from a dirty tree` (`publish`) | Commit or discard the changes, push, then build again. Nothing was written. |
| `PublishRefused: ...: git sha ... is on no remote branch` (`publish`) | Push the commit and run `publish` again. |
| `PublishRefused: ... is already published in mermaid-ic-datasets` (`publish`) | That version is already in the bucket. With other bytes, nothing was written: pin the published version. With the same bytes (a rerun after a successful `publish`), there is nothing left to publish. |
| `PublishRefused: taxonomy ... is not published` | The taxonomy pin is only staged or cached. [Publish the taxonomy](#publish-the-taxonomy) first. |
| `RuntimeError: sources ... have no completion marker with a completed_at` (`build`) | A source has no `_complete.json`, or its marker has no `completed_at`. Nothing was staged. Get the source marked by the scraper, or build with `--source-ids` that leave it out. |
| `ValueError: MERMAID_CORALNET_BUCKET must be set to a non-empty S3 bucket name` (`build`) | Export the environment; see [Before you start](#before-you-start). |
| `ValueError: overrides carry label_ids [...] that no included labelset names` (`build`) | CoralNet relabeled those points after the overrides were written. Remove the named rows from `annotation_overrides.parquet`, or update them to a label the source's labelset holds. Nothing was staged. |
| `ValueError: overrides name images whose bytes changed since` (`build`) | An overridden image has a `~`-suffixed key: its bytes changed after the overrides were written. Check the image, then update or remove its override. |
| `ValueError` from `build` listing benthic attribute or growth form ids missing from the taxonomy | The LabelMapping API maps a label to an attribute or growth form that the pinned taxonomy lacks. Nothing was staged. Stage and publish a newer taxonomy, then build with its pin. |
| `ValueError: the image store holds more than one key for images` (`build`) | The scrape original of an image is gone, and the image store holds that image under more than one key. Nothing was staged. Restore the original: copy the newest published key for that image back to its `attrs.source_key` in the scrape bucket, then build again. Read both from the latest published `coralnet` version's `images.parquet`: the newest key is the row's `key`. |
| `SourceChanged` (`build` or `publish`) | An original was replaced between its HEAD and its read or copy. Build again, then publish. |
| `ObjectConflict` from `publish` | A destination key under `images/coralnet/` holds an object with a different ETag, size or CRC64NVME than the plan. Find out what wrote it; `publish` does not replace it. |
| `PublishRefused: ... planned keys already hold other content` (`publish`) | As for `ObjectConflict`, found in preflight. Nothing was written. Build again. |
| `PublishRefused: ... carried keys are absent ... or hold other content` (`publish`) | An image that the build found in the image store is not there as its row records. Nothing was written. Build again. |
| `PublishRefused: .../manifest.json is not staged and <dataset> <version> is not published in mermaid-ic-datasets` (`publish --dataset`), or `.../manifest.json is not staged` (`publish` of a taxonomy) | The `--stage-dir`, `--dataset` or `--version` is wrong. Run again with the stage dir and the dataset and version that `build` printed. |
| `PublishRefused: ...: staged file ... does not match the plan` (`publish`) | A staged upload changed after staging. Build again into a fresh `--stage-dir`. |
| `ChecksumMismatch: staged table ... does not match its manifest` or `... is missing` (`publish`) | A staged file changed after staging. Build again. |
| `PublishRefused: plan keys differ from images.parquet` (`publish`) | `copies.jsonl` names a key that is not in `images.parquet`, or names a key twice. Build again. |
| `PinMismatch` | A pin's sha256 does not match the manifest in the store. Copy the pin again from the output of the command that staged it. |
| HTTP or connection error from `api.datamermaid.org` (`build` or `taxonomy`) | Run again when the API answers. Nothing was staged. |

## When something fails

| Failure | What to do |
|---|---|
| Scraper exit 1: `RuntimeError` or `HTTPError` traceback from the login | For `RuntimeError`, check `CORALNET_USERNAME` and `CORALNET_PASSWORD`. For `HTTPError`, check that CoralNet is up. Then run again. |
| Scraper exit 1: a source failed with `source_inaccessible:<reason>` | The source is missing or private on CoralNet. Running again does not help. The failure does not stop the run. |
| Scraper stopped with `Run stopped early: circuit_open` (exit 1) | CoralNet is likely down or rejecting requests, so the [circuit breaker](../../packages/coralnet-scraper/README.md#retries-and-circuit-breaker) stopped the run. Wait, then check the transport tallies in the [run report](../../packages/coralnet-scraper/README.md#run-report). Run the same command again. If the tallies show 429 retries, lower `--requests-per-second`. |
| Scraper exit 1: a source failed with any other kind, except `verification_failed` | The source has no marker, so run the scraper again without flags. To retry only that source, add `--source-ids <id>`. |
| Scraper exit 1: a source failed with `verification_failed` | The log lists the [verification codes](../../packages/coralnet-scraper/README.md#verification). The source has no marker and its `_partial/` is discarded. Run the scraper again without flags. If the same codes repeat, check the source on CoralNet. |
| Scraper exit 1: a source failed with `pool_listing_failed` | The scraper could not list the source's images in the image store in `mermaid-ic-datasets`. Check that the credentials read that bucket, then run the same command again. The failure does not stop the run. |
| Scraper exit 1: a source failed with `overview_total_missing` | The source's overview page showed no "Total images" count. Check the source page on CoralNet, then run again. The source is retried on each run until it verifies. |
| Scraper stopped because CoralNet listed under 95% of the sources the previous run listed, or none (exit 1, no run report) | Check that CoralNet lists the public sources. If the drop is real, run the scraper with `--allow-source-drop`. |
| Scraper run was killed or the machine stopped | Run the same command again. Finished stages and pages are kept in `_partial/`. |
| The build excluded a source with `annotations_missing` | Run the scraper again without flags, then build again. If the source has a marker, run `invalidate --source-ids <id>` first. |
| The build excluded a source with `image_list_missing` | Run `invalidate --source-ids <id>`, run the scraper without flags, then build again. |
| The build excluded a source with `labelset_missing` | Check the source on CoralNet. If it has no labels, the scraper writes no `labelset.csv` and the exclusion is expected. If it has labels, the labelset step failed (`labelset_failed` in the scraper summary): run `invalidate --source-ids <id>`, run the scraper without flags, then build again. |
| The build excluded a source with `csv_read_failed` | Build again first. If it repeats, run `invalidate --source-ids <id>`, run the scraper without flags, then build again. |
| The build excluded a source with `columns_missing` or `annotations_empty` | The CSV on S3 is bad, or, for `annotations_empty`, the source may have no annotations. Run `invalidate --source-ids <id>`, run the scraper without flags to export it again, then build again. |
| The build excluded a source with `image_list_incomplete` or `label_unnamed` | The source CSVs do not agree with each other. Run `invalidate --source-ids <id>`, run the scraper without flags, then build again. |
| The build logs `source originals are missing; dropped image ids` | Those images are in neither the scrape nor the image store, and the version counts them as `source_missing`. Run `invalidate --source-ids <id>` for their source and run the scraper without flags to upload them, then build again. |
| A source fails `images_upload_failed` or `image_objects_missing` on every run, for the same few images | Check those image pages on CoralNet. If CoralNet cannot serve them, mark the source without them: `coralnet-scrape --skip-images <sid>:<id>,... --skip-reason "<why>" verify-existing --source-ids <sid>`. The marker records the images, and the build drops them as `skipped_by_scraper`. |
| The build logs images dropped as `image_unreadable_header` | The object on S3 is bad. Delete the bad image objects, run `coralnet-scrape invalidate --source-ids <id>`, then run `coralnet-scrape`, then build again. |
