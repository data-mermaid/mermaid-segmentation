# coralnet-scraper

Downloads public CoralNet sources (images, labelsets, annotations) to S3. Import package: `coralnet_scraper`; console script: `coralnet-scrape`.

## Scope

- **Does not own:** turning a scrape into the dataset versions that training reads. That is [`segdata-etl`](../segdata-etl/README.md).
- **End to end:** to recreate or update the CoralNet data, scrape through training, follow the [CoralNet data runbook](../../docs/runbooks/coralnet-data.md).
- **Image store:** The scraper reads the image store prefix `images/coralnet/s<source_id>/`, so it needs S3 read access to `mermaid-ic-datasets`. See [Images in the image store](#images-in-the-image-store).
- **Boundary:** A root `uv sync` does not install it.

## S3 layout

The object keys are the `object_key_*` helpers in `src/coralnet_scraper/s3_io.py`.

## Run

Run from the repository root. `uv run --package coralnet-scraper` installs the package and its dependencies on first use:

```bash
uv run --package coralnet-scraper coralnet-scrape
```

Run `coralnet-scrape --help`, `coralnet-scrape verify-existing --help` or `coralnet-scrape invalidate --help` for the flags and subcommands.

| Flag | Default | Effect |
|---|---|---|
| `--prune` | off | Deletes cannot be undone unless the bucket has S3 versioning enabled. It acts only on sources without a marker: read the `orphan_image_objects:<n>` [warning](#verification) in the source's marker, run `invalidate` for the source, then run with `--dry-run` before the real prune. |
| `--skip-images`, `--skip-reason` | none | Use them only after you have confirmed on CoralNet that the images cannot be fetched. |

`invalidate` changes state only. Run the plain command afterwards to download. It deletes the marker and `_partial/`, which cannot be undone unless the bucket has S3 versioning enabled. Run it with `--dry-run` first and check the sources it lists.

Failure codes are `FailureCode` in `src/coralnet_scraper/models.py`. Exit codes of the default run and `verify-existing` are in the docstrings of `main` and `_verify_existing` in `src/coralnet_scraper/scrape_coralnet_s3.py`. `invalidate` exits 0, or 1 with a traceback. A usage error exits 2.

### Retries and circuit breaker

The retry counts and thresholds are constants in `http.py`, `walker.py`, `exporter.py`, `images.py`, `session.py`, `batch_download.py` and `scrape_coralnet_s3.py` under `src/coralnet_scraper/`.

### Run report

`main` in `src/coralnet_scraper/scrape_coralnet_s3.py` builds the report written to `<prefix>/_runs/`.

The run log prints the report's `transport` figures at the end. To choose a request rate from these figures, follow [Tune the request rate](../../docs/runbooks/coralnet-data.md#tune-the-request-rate).

### Environment variables

Load `.env` into your shell first; see [Quick start](../../README.md#quick-start).

`.env.example` lists the variables. `src/coralnet_scraper/config.py` reads and validates the bucket, prefix, worker and rate variables, `http.py` reads the User-Agent, and `batch_download.py` reads the credentials.

S3 access uses the default boto3 credential chain, for example `AWS_PROFILE`.

### Resume

- Recovery from any failure or kill is to run the same command again. Image objects already on S3 are skipped.
- To redo a complete source, run `coralnet-scrape invalidate` for it, then the plain command.

### Verification

The failure codes and warnings are in `src/coralnet_scraper/verify.py`. `_mark_complete` in `src/coralnet_scraper/downloader.py` writes the `_complete.json` marker.

### Images in the image store

A listed image that has no scrape object and whose id the image store holds counts as present: [verification](#verification) passes without a scrape object for it, and the run does not download it. A failed listing of the image store fails the source as `pool_listing_failed`.

Because such an image needs no scrape object, a scrape original can be deleted once a published `coralnet` version holds its image. See [Delete scrape originals](../segdata-etl/README.md#delete-scrape-originals).

## Tests

```bash
uv run --package coralnet-scraper --group tests pytest packages/coralnet-scraper/tests
```
