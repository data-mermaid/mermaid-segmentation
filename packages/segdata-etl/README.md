# segdata-etl

Publishes the datasets that segmentation training reads, as the versioned datasets and taxonomy that `segdata_spec` defines in `mermaid-ic-datasets`.

See [Add a dataset](../../docs/runbooks/training-datasets.md#add-a-dataset).

## Contents

- [Scope](#scope)
- [Build and publish a dataset](#build-and-publish-a-dataset)
- [CoralNet](#coralnet)
- [MERMAID](#mermaid-build)
- [CoralNet split](#coralnet-split)
- [Attach a feature set](#attach-a-feature-set)
- [Ingest an external dataset](#ingest-an-external-dataset)
- [External datasets](#external-datasets)
- [Taxonomy snapshot](#taxonomy-snapshot)
- [Tests](#tests)

| Command | Does |
|---|---|
| `segdata ingest <name>` | Loads a raw external release into the `external_validation_datasets/<name>/` prefix (see [Ingest an external dataset](#ingest-an-external-dataset)). |
| `segdata taxonomy` | Stages the MERMAID benthic taxonomy as a version (see [Taxonomy snapshot](#taxonomy-snapshot)). |
| `segdata build <dataset>` | Stages one dataset version from its source (see [Build a version](#build-a-version)). |
| `segdata publish` | Uploads a staged dataset version, its staged feature sets, or a staged taxonomy version to `mermaid-ic-datasets` (see [Publish a version](#publish-a-version)). |
| `segdata features attach` | Stages existing feature vectors as a feature set of a published version (see [Attach a feature set](#attach-a-feature-set)). |
| `segdata split build`, `segdata split leakage` | Builds and checks the CoralNet split (see [CoralNet split](#coralnet-split)). |

## Scope

**Does not own:** downloading CoralNet. That is [`coralnet-scraper`](../coralnet-scraper/README.md). Nor the MERMAID parquet or the Hugging Face datasets, except as the sources of the `mermaid`, `coralscapes_v2` and `ucsd_mosaics` builds.
A root `uv sync` does not install the package.

```bash
uv run --package segdata-etl segdata <command> ...
```

## Build and publish a dataset

Each dataset goes from its source to a published version in two commands: `segdata build <dataset>` stages the version locally, and `segdata publish` uploads it.

### Stage directory, version name and publish guard

- **Stage.** `--stage-dir` is a local directory. `build` takes an absolute path only. No `build`, `taxonomy` or `features attach` command writes to S3.
- **Version name.** A staged version is named `YYYYMMDD-<sha7>`: the UTC date and the first 7 characters of the HEAD commit. When the stage directory or the bucket already holds that name, `-2`, `-3` and so on are added.
- **Pin.** On success `build` and `taxonomy` print `version: <version>` and `manifest_sha256: <sha256>`. These two values are the pin that the next command takes. `segdata publish` publishes the staged version under the same name, so the pin of a staged version is the pin of the published one.
- **Git state.** Each stage command records the HEAD commit and whether tracked files had uncommitted changes in the manifest's `etl`. It stages from any tree. It raises `FileNotFoundError` when no directory at or above the package holds both `.git` and `uv.lock`, so run the commands from a git checkout.
- **Publish guard.** `segdata publish` refuses a staged dataset, feature set or taxonomy that was staged from a dirty tree, or whose commit no remote branch contains (`PublishRefused`). To publish, commit and push, then stage again. The guard applies only to what the command writes: a dataset already published with its staged manifest does not block a feature set staged under it.

### Build a version

Run from the repository root:

```bash
uv run --package segdata-etl segdata build <dataset> --stage-dir <stage> \
  --taxonomy-version <tv> --taxonomy-manifest-sha256 <tsha> [dataset flags] [--workers N] [-v]
```

`<stage>` is an absolute local directory. `<tv>` and `<tsha>` are a published `mermaid-benthic` pin: the `taxonomy` pin of `configs/data_config.yaml`, or a newer one from [Taxonomy snapshot](#taxonomy-snapshot). Every build refuses a taxonomy pin that is not published (`PublishRefused`) and syncs it into `<stage>/cache`. `--workers` sets the S3 threads (default 16) for every dataset except `coralscapes_v2` and `ucsd_mosaics`. Those two accept the flag but use it only to size the S3 client's connection pool.

| `<dataset>` | Reads | Dataset flags |
|---|---|---|
| `coralnet` | The CoralNet scrape and the MERMAID LabelMapping API (see [CoralNet](#coralnet)) | `--source-ids` (required) |
| `mermaid` | `coral-reef-training` (see [MERMAID](#mermaid-build)) | `--annotation-date-cutoff` (required), `--annotations-uri` |
| `catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals`, `benthos_yuval` | The `external_validation_datasets/<name>/` prefix in `dev-datamermaid-sm-sources` that [`segdata ingest`](#run-an-ingest) wrote | None |
| `coralscapes_v2`, `ucsd_mosaics` | Hugging Face, at the revision pinned in the dataset's module; needs network access | None |

Run `segdata build <dataset> --help` for the flags.

The build writes each image's row with the key it has in the image store, `images/<dataset>/` in `mermaid-ic-datasets`. The store holds one copy per image. An image that the store already holds with the same bytes is reused. An image whose bytes differ from the stored object gets a new key with a `~<crc8>` suffix, because the store is write-once. The images that the store lacks are listed in the version's `copies.jsonl`, or `uploads.jsonl` for images and masks staged from local bytes.

### Publish a version

Publishing is irreversible. `mermaid-ic-datasets` denies overwrite and delete, so a published version stays as it is. Get explicit approval before you run `publish`.

```bash
uv run --package segdata-etl segdata publish --stage-dir <stage> --dataset <dataset> --version <version>
```

`<version>` is the `version:` that `build` printed. The command checks everything before the first write: the [publish guard](#stage-directory-version-name-and-publish-guard), the staged tables against their manifest, and every planned key in the bucket. It publishes only a schema version 1 version. It also publishes each feature set staged under the version folder; the dataset manifest need not be staged when the version is already published.

If `publish` stops, run it again: it continues from the objects already written. When every staged unit is already published, `publish` refuses the version as already published.

## CoralNet

**End to end:** to recreate or update the CoralNet data, scrape through training, follow the [CoralNet data runbook](../../docs/runbooks/coralnet-data.md).

`segdata build coralnet` stages one curated `coralnet` version from the scrape. It reads each source's CSVs and `image_list.csv`, probes each annotated image once, applies the committed curation files, and maps the labels with the live MERMAID LabelMapping API.

```bash
uv run --package segdata-etl segdata build coralnet --stage-dir <stage> \
  --taxonomy-version <tv> --taxonomy-manifest-sha256 <tsha> --source-ids all
```

`--source-ids` is `all`, for every `s<id>/` folder under the scrape prefix, or source ids joined by `;`, for example `'3;12'`. Quote the list so that the shell does not split it.

Run a full corpus on an EC2 host in `us-east-1`.

- **Curation.** `annotation_overrides.parquet` and `image_blacklist.parquet` in `src/segdata_etl/datasets/coralnet/curate/data/` apply to every build. The build raises `ValueError` when an override names an image with a `~`-suffixed key, because its bytes changed after the override was written.
- **Label mapping.** The build fetches the CoralNet rows of `/v1/classification/labelmappings/?provider=CoralNet` on `api.datamermaid.org` and stores the answer as `label_mappings.json` in the version. A label with no mapping, or a mapping with no target, has null MERMAID columns in `labels.parquet`. The build raises `ValueError` when a mapped benthic attribute or growth form is absent from the pinned taxonomy; nothing is staged.
- **Images.** An image in the scrape is probed in the scrape bucket. An image that the scrape lacks, but that `images/coralnet/` in `mermaid-ic-datasets` holds, is probed there and keeps its stored key. An image in neither is dropped as `source_missing`, or as `skipped_by_scraper` when its source's marker lists it as skipped. An image with an unreadable header, a point outside its image, and an image left with no point are also dropped. The manifest's `stats.dropped` counts each reason.

### Environment variables

Nothing loads `.env` for you: neither the package nor `uv run`. Copy the variables from `.env.example` into `.env`, then export them in your shell before the command:

```bash
set -a; source .env; set +a
```

`build coralnet` requires `MERMAID_CORALNET_BUCKET`, the scrape bucket, and raises `ValueError` when it is unset. It reads the scrape under `MERMAID_CORALNET_PREFIX` (default `coralnet-public-images`).

S3 access uses the default boto3 credential chain, for example `AWS_PROFILE`. The credentials must read `MERMAID_CORALNET_BUCKET` and `mermaid-ic-datasets`. `publish` copies from `MERMAID_CORALNET_BUCKET` and writes `mermaid-ic-datasets`.

### Check a build for completeness

The exclusion kinds and their checks are in `src/segdata_etl/datasets/coralnet/annotations.py`.

A source folder without a marker is excluded as `not_complete`. To mark such sources, run `coralnet-scrape verify-existing`; see the scraper's [Run](../coralnet-scraper/README.md#run).

#### Known exclusions

`src/segdata_etl/datasets/coralnet/data/known_exclusions.csv` lists them, one row per source: `source_id`, `kind` and `reason`, sorted by `source_id`. `kind` is one of `private`, `deleted`, `no_confirmed`, `content_error` or `rejected`.

The build leaves out a source of kind `rejected` or `content_error` without reading it. A source of the other kinds is kept when its data is present. `rejected` keeps a complete source out until someone checks its data. Put the issue that tracks the check in the reason. To let the source back in, delete its row.

The build logs two summaries.

- At INFO level, the excluded sources that the file lists.
- At ERROR level, the excluded sources that it does not list. Rows ready to paste follow, as `<source_id>,<kind>,<exclusion kind>`. Replace `<kind>` with one of the kinds above, and the exclusion kind, which lands in `reason`, with why the source is excluded, before you add a row.

A listed source that the build included is logged at WARNING as a stale entry. Remove its row.

The build raises `RuntimeError`, and stages nothing, when a source that `known_exclusions.csv` does not list is excluded, when no annotation row is built, or when an included source's marker has no `completed_at`.

### Delete scrape originals

After a published `coralnet` version holds an image, `images/coralnet/s<source-id>/` in `mermaid-ic-datasets` holds a copy, and a later build reads the image there. No command deletes originals. To delete one safely:

1. Publish a `coralnet` version whose `images.parquet` holds the image.
2. List `images/coralnet/s<source-id>/<image-id>~*` and `images/coralnet/s<source-id>/<image-id>.*` in `mermaid-ic-datasets`. Go on only when the image store holds exactly one key for the image.
3. Delete the original at the `source_key` in the row's `attrs`.

Check the image store itself, not a version's rows: an older version can name one key of an image that a newer version holds under a `~<crc8>` key. With two keys and no original, every later `build coralnet` that includes the source raises `ValueError`, because the build cannot tell which key is current and the scraper does not download an id it has already stored. The image store has no deletes, so the source can then never be built again.

Keep each source's CSVs, `image_list.csv` and `_complete.json`: the build reads them. The credentials need delete on `MERMAID_CORALNET_BUCKET`.

### Known gaps

Duplicate images (the same photo in several sources) are removed only where `image_blacklist.parquet` lists them. Any other duplicate stays.

## MERMAID build

`segdata build mermaid` stages one `mermaid` version of the confirmed annotations up to a cutoff date.

```bash
uv run --package segdata-etl segdata build mermaid --stage-dir <stage> \
  --annotation-date-cutoff YYYY-MM-DD \
  --taxonomy-version <tv> --taxonomy-manifest-sha256 <tsha>
```

- `--annotation-date-cutoff` keeps the annotations whose `updated_on` is on or before that UTC day.
- `--annotations-uri` is the `s3://` URI of the annotations parquet. The default is `s3://coral-reef-training/mermaid/mermaid_confirmed_annotations.parquet`.
- Each benthic attribute and growth form pair is a label, numbered from 1 in sorted pair order. The numbering belongs to one version: the same `label_id` can name another pair in another `mermaid` version. To follow a label across versions, key on `(mermaid_benthic_attribute_id, mermaid_growth_form_id)`; `mermaid_growth_form_id` is `''` when the pair has no growth form.
- The build raises `ValueError` when a label's benthic attribute or growth form id is not in the pinned taxonomy.

### MERMAID feature set

Run `segdata features attach` after `publish` has published the `mermaid` version. `<v>` and `<sha>` are the pin that `build` printed.

The vectors are the pyspacer feature vectors that the MERMAID platform keeps beside each image, `s3://coral-reef-training/mermaid/<image_id>_featurevector`. Pass that path as the source template:

```bash
uv run --package segdata-etl segdata features attach mermaid \
  --version <v> --manifest-sha256 <sha> \
  --family <family> \
  --source-template 's3://coral-reef-training/mermaid/{image_id}_featurevector' \
  --extractor-spec <spec.json> --stage-dir <stage>
uv run --package segdata-etl segdata publish --stage-dir <stage> --dataset mermaid --version <v>
```

[Attach a feature set](#attach-a-feature-set) explains `<family>` and the extractor spec.

## CoralNet split

The committed result is `configs/splits/coralnet.csv` with its provenance in `configs/splits/coralnet.meta.yaml`. The committed `coralnet.meta.yaml` records the provenance of the committed split (whitelists, builder commit, manual overrides), not the `pins` and `inputs` layout that `build` writes. The file format and coverage check are in [segdata-spec](../segdata-spec/README.md#splits).

### Build a split

Run `segdata split build --help` for the defaults.

`build` refuses a tree where tracked files differ from `HEAD` before it writes anything, and needs no push. Point `--out-dir` at a scratch directory, not `configs/splits/`, then copy the reviewed output in by hand.

```bash
uv run --package segdata-etl segdata split build \
  --version <curated> --manifest-sha256 <curated-sha> \
  --taxonomy-version <tax> --taxonomy-manifest-sha256 <tax-sha> \
  --cache-dir <cache> \
  --near-dup-labels <labels.csv> --metadata <metadata.csv> \
  --test-sources <test.txt> --exclude-sources <exclude.txt> \
  --training-config <training.yaml> \
  --out-dir <scratch-dir>
```

The pins are the published `coralnet` and `mermaid-benthic` versions. The command refuses a taxonomy that is not published. Sources are grouped when they share a byte-identical image in the curated version, or when an `exact` row of the committed `image_blacklist.parquet` links them. `<cache>` is a local directory that the pinned tables are synced into. `--near-dup-labels` is a CSV of `image_a`, `image_b`, `source_a`, `source_b`, `label`; the last row per pair wins, and `dup` or `unsure` links the two sources. `--metadata` is a CSV of `source_id`, `admins` (separated by `;`), `latitude`, `longitude`. `--test-sources` and `--exclude-sources` list one source id per line, and `#` starts a comment. `--training-config`'s `training.class_subset` is the class space. None of these input files is committed, and no source for them is recorded.

On success it writes `coralnet.csv`, `coralnet.meta.yaml`, `class_distribution.csv` and `summary.json` to `--out-dir`, and logs `wrote <out-dir>/coralnet.csv`. Run the leakage check on the new file before you copy it in. Copy only `coralnet.csv` into `configs/splits/`. The committed `coralnet.meta.yaml` records the manual overrides that `tests/configs/test_coralnet_split.py` checks, and it is edited by hand.

### Check a split for leakage

The check reports:
- images of val that also appear in train, and images of test that also appear in train or val, per group;
- pairs of groups in different splits that share an image.

The command prints the report. With `--out-dir` it also writes `leakage_per_source.csv`, `leakage_pairs.csv` and `leakage_split_groups.csv`. It exits 1 when an image of val or test is also in an earlier split or two groups in different splits share an image, and 0 otherwise. The split-file reader refuses a file whose `split_group` spans splits, counting `excluded` as a split, with `SplitFileInvalid` before any check runs. Rows marked `excluded` are left out of the checks. Groups the file does not list are left out.

```bash
uv run --package segdata-etl segdata split leakage \
  --split-file configs/splits/coralnet.csv \
  --version <v> --manifest-sha256 <sha> \
  --cache-dir <cache> --out-dir <report-dir>
```

`<v>` and `<sha>` are the published `coralnet` pin, for example the one in `configs/data_config.yaml`. A clean split prints `<split> images also in <other split>: 0/<n>` for each pair of splits, `cross-split group pairs: 0` and `split_groups spanning splits: 0`.

## Attach a feature set

`segdata features attach` stages feature vectors that already exist as a feature set of a published dataset version. Use it for a published version that has no feature set for the family, such as a `mermaid` version.

```bash
uv run --package segdata-etl segdata features attach <dataset> \
  --version <v> --manifest-sha256 <sha> \
  --family <family> [--source-template <s3://bucket/key-template>] \
  --extractor-spec <spec.json> --stage-dir <stage>
uv run --package segdata-etl segdata publish --stage-dir <stage> --dataset <dataset> --version <v>
```

It records the command line and the git state in the set's manifest as its ETL provenance; `publish` applies the [publish guard](#stage-directory-version-name-and-publish-guard) to it.

`<family>` names the feature family, a lowercase key segment. The vectors go under `features/<store>/<family>/` in `mermaid-ic-datasets`, and one family holds one extractor's vectors. `<spec.json>` is a JSON object with `class_path`, `crop_size`, `feature_dim` and `weights_sha256`. When the family already has `_extractor_spec.json`, those four values must match it, or the attach raises `ExtractorMismatch`. An image with no vector stops the attach unless you pass `--allow-missing`. On success it logs `staged <family> of <dataset> <version> (set manifest sha256 <sha256>): N to copy, N adopted, N missing`.

Run `segdata features attach --help` for the flags.

### Source template

`--source-template` is optional. The template is an `s3://bucket/key` URI with `{}` fields: `image_id`, `key`, `group` and the keys of the image's `attrs`. An image whose family file already exists adopts it, and its template is not resolved.

CoralNet has no template source. mermaid-classifier's `scripts/build_feature_set.py` writes CoralNet vectors straight into the family, so attach a CoralNet set without `--source-template`: it adopts every image's family file. Without it, an image with no family file to adopt has no source: the attach stops, or leaves it out with `--allow-missing`.

### Resume

A staged set is never staged again; to restage it, delete its folder, `<stage>/mermaid-ic-datasets/datasets/<dataset>/<v>/features/<family>/`, from the stage directory first.

## Ingest an external dataset

`segdata ingest <name>` loads the raw release of an external dataset into S3. `<name>` is `catlin_seaview`, `moorea_labeled_corals`, `pacific_labeled_corals` or `benthos_yuval`. The code is in `segdata_etl/ingest/`. It writes the `external_validation_datasets/<name>/` prefix, which training does not read. `segdata build <name>` reads that prefix and stages a version; see [Build a version](#build-a-version).

### Write order and safety

A run writes in this order:

1. Before it reads the raw data, the run checks that the parquet, `classes.json`, `colors.json` and `manifest.json` are not on S3. If one is there, the run stops with `FileExistsError`. Pass `--overwrite` to replace them.
2. The run reads the raw release. Catlin Seaview and Moorea drop each image that does not decode, and the manifest counts them as `damaged_images`. Pacific stops with `RuntimeError` if any image does not decode. Benthos decodes its two mosaics and writes the tiles to `--workdir`.
3. The run uploads the images. An image whose key is already on S3 is skipped, whatever its content. Pass `--no-skip-existing-s3` to upload every image again. `--overwrite` does not change how images are uploaded, except for the Benthos `labels/` tiles: with `--overwrite`, Benthos uploads them again even if their keys exist. Label pixel values are the IDs in `classes.json`, so a rewritten `classes.json` must not keep old masks.
4. The run writes the parquet, then `classes.json`, then `colors.json`, then `manifest.json`.

`manifest.json` is written last, so a prefix without it holds an incomplete run. If a run stops before step 4, run it again: the images already on S3 are skipped. If it stops during step 4, run it again with `--overwrite`.

`--dry-run` writes nothing to S3. It still reads S3 for the step 1 check and for the list of existing images, so it needs credentials and fails where the real run fails. It does not stop local work: Catlin Seaview still downloads its zips, and Benthos still writes its tiles.

### Run an ingest

Run from the repository root. `uv run --package segdata-etl` installs the package and its dependencies on first use. S3 access uses the default boto3 credential chain.

```bash
uv run --package segdata-etl segdata ingest <name> --data-dir <raw dir>
```

It needs write access to the ingest bucket, `dev-datamermaid-sm-sources` by default. Keep the default `--bucket` and `--prefix`: `segdata build` reads only `external_validation_datasets/<name>/` in `dev-datamermaid-sm-sources`. The run worked when `manifest.json` exists under the prefix; the log ends with `Wrote s3://…/manifest.json`.

Run `uv run --package segdata-etl segdata ingest <name> --help` for the flags; they are defined in `segdata_etl/cli.py` and the dataset's module in `segdata_etl/ingest/`.

The raw files to download and their layout are in [External datasets](#external-datasets).

## External datasets

The source, citation, licence and rebuild steps of each dataset that training reads. A rebuild ends with `segdata build <name>` and `segdata publish`; see [Build and publish a dataset](#build-and-publish-a-dataset).

Run the ingest again only when the prefix is lost or the source publishes a new release.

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

```bash
uv run --package segdata-etl segdata ingest catlin_seaview
```

Without `--data-dir`, the run downloads `tabular-data.zip` and one zip for each region from `http://data.qld.edu.au/public/Q1281/` into `--workdir` (default `outputs/external-datasets/catlin_seaview/`), and extracts them there. A rerun uses the zips already on disk. To use a raw tree that you downloaded before, pass `--data-dir`:

```text
<data-dir>/tabular-data/annotations_<region>.csv
<data-dir>/<region>/<quadrat_id>.jpg
<data-dir>/photo_quadrats/IND_MDV/<reviewed_quadrat_id>.jpg
```

For 59 reviewed Maldives quadrats, the 994px annotated JPEG crops the 1031px frame
used for the annotations. Ingest also downloads [the survey archive](http://data.qld.edu.au/public/Q1281/photo-quadrats/IND_MDV_37035_201504.zip)
and extracts its JPEGs by the 59 stems in `segdata_etl/catlin_frames.py`. For
`--data-dir`, provide those same files in the tree above. Keep the original crops.
Ingest and build both check the selected JPEGs against the committed SHA-256 values.
A build from the existing ingestion prefix needs no new ingest.

The build records the chosen original in each corrected image's `attrs` before
checking point bounds. Expect 11,357 images and 858,365 points, including nine
recovered on 37035029001. Five points outside unrelated frames remain excluded.
Do not replace the other 116 survey images or switch other surveys to photo-quadrats.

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
uv run --package segdata-etl segdata ingest moorea_labeled_corals --data-dir <data-dir>
```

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
uv run --package segdata-etl segdata ingest pacific_labeled_corals --data-dir <data-dir>
```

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

**Rebuild:** there is no `segdata ingest` step. `segdata build coralscapes_v2` reads the Hugging Face dataset. See [Build a version](#build-a-version).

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

**Rebuild:** there is no `segdata ingest` step. `segdata build ucsd_mosaics` reads the Hugging Face dataset. See [Build a version](#build-a-version). The mirror was uploaded by hand. The data and the processing are the GT-Clean release, unchanged. No script in this repository builds or uploads it.

### CoralNet sources

Point-annotated images from the public sources on [CoralNet](https://coralnet.ucsd.edu/), an online repository of coral reef images with expert point annotations. A source groups the images of one project, survey, site or contributor.

**Rebuild:** [`coralnet-scraper`](../coralnet-scraper/README.md) downloads the sources to S3. [CoralNet](#coralnet) builds and stages a version from them. The order of the steps is in the [CoralNet data runbook](../../docs/runbooks/coralnet-data.md).

### MERMAID

Point-annotated images confirmed by users of the [MERMAID platform](https://datamermaid.org/). Users upload images and confirm annotations, so the dataset grows over time. Each image has 25 points on a 5x5 grid. The labels are MERMAID benthic attributes, the target label space of the project.

**Source:** the bucket `coral-reef-training` holds `mermaid/mermaid_confirmed_annotations.parquet` (columns include `image_id`, `row`, `col`, `benthic_attribute_name`, `updated_on`, `region_id` and `region_name`) and `mermaid/<image_id>.png`, or `mermaid/<image_id>.jpg` when no `.png` exists. Some `.png` objects hold JPEG data. A check on 2026-07-24 found 14,258 JPEG and 2,423 PNG objects among the 16,681 that the parquet references. The parquet changes in place, so `--annotation-date-cutoff` freezes a version: it keeps only annotations with `updated_on` on or before that date, in UTC.

**Rebuild:** this repository does not write the parquet or the images. The MERMAID platform exports them. To stage a version of newer annotations, see [Update the MERMAID data](../../docs/runbooks/training-datasets.md#update-the-mermaid-data).

## Taxonomy snapshot

`segdata taxonomy` stages the MERMAID benthic hierarchy, from `/v1/benthicattributes/` and the growth forms in `/v1/choices/`, as `taxonomy/mermaid-benthic/<version>/` under `<stage>/mermaid-ic-datasets/`. The command prints the version and its manifest sha256, which are the taxonomy pin for every `segdata build` and for `segdata split build`.

It needs network access to `api.datamermaid.org` and S3 read access to `mermaid-ic-datasets`, where it checks that the version name is free. `<version>` in the publish command is the `version:` it prints. `publish` applies the [publish guard](#stage-directory-version-name-and-publish-guard), so stage from a clean, pushed checkout.

```bash
uv run --package segdata-etl segdata taxonomy --stage-dir <stage>
uv run --package segdata-etl segdata publish --stage-dir <stage> --taxonomy mermaid-benthic --version <version>
```

Publishing is irreversible: get approval first, as for [Publish a version](#publish-a-version).

A taxonomy pin that is only staged or cached is refused by every `segdata build`, by `segdata split build`, and by `publish` of a dataset version that pins it.

## Tests

```bash
uv run --package segdata-etl --group tests pytest packages/segdata-etl/tests
```

Pass one directory to run one suite.

`pytest-socket` blocks every host except localhost.
