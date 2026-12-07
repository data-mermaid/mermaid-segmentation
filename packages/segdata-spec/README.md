# segdata-spec

The versioned dataset contract between the ETL that publishes segmentation datasets and the trainer that reads them. Import package: `segdata_spec`.

## Scope

- **Owns:** the `manifest.json` and parquet table schemas, the S3 key layout, the local cache layout, staging a version as local files, syncing pinned versions and their image files into the cache (resizing them there when given a resize spec) or their tables alone, staging and syncing feature sets and claiming a feature family for its extractor, opening synced versions, the benthic-attribute `roll_up`, and the split-file format with its coverage check.
- **Does not own:** extracting or converting source data, computing features or writing feature files (the spec reads and verifies feature files and never writes them), choosing versions or pins, choosing the train/val/test split (the package reads and checks a split file; the split is built elsewhere), or publishing and owning the original image files. The ETL puts the originals in S3; the manifest's `image_store` names the bucket and prefix.
- **Boundary:** the package does not import `mermaidseg`, `coralnet_scraper` or `segdata_etl`, and `mermaidseg/inference` does not import it. The root `tests/test_package_boundaries.py` enforces this. `mermaidseg` imports it (`mermaidseg/data/`).

## Callers

| Caller | Calls |
|---|---|
| ETL | `stage.stage_dataset` and `stage.stage_taxonomy`, which write a version to a local stage directory. `stage_dataset` takes its tables as a `schema.DatasetTables` (`images`, `labels`, `label_counts`, and `points` for a points dataset only), and `stage_taxonomy` as a `schema.TaxonomyTables` (`benthic_attributes`, `growth_forms`). Each returns the manifest and its sha256, which becomes a `manifest.Pin`. `segdata promote` in `segdata-etl` uploads a staged version; `stage.stage_feature_set` stages a feature set the same way and returns a `manifest.FeatureSetPin` (dataset `Pin`, family, feature-set manifest sha256). `features.claim_extractor` is the one S3 write in this package; see [Feature sets](#feature-sets). Also `stage.read_version_tables`, `stage.read_parent_tables`, `git.probe_git`, `git.find_repo_root`, `git.clean_git_state`, which takes optional `inputs=` paths, returns the `GitState` or raises `DirtyTree` (including when an input is not a git-tracked file of the repo), and needs no push or lock, and `git.publishable_repo`, which returns the `git.Publishable` that the stage functions require. |
| Trainer | `sync.sync(client, pins, cache_dir, bucket=..., resize=..., max_workers=...)`, which needs S3 access; `sync.check_published_manifest(client, bucket, pin, taxonomy=...)`, which reads the manifest without caching it and returns its verified bytes; then `read.open_version(..., resize=...)`, `read.open_tables` and `read.open_taxonomy`, which read only the cache. For tables without images: `sync.sync_tables` (needs S3 access) in place of `sync.sync`. For features: `sync.sync_feature_set` (needs S3 access) and `read.open_feature_set` (cache only), both taking a `manifest.FeatureSetPin`. Also `resize` (`ResizeSpec`, `scaled_size`, `resize_image`, `resize_mask`, `scale_points`, `scale_images`). `scale_images` returns the images table with the resized `width` and `height` and `media_type` `image/jpeg`; `open_version(resize=)` uses it. |
| ETL | `sync.require_published_taxonomy(client, bucket, pin)`, which raises `PublishRefused` when the taxonomy manifest is absent or does not match the pin. The builders and `promote` in `segdata-etl` call it. |
| Both | `taxonomy.roll_up` and `taxonomy.hierarchy_from_table`; `taxonomy.TAXONOMY_NAME` (`mermaid-benthic`, the shared taxonomy) and `taxonomy.taxonomy_pin(version, manifest_sha256)`, which returns its `Pin`; the table file names in `schema` (`IMAGES_TABLE`, `POINTS_TABLE`, `LABELS_TABLE`, `LABEL_COUNTS_TABLE`, `BENTHIC_ATTRIBUTES_TABLE`, `GROWTH_FORMS_TABLE`); `layout` for the S3 keys and cache paths; `s3` for `exists`, `get_bytes`, `is_not_found`, `is_precondition_failed`, `norm_etag` and `crc64nvme_b64`. |
| Split builder and trainer | `splits.read_split_file`. The trainer also passes `splits.coverage_checker` to `sync`. |

`resize` on `sync` maps a dataset name to a `ResizeSpec` or `None`. A dataset that is absent or maps to `None` is cached as is. `DatasetSyncResult.resize` records the spec that was applied, for model lineage. After each dataset version syncs, `sync` writes a marker (see Cache layout) that records the resize spec and the synced groups. `open_version(..., resize=...)` raises `NotSynced` when the version has no marker for that spec, and the message names the requested resize id and the ids that do have a marker. `DatasetVersion.synced_groups` holds the groups whose images are cached, or `None` when all of them are. Sync never deletes cached images, so `open_version` unions the groups of every marker for the version and spec: a later sync adds its groups, and a sync whose selection names no groups adds none. `ResizeSpec` is a training-cache step only: evaluation and serving resize any input to the model's `input_size`, so inference does not apply it. A `ResizeSpec` holds `max_edge`, `filter` (`lanczos`, `bicubic` or `bilinear`) and `jpeg_quality`; its `id` is the first 12 hex characters of a hash of the three fields.

`sync_tables(client, pins, cache_dir, *, bucket=DATASET_BUCKET, taxonomy=None, check_split=None)` fetches and verifies manifests and tables only. No image or mask is requested, and the marker goes to the `tables` namespace. It takes no `selection` or `resize`. `check_split` still runs, before any marker is written.

| Function | Key parameters | Verifies |
|---|---|---|
| `read.open_tables(cache_dir, bucket, pin)` | | Raises `NotSynced` without a tables-only or any image marker. Re-verifies the manifest against `pin`. Returns `VersionTables` (`manifest`, `images`, `points`, `labels`, `label_counts`); `images` and `points` describe the originals. |
| `sync.sync_feature_set(client, pin, cache_dir, *, bucket=DATASET_BUCKET, image_ids=None, max_workers=None)` | `pin` is a `FeatureSetPin`; `image_ids` selects images, `None` syncs all | Set manifest against `pin.manifest_sha256`, its recorded dataset sha256 against `pin.dataset`, the index against its manifest entry, then each selected file against its index row: size, ETag, and CRC64NVME when recorded. Cached files are verified, not downloaded again. Returns `FeatureSyncResult` (`manifest`, `index`, `paths` by image id). |
| `read.open_feature_set(cache_dir, bucket, pin)` | `pin` is a `FeatureSetPin` | Raises `NotSynced` without a feature marker. Re-verifies the set manifest against `pin.manifest_sha256` and its dataset sha256 against `pin.dataset`. Returns `FeatureSet` (`manifest`, `index`, `path(image_id)`); `path` resolves any indexed image, and only the images `sync_feature_set` selected are cached. |

`sync` runs on `max_workers` threads (default `min(8, os.cpu_count())`). Create the boto3 client with `max_pool_connections` of at least `max_workers`.

`s3.is_not_found` counts an object as missing for the codes `404`, `NoSuchKey` and `NotFound`, or for an HTTP 404 whose code is empty or numeric. Any other code, `NoSuchBucket` included, is not a missing object, so `s3.exists` raises it.

## S3 layout

```text
datasets/<name>/<version>/manifest.json
datasets/<name>/<version>/<table>.parquet      images, labels, points (points datasets only), stats/label_counts
datasets/<name>/<version>/features/<family>/index.parquet
datasets/<name>/<version>/features/<family>/manifest.json
taxonomy/<name>/<version>/manifest.json
taxonomy/<name>/<version>/benthic_attributes.parquet
taxonomy/<name>/<version>/growth_forms.parquet
features/<store>/<family>/_extractor_spec.json
features/<store>/<family>/<image_id>[~<suffix>].featurevector
pool/<family>/<group>/<ingest_id>/{images.parquet, points.parquet, ingest.json}   points family
pool/<family>/<group>/<ingest_id>/{images.parquet, stats/label_counts.parquet, ingest.json}   dense family
pool/<family>/_labels/<ingest_id>/{labels.parquet, ingest.json}
```

Images and masks are not under these prefixes. Their keys are `image_store.prefix` plus the `key` and `mask_key` columns of `images.parquet`. `layout.image_prefix(dataset)` returns `images/<dataset>/` and raises `ValueError` when `dataset` is not a key segment (see [Names](#feature-sets)). `layout.image_store_segment(prefix)` is its inverse: it returns the segment of an `images/<segment>/` prefix, else `ValueError`.

`images.parquet` also has a nullable `source_name`: the image's name at its source. It is data only and is never part of a key. Publishers must supply the column (nulls allowed); `stage_dataset` refuses a table without it. `sync` and `open_version` accept a version published without the column; its `images` table then has no `source_name`.

## Manifest versions

`manifest.json` (`Manifest` in `manifest.py`) has `schema_version` 1, 2 or 3. All three carry the same `files`, `stats`, `image_store`, `etl`, `source`, `label_mapping` and `taxonomy`. They differ in how they record where the version came from:

| Field | Version 1 | Versions 2 and 3 |
|---|---|---|
| `parents` | The versions it was built from (`ParentRef`), possibly none | Absent |
| `diff_from_parent` | The change against the first parent, when there is one | Absent |
| `pool` | Absent | The pool family the version resolves from (see [Pool](#pool)) |
| `ingests` | Absent | One `IngestRef` per part: `group`, `ingest_id`, and the sha256 of the part's `ingest.json` |
| `labels_ingest` | Absent | Version 3: `RegistryRef` of the family's label registry, its `ingest_id` and the sha256 of its `ingest.json`. Version 2: the registry's `ingest_id` alone |
| `selection` | Absent | `Selection`: `path` (relative to the repo root), `git_sha`, `sha256` and `policy` (`latest` or `pinned`) |

- A version 2 or 3 manifest needs all four pool fields. Validation refuses a version 1 manifest that sets a pool field, a version 2 or 3 manifest that sets `parents` or `diff_from_parent` or lacks a pool field, and a `labels_ingest` of the other pooled version's form.
- Version 2 is read only. `stage_dataset` never writes it, and `segdata promote` refuses it, because its `labels_ingest` pins no registry bytes. The `20261207-3a2c5c5` versions of seven datasets are version 2.
- `dump_manifest` leaves out the other version's keys. A version 1 manifest is unchanged: it serializes to the bytes it was published with, so its pin stays valid, and every reader accepts it.
- `stage_dataset` writes version 3 when it is given any of `pool`, `ingests`, `labels_ingest` or `selection`, and raises `ValueError` when it is also given `parents`.

## Pool

The pool stores a family's tables as write-once parts, one series per group, and one append-only label registry per family. A version 2 or 3 manifest resolves its tables from parts and one registry. The `ingest.json` models, the readers and the resolver are in `pool.py`. `stage.stage_part` and `stage.stage_registry` stage parts and registries under `<stage_dir>/<bucket>/`, in the cache layout. Both take the `created_at` of the ingest as a required keyword; it sets the date of the `ingest_id`.

- **Group:** a group is a group key segment (`layout.check_group_segment`: `[A-Za-z0-9][A-Za-z0-9._-]*`, no `..`), so it keeps its source's case. A family stays a lowercase key segment. The layout does not compare groups: `segdata-etl` refuses a group that differs only by case from another group of its ingest or from a group the pool already holds.
- **Part** (`IngestPart`): `pool/<family>/<group>/<ingest_id>/` holds `images.parquet`, a second table by kind, and `ingest.json`. A points part holds `points.parquet`. A dense part holds `stats/label_counts.parquet`, and no other table. `ingest.json` records `family`, `group`, `ingest_id`, `kind`, `image_store`, `source`, `etl`, `files`, `stats` (`PartStats`: `n_images`, `n_points`, `image_bytes`, `dropped`), `created_at` and `content_sha256`. `stage_part` raises `SchemaValidationError` when the tables do not match `kind`, a row's `group` is not the part's group, an `image_id` repeats, or a point (points part) or a label count (dense part) names an image outside the part.
- **Label registry** (`LabelRegistry`): `pool/<family>/_labels/<ingest_id>/` holds `labels.parquet` and `ingest.json`. Besides the part's provenance fields, `ingest.json` records `label_mapping`, `seed` (`SeedInfo`: the `Pin` of the published version the registry was seeded from, and that version's `dropped` counts), `taxonomy` (the `Pin` of the taxonomy version the registry's labels map to), `parts` (group to ingest_id of the parts staged with the registry) and `dropped` (drop counts that belong to no part). A registry staged without a taxonomy, `parts` or `dropped` has no such key in its `ingest.json`. A seeded part records no drops: `pool seed` stages it without `dropped`, and the seeded version's drops sit on the seed registry (`seed.dropped`). A version built from seeded parts that a later `pool ingest` reused, with that ingest's registry, counts only the drops recorded on its parts and on that registry. `_labels` is not a valid group segment, so no group can take that name.
- **ingest_id**: `YYYYMMDD-<content sha7>`, the UTC creation date and the first seven hex characters of `content_sha256`. `pool.ingest_id` builds the id.
- **Content identity** (`content_sha256`): a part's content is its tables and its `stats.dropped`. `pool.content_sha256` hashes one `<name>:<sha256>` line per file, sorted by name, then a `dropped:<json>` line of the non-zero counts as sorted, compact JSON when there are any, so a part with no drop, or only zero counts, hashes its tables alone. A part's `source` and `etl` are not hashed: a reused part keeps those of the ingest that staged it. A registry's content is `labels.parquet` together with its `label_mapping`, `seed`, `taxonomy`, `parts` and `dropped`: `pool.registry_content_sha256` hashes the same file lines, then `label_mapping:<json>` and `seed:<json>`, each as sorted, compact JSON (`null` when unset). The label mapping's `git_ref` is not hashed. A `taxonomy:<json>`, `parts:<json>` or `dropped:<json>` line follows only when that field is set; a registry without them hashes its files, label mapping and seed alone. Any difference in the seed, such as another source version pin, in the label mapping, or in the taxonomy, `parts` or `dropped` gives a new registry, even when the labels are the same.
- **Content dedupe:** segdata-etl's `pool/stage.py` dedupes; `stage_part` and `stage_registry` do not.
  - A part is compared only with its group's newest part, staged or published, by `created_at`. When their `content_sha256`, `kind` and `image_store` are equal, that part is reused. An older part with the same content does not stop a new one, so the group's newest part always holds the content just staged.
  - A registry is compared only with the family's newest registry, staged or published, by `created_at`. When their `content_sha256` is equal, that registry is reused. An older registry with the same content does not stop a new one.
  - A new part whose ingest_id an older part of its group already holds, staged or published, raises `ObjectExists` (`_refuse_taken_id` in `pool/stage.py`). A new registry whose ingest_id an older registry of its family holds is refused the same way. This happens when the content reverts on the same UTC day to an older ingest that is not the newest. Staged on a later day, the reverted content gets a new ingest_id.
- **Write order:** the tables go first and `ingest.json` last, on stage and on promote. A part or registry exists once its `ingest.json` does. On stage, a new part or registry folder is filled under `<stage_dir>/.staging/` and moved into place whole, so a failed stage leaves no folder without `ingest.json`.
- **Latest:** there is no mutable pointer. A group's latest part, and a family's latest registry, is the published one with the newest `created_at`. A reused part keeps its original `created_at`. If a group's content reverts to an older part, the reverted content is staged as a new part, so `latest` resolves to it once it is published. To reproduce a specific version, use a `pinned` selection.
- **Registry rule** (`check_registry_superset(prev, new, *, external_ids=False, renamable=("name",))`): neither registry repeats a `label_id`. Every earlier id is in the new registry, with every column except the `renamable` columns unchanged. `renamable` defaults to `name`; a family whose mapping columns may be corrected, such as `mermaid_benthic_attribute` and `mermaid_growth_form`, lists them too. Every added id is above the largest earlier id. A breach raises `SchemaValidationError`. With `external_ids=True`, for a family whose ids an outside source assigns, such as CoralNet, an added id may be any id the earlier registry does not use, so it may fall below the earlier maximum. The other checks are the same. segdata-etl passes the `external_ids` and `renamable` settings of the family (`pool/families.py`): `external_ids=True` for every family but `mermaid`; the default is `False`.
- **Resolve** (`resolve_tables(parts, labels, kind)`): the parts are sorted by group and concatenated. Images are stable-sorted by `image_id` and points by `image_id`, `row`, `col`, so ties keep group order. `labels` comes back whole, not filtered by the parts, and points are `None` for a dense kind. It raises `SchemaValidationError` when the parts disagree on family, kind or image store, a part's kind is not `kind`, or an `image_id` is in more than one part.
- **Resolve counts** (`resolve_label_counts(parts)`): the parts of a dense family are sorted by group, their `stats/label_counts.parquet` tables concatenated and stable-sorted by `image_id`, `label_id`. It raises `SchemaValidationError` when the parts disagree on family, kind or image store, or a part's kind is not `dense`.
- **Read:** `read_part(dirs, bucket, family, ref)` and `read_registry(dirs, bucket, family, ingest_id, sha256)` read from the first of `dirs` (stage or cache roots) that holds the `ingest.json`. They check `ingest.json` against the given sha256, then each file against `ingest.json`.

## Feature sets

A feature set holds one pyspacer feature file per image, computed by one extractor, for one dataset version. The files and the per-version index are stored separately.

- **Files:** `features/<store>/<family>/<image_id>[~<suffix>].featurevector`. `feature_store_name(image_store, bucket)` returns `<store>`: the image store must be in the dataset bucket with prefix exactly `images/<store>/`, else `ValueError`. Versions that share an image store share feature files. `feature_store_family_prefix(image_store, bucket, family)` returns `features/<store>/<family>/`, and `feature_file_key(image_store, bucket, family, image_id, suffix=None)` returns a file's key. A `suffix` is one or more key segments joined by `~`, such as `0a1b2c3d~p9f8e7d6c`. `layout.FEATURE_EXTENSION` is `.featurevector`. The family's `_extractor_spec.json` sits beside the files. The writer puts the feature files; the spec never writes a `.featurevector`.
- **Writers:** a writer of `.featurevector` files calls `claim_extractor(client, bucket, image_store, family, extractor)` before it writes any file into a family. It puts each file with `If-None-Match: *` and `ChecksumAlgorithm='CRC64NVME'`, so the object carries a CRC64NVME checksum; `segdata features attach` (segdata-etl) refuses to adopt a family file without one. `claim_extractor` writes `_extractor_spec.json` (`extractor_spec_bytes(extractor)`) if it is absent, or checks that the stored one has the same four identity values, else `ExtractorMismatch`. `segdata promote` calls it before it copies a staged set's vectors. An extraction job outside this repository, such as mermaid-classifier's `build_feature_set.py`, calls it and then writes vectors into the family directly; `claim_extractor` is the one S3 write in this package for that reason. `check_claimed_extractor` makes the same check and writes nothing.
- **Index:** `datasets/<d>/<v>/features/<family>/index.parquet` lists the files that belong to the version. `layout.FEATURE_SETS_DIR` is the `features` folder of the version. `manifest.json` in the same prefix is written last. It records the dataset `Pin`, the family, the extractor spec, the index's sha256, row count and size, `stats` (`n_images`, `n_missing`) and the ETL provenance. Its sha256 pins the set. `FeatureSetManifest`, `FeatureSetStats` and `FeatureSetPin` are in `manifest.py`. A `FeatureSetPin` holds the dataset `Pin`, the family and the set manifest's sha256.
- **Names:** `store`, `family` and each `~`-separated part of `suffix` match `[a-z0-9][a-z0-9._-]*` and contain no `..`. `image_id` is not checked against this pattern.

Immutability:

- A published version's manifest and tables never change.
- Feature sets are add-only. Each set is write-once and pinned by its own sha256, and publishing one does not touch the dataset manifest or any earlier set.
- A wrong or incomplete feature set cannot be rewritten. Stage and publish the corrected one under a new family name.
- A reader fetches only what a manifest names.

`index.parquet` columns (`schema.FEATURE_INDEX_SCHEMA`):

| Column | Type | Null |
|---|---|---|
| `image_id` | string | no |
| `key` | string | no |
| `etag` | string | no |
| `size` | int64 | no |
| `crc64nvme` | string | yes |
| `n_points` | int32 | no |

`stage.stage_feature_set(stage_dir, *, dataset_dirs, bucket, dataset, family, index, extractor, allow_missing=False, etl_package, etl_command, repo)` returns a `FeatureSetPin`. It writes `index.parquet` and then `manifest.json` to `<stage_dir>/<bucket>/datasets/<d>/<v>/features/<family>/`. `segdata promote` publishes those bytes unchanged. All checks run before the first file is written:

- `repo` is a `git.Publishable`. The stage refuses it when its git state is dirty or unpushed ([Guarantees](#guarantees)). The manifest records the ETL provenance, as `stage_dataset` does.
- The dataset manifest is read from the first of `dataset_dirs` that holds it, else `ManifestNotFound`. It is verified against `dataset`, and `images.parquet` against the manifest. Pass the stage directory for a version staged alongside, or the cache that `sync_tables` filled for a published one.
- `index` conforms to `FEATURE_INDEX_SCHEMA`, else `SchemaValidationError`.
- The dataset's image store is `images/<store>/` in `bucket`, else `ValueError`.
- Every `image_id` is an image of the version, and none repeats.
- Every `key` is that image's own file under `features/<store>/<family>/`: `<image_id>.featurevector` or `<image_id>~<suffix>.featurevector`, the suffix as above. No two rows share a `key`.
- A version image the index leaves out is refused unless `allow_missing` is true. The count is recorded in `stats.n_missing`.
- `extractor` holds `class_path`, `crop_size`, `feature_dim` and `weights_sha256`, else `ValueError`. The manifest records it whole; promote writes `_extractor_spec.json` from it.
- The set is not staged yet, else `PublishRefused`.

Staging does not look at the feature files: it does not check that they exist, that `etag` or `size` match them, or that `n_points` matches the image's points. The caller checks point coverage; segdata-etl's `gather_features` does.

## Cache layout

Without a resize spec, `sync` writes every object to `<cache_dir>/<bucket>/<key>`, the same key as on S3, so `read` finds a file from the manifest alone. Manifests and tables always use this layout.

With a spec, `sync` writes each image and mask to `<cache_dir>/resized/<spec id>/<bucket>/<key>` and does not cache the original. Two specs share one cache without interfering. `resized/<spec id>/.index/` folders, left by earlier versions of `sync`, are ignored and can be deleted.

After a dataset version syncs, `sync` writes a new marker file at `<cache_dir>/synced/<spec id or original>/<bucket>/<dataset>/<version>/<uuid>.json`, with `original` for a dataset that has no spec. The file holds the resize spec (or null), the groups that sync synced (`"all"` when the selection is `None`) and `skipped`, the ids of images left out because their original does not decode (see [Sync](#guarantees)). A marker without `skipped` reads as an empty list. It is written atomically once that version's images verify, so an interrupted multi-dataset sync leaves no marker for the version it was syncing, while markers for versions that finished earlier remain, and `sync` never reads or changes an existing marker, so concurrent syncs of one version do not overwrite each other. `open_version` reads every marker file in the directory and requires at least one. Its groups are the union of the files' groups, where `"all"` absorbs the rest. The union of the files' `skipped` ids is left out of `images`, `points` and `label_counts`. A marker file that cannot be parsed raises `CorruptSyncMarker` naming its path. `sync.write_sync_marker(cache_dir, bucket, pin, resize, groups, *, namespace=None, skipped=frozenset()) -> Path` writes one new marker file and returns its path. `groups=None` records all groups, and `namespace` defaults to the resize id.

`sync_tables` writes its marker to `<cache_dir>/synced/tables/<bucket>/<dataset>/<version>/<uuid>.json` instead, in the same format with no groups. `open_version` never reads it, so it raises `NotSynced` for a version synced only that way; `open_tables` accepts it, or the marker of any resize id.

`sync_feature_set` writes `<cache_dir>/synced/features/<family>/<bucket>/<dataset>/<version>/<uuid>.json` after every selected feature file verifies. It holds `feature_set_sha256` and `image_ids` (the synced ids, or `"all"`). `open_feature_set` requires at least one such file for the family. `tables` and `features` are reserved marker namespaces, never resize ids.

A resized file keeps the source key name, so a key ending `.png` may hold JPEG bytes. Read the format from `media_type` in the images table that `open_version(resize=...)` returns, not from the file extension.

`DatasetVersion.image_path` and `mask_path` return the cached path for an `images` row, in the layout of the version's `resize`. A key that would leave the cache is refused.

## Resize rule

- Images are decoded with JPEG draft mode, then scaled with Lanczos (or the spec's filter) to `int(edge * (max_edge / longest))` on each edge. Because the float product is truncated, a few sizes come out one pixel short, for example 2215 to 2047 at `max_edge=2048`.
- Originals are decoded only as JPEG or PNG, and masks only as PNG. An original or mask in another format, or one Pillow cannot fully decode (such as a truncated JPEG), is skipped; see [Sync](#guarantees).
- Each scaled edge is at least 1 px: a 10000x3 image at `max_edge=2048` becomes 2048x1.
- A JPEG in RGB or L mode within `max_edge` is cached byte for byte. Any other image is re-encoded as JPEG.
- Masks are scaled to their image's new size with nearest-neighbour and stay PNG.
- `open_version(resize=)` reports the resized `width` and `height` and `media_type` `image/jpeg`. It scales `points` from the recorded original size, with floor and then a clamp to the image. It reads no images. `size`, `etag`, the CRC columns and their mask counterparts still describe the S3 original.

## Splits

`splits.py` defines the split file: a CSV that assigns each dataset group to `train`, `val`, `test` or `excluded`. It does not choose the assignment.

- **Columns:** `group` and `split` are required. `source_id` and `split_group` are optional, and other columns are allowed. A blank `split_group` means the row has none, and the straddling check skips it.
- `read_split_file(path)` returns the file as a table of string columns. It raises `SplitFileInvalid` if a required column is missing, a `split` value is not `train`, `val`, `test` or `excluded`, a group appears twice, or a `split_group` spans more than one split.
- `check_coverage(split_file, dataset, groups)` raises `SplitCoverageError` if `groups` holds a group the file does not list. A group listed as `excluded` counts as listed, so a version may hold it. Groups the file lists but `groups` lacks are allowed.
- `excluded` marks a group that is kept in the version but not used for training. A data config's `use:` accepts only `train`, `val` and `test`, so a `use:` selection never picks an `excluded` group. A data config block with `groups: all` or named groups selects by name, bypasses the split file, and includes excluded groups.
- `coverage_checker(split_files)` takes a mapping from dataset name to split file and returns the `check_split` callback for `sync`. It checks the mapped datasets and skips the others.

```python
sync(client, pins, cache_dir, bucket=bucket,
     check_split=coverage_checker({"coralnet": Path("configs/splits/coralnet.csv")}))
```

`mermaidseg/data/sync.py` passes this callback in `run_sync`, so a sync fails before any image download when a pinned version has an unlisted group.

## Guarantees

Stage:

- `stage_dataset` and `stage_taxonomy` write under `<stage_dir>/<bucket>/<key>`, the cache layout, and write nothing to S3.
- Every file is write-once and created exclusively, so a concurrent writer cannot replace one. An existing file with identical bytes counts as written, so a rerun after a partial stage adopts the tables already there; an existing file with other bytes raises `ObjectExists`.
- Table files are written first and `manifest.json` last. A version folder without a manifest is an incomplete stage.
- The stage functions take a required keyword `repo: git.Publishable`, which `git.publishable_repo(start)` returns. Before any file is written, they call `git.refuse_unpublished` on that `Publishable`'s recorded git state and raise `PublishRefused` for a dirty tree (tracked files only) or a `HEAD` that no remote branch contains. `publishable_repo` raises `FileNotFoundError` when no directory at or above `start` holds both `.git` and `uv.lock`. The manifest records the git SHA and the sha256 of `uv.lock` from it.
- `stage_dataset`, `stage_taxonomy` and `stage_feature_set` raise `PublishRefused` before any file is written when the version or set directory already holds a `manifest.json` (`stage.refuse_if_staged`). A rerun after a partial stage, with tables but no manifest, still adopts the tables already there.
- With `parents` (a version 1 manifest), `stage_dataset` reads the first parent's manifest and tables from the first of `parent_dirs` that holds the manifest, checks them against the `ParentRef` and the manifest, and records the diff from that parent.
- Before any file is written, `stage_dataset` runs `schema.validate_dataset_tables`. `points.parquet` is present exactly for a points version. `image_id` and `label_id` are unique. Every `label_id` in `labels.parquet` is at least 1, because 0 is background in the trainer's global ids (`offset + label_id`). Label names are unique when case-folded. Every `label_id` in `points.parquet` and in `stats/label_counts.parquet` is a `label_id` of `labels.parquet`. `mask_key`, `mask_etag` and `mask_size` are set on every image of a dense version and `mask_key` on none of a points version. A failure raises `SchemaValidationError`. `open_version` and `open_tables` run the same check on the cached tables, so a version published before a rule existed fails on read.
- Before any file is written, `stage_taxonomy` runs `schema.validate_taxonomy_tables`: ids are unique in both tables, every `parent_id` is a benthic attribute id, and the parent graph has no cycle (a self-parent included). A failure raises `SchemaValidationError`.
- `stage_dataset(taxonomy=...)` records the taxonomy pin in the manifest's `taxonomy` field. Without it, `manifest.json` has no `taxonomy` key.
- The same tables always serialize to the same bytes.

Sync:

- Order of checks: `max_workers` (before any S3 call), every manifest against its pin, every table against its manifest sha256, the `selection` and `resize` checks, `check_split` for each dataset, then the images. A failure before the images downloads no image. `check_split` is a callable `(dataset, groups) -> None` that receives the groups in the dataset's `images.parquet`. Callers pass `coverage_checker(split_files)` for it (see [Splits](#splits)).
- An image or mask that is absent fails the sync with `ImageMissing`. A changed object also fails.
- Images and masks are fetched with `IfMatch` on the recorded ETag.
- With a resize spec, the original is verified (`IfMatch`, size, MD5, CRC64NVME) before it is resized, and only the result is written. The output is written atomically, to a temporary file that is then renamed.
- An original or mask that matches its checksums but does not decode does not fail the sync. Its image gets no resized output, its id goes into the marker's `skipped` list and `DatasetSyncResult.skipped`, and `scripts/sync_data.py` prints the count and ids. A later sync downloads it again and skips it again.
- After resizing, the output's pixel size is checked against the size computed from the row's `width` and `height`. A mismatch raises `ChecksumMismatch` and nothing is cached.
- On a cache hit for a resized output, `sync` reads the output's pixel width and height from its header and compares them with the size computed from the row's `width` and `height`. A different size, or a header that cannot be read, raises `ChecksumMismatch`. The content is not hashed again and the original is not downloaded again.
- The worker pool starts only after every check above. Results are taken in row order, so the error raised matches a serial run.
- An original above twice Pillow's `Image.MAX_IMAGE_PIXELS` fails the sync with `DecompressionBombError`; one between the limit and twice it only warns.
- Cached files are verified locally and never downloaded again on a mismatch. Manifests are checked by sha256 against their pin. Each table is checked by size and sha256 against its manifest entry (`manifest.check_file_entry`). Images and masks are checked by size and, for a single-part ETag, by MD5; a multipart ETag gets no MD5 check. When `images.parquet` records `crc64nvme` or `mask_crc64nvme`, sync also checks it with awscrt, on a cache hit and on a download. A row without a recorded CRC gets only the size and single-part MD5 checks.

## Errors

Data, cache and publish problems raise a subclass of `errors.SegdataError`. A mistake in a caller's own argument raises a plain `ValueError`. Key and path guards, such as a key segment check or a key that would leave the cache, also raise `ValueError`, whatever the value's source, including a manifest. A subclass that stands in for a builtin error also derives from it, so an existing `except ValueError` or `except FileNotFoundError` still catches it.

| Class | Raised when |
|---|---|
| `DirtyTree` | `git.clean_git_state` finds tracked files that differ from `HEAD`, or an `inputs` path that is untracked or outside the repo. |
| `PublishRefused` | `git.publishable_repo` finds a dirty or unpushed tree. A stage function finds a dirty or unpushed `Publishable`, or a version or set whose directory already holds a `manifest.json`. |
| `ObjectExists` | A write-once staged file exists with different bytes. |
| `SchemaValidationError` | A table fails its schema, the cross-table rules or the taxonomy rules. A pool part fails the part rules, a label registry does not extend the earlier one, or `resolve_tables` finds parts that disagree or share an `image_id` (see [Pool](#pool)). `resize.scale_points`, and `open_version` with a resize spec, find a point whose `image_id` is absent from `images`. Also a `ValueError`. |
| `PinMismatch` | A manifest's sha256 differs from its pin, or a feature-set manifest differs from its sha256 or records another dataset manifest sha256. Also a part's or registry's `ingest.json` differs from the sha256 given to `read_part` or `read_registry`. |
| `ManifestNotFound` | A pinned manifest is absent from the bucket (`sync`, `sync_tables`, `sync_feature_set`, `check_published_manifest`); the message is its `s3://` URI. Also a parent manifest is in none of the `parent_dirs` given to `stage_dataset`, or an `ingest.json` is in none of the `dirs` given to `read_part` or `read_registry`. |
| `ChecksumMismatch` | A table, feature index, feature file, image or mask differs from its recorded checksum or size, or a cached resized output's header pixel size differs from the expected size or cannot be read. |
| `ImageChanged` | An image or feature file no longer matches its recorded ETag. |
| `ImageMissing` | An image or mask is absent. |
| `SplitFileInvalid` | `splits.read_split_file` finds a missing required column, an unknown `split` value, a repeated group or a `split_group` in more than one split. Also a `ValueError`. |
| `SplitCoverageError` | A dataset version has a group that its split file does not list. |
| `ExtractorMismatch` | A family's stored `_extractor_spec.json` differs from the given extractor in `class_path`, `crop_size`, `feature_dim` or `weights_sha256`. |
| `FeatureIndexInvalid` | A feature index names an image outside the version, repeats one, has a `key` that is not its image's file, repeats a `key`, or leaves images out without `allow_missing`. Also `sync_feature_set` with an `image_ids` entry absent from the index. |
| `FeatureMissing` | A selected feature file is absent from the bucket. |
| `NotSynced` | `open_version` finds no marker for the resize spec (including a tables-only sync), `open_tables` finds neither a tables-only nor an image marker, or `open_feature_set` finds no feature marker. |
| `NotCached` | A `read` function finds a manifest or table that is not in the cache. A subclass of `NotSynced`, and also a `FileNotFoundError`. |
| `CorruptSyncMarker` | A marker file cannot be parsed. |
| `ImageUndecodable` | Internal to `sync`: an image or mask matches its checksums but cannot be decoded. `sync` catches it and skips the image. Names the S3 key. |

`sync` also raises `ValueError` for a `selection` that names an unpinned dataset or an absent group, a `resize` that names an unpinned dataset, or `max_workers` below 1. These are caller-argument mistakes.

## Tests

```bash
uv run --package segdata-spec --group tests pytest packages/segdata-spec/tests
```

The tests use an in-memory S3 fake. `pytest-socket` blocks every host except localhost.
