# modelling/data/

Owner: P1. DVC tracks everything here, not Git. The `raw/` folder is ignored by Git. `uv run dvc pull` gets it from the team's bucket (see the modelling README, "Get the data").

## Planned sources

| Dataset | Use | Source | Notes |
|---|---|---|---|
| RoverPi (COCO) | detector (counting) | Roboflow Universe, `reece/roverpi-v3` version 18, Public Domain | 952 images but only 344 photos; 325 kept after removing duplicates and near-copies, with 589 pigeons, mostly one per photo; see [RoverPi: what is really in it](#roverpi-what-is-really-in-it) |
| iNaturalist, 3 species | classifier | iNaturalist API (research-grade observations, CC licenses) | about 300 images per species to download |
| Other birds | the `other` class | iNaturalist (sparrow, crow, duck and so on) | to build |
| Phone photos | real-world test, later training | photos taken with phones | to annotate; this is the most important set |
| App photos | student training | the app's Supabase bucket `dataset` (stage `download_app_photos`) | consent for training, EXIF removed by the app, user count |
| Reviewed species | student training | corrections in `pigeon-api` checked against the consented photo | one reviewed label per selected bird |

Respect the licenses. Do not redistribute iNaturalist photos without checking each image's license.

## Layout

```
data/
├─ raw/                  downloads as delivered, ignored by Git, DVC outputs
│  ├─ inat/              stage download_inat: photos per class and metadata.csv
│  ├─ roverpi/           stage download_roverpi: the Roboflow COCO export
│  └─ app/               stage download_app_photos: consented app photos and metadata.csv
├─ interim/inat_crops/   bird crops, 224 px (stage crop_species)
├─ curation/             small hand-made decisions, in Git
│  ├─ inat_review.csv           manual review of the species crops
│  ├─ app_species_review.csv    reviewed bird boxes and species on consented app photos
│  ├─ test_set.csv              frozen species test set
│  ├─ roverpi_originals.csv     checked non-mosaic copy for RoverPi photos
│  └─ detection_test_set.csv    frozen detection test set
└─ processed/
   ├─ species/           stage prepare_species_data: split.csv, excluded.csv, quality.json
   └─ detection/         stage prepare_detection_data: YOLO images/ and labels/, data.yaml,
                         metadata.csv, excluded.csv, quality.json
```

## From a correction to a training crop

The correction's `image_id` and `object_id` must identify the consented JPEG and the specific bird. `download_app_photos` preserves `install_id`, `image_id` and `image_sha256` from Supabase in `raw/app/metadata.csv`. The additive database migration and the separate app's required producer change are described in [mobile photo identity](../../docs/mobile-app.md#photo-identity-for-retraining).

Prepare a private SQLite snapshot of the ingestion database with SQLite's backup command (do not copy a live WAL database's main file alone). From `modelling/`, resolve the stored corrections:

```sh
uv run python src/scripts/resolve_app_feedback.py --database /private/events-snapshot.db
```

This reads the snapshot without changing it. `raw/app/feedback_resolution.json` keeps **every correction**, its original event and its resolution status. A missing image link is `pending_image_link`, not a discarded correction. Pending telemetry, conflicting links, changed JPEGs and unverified dimensions have separate statuses. The resolver joins by installation and image, then selects the bird using `object_id` in the original telemetry. It checks the JPEG's SHA-256, upright dimensions and the original prediction before proposing its box and corrected species. Equal-time edits remain ambiguous; a newer correction supersedes an older one.

For historical samples whose source identifiers were not copied, prepare a **private verified link file** with these columns:

```csv
install_id,image_id,file,image_sha256
```

Use the original app/storage records to establish the link; a similar timestamp or a visually similar bird is not proof. `file` is the downloaded `<sample id>.jpg`; `image_sha256` is the lowercase SHA-256 of its exact bytes. Pass `--links /private/historical-links.csv` when resolving. Rerun against the same snapshot after repairing a link: the original correction becomes available without reentering it. If the original records cannot identify the JPEG, the correction remains pending until that evidence is recovered.

The model iteration workflow accepts the species corrected by the user after the resolver checks the photo identity, bird identity, JPEG checksum, image dimensions, consent and latest correction. It refreshes the Supabase inventory and reads a consistent backup of the existing API's SQLite database automatically. An alert-triggered run stops before training if none of the alerted model's corrections can be resolved. The simulator exercises the same importer and resolver policy using generated input records.

The standalone CLI keeps explicit review as its default. Inspect each `ready_for_review` candidate's actual JPEG and bird box. Record the decision in a private CSV, binding it to the event and the checked JPEG:

```csv
event_id,image_sha256,decision
```

`decision` is `approved` or `pending`. Run again with `--decisions /private/feedback-decisions.csv` (and `--links` when needed). This replaces `raw/app/feedback_review.csv` with the currently approved, resolvable corrections. A changed hash, conflicting labels or a newer unapproved edit cannot reuse an old approval. Keep passing the decisions file on each refresh. The standalone CLI can use the workflow's policy with `--accept-user-corrections`; explicit `pending` decisions still prevent acceptance. Use a fresh snapshot and rerun the resolver before preparing each training lot.

`label_app_photos` automatically reads this generated review alongside the existing `curation/app_species_review.csv`. It rechecks the JPEG hashes before creating crops. Crop metadata carries `event_id`, `image_id`, `object_id` and `image_sha256` for feedback-derived crops. The downloaded inventory remains the authority for consent and moderation: a historical link cannot restore a removed photo. DVC tracks the generated files under the private `raw/app/` output, and reruns labelling when that data changes. Do not commit event snapshots, link files, decisions or generated feedback reports to Git.

Legacy hand-reviewed boxes remain supported in `curation/app_species_review.csv`: sample filename, box as `xmin,ymin,xmax,ymax` normalized to the upright JPEG, and label (`feral_pigeon`, `wood_pigeon`, `collared_dove` or `other`). A legacy row conflicting with a resolved correction's species stops labelling with `Invalid or duplicate box in app species review`; resolve that specific disagreement before training. For a group photo, each verified bird gets its own row. Once a photo has reviewed boxes, its unreviewed birds are left out.

`label_app_photos` joins the review with the current consented photo inventory. Removed and moderated photos contribute no crops. Reviewed labels supply the student's hard targets, including when the teacher is uncertain. DVC hashes the crop dataset used in training. Validation and the frozen test sets stay on their existing sources. The hand-written CSV carries only the training sample filename, box and label. Keep source events and photos in their private stores.

## RoverPi: what is really in it

Read this before using RoverPi or quoting its numbers. Measured on 2026-11-01.

**Source.** [Roboflow Universe](https://universe.roboflow.com/reece/roverpi-v3), workspace `reece`, project `roverpi-v3`, version 18. "v3" is part of the project name, not the version. Version 18 is the latest (the API lists versions 1 to 18) and the one the root README's numbers describe: 952 images, 3,732 boxes, `train` with 912 images and 3,645 boxes. License: Public Domain. One class (the labels `Pigeon`, `pigeon` and `Feral-Pigeon` are merged by Roboflow).

**Only 344 real photos.** The 952 images are 344 photos plus 608 images that Roboflow generated (augmentation). The dataset author asked Roboflow to triple the training set, so each of the 304 training photos exists as 3 copies:

- one near-original (resized to 512 × 512 with black bars);
- 2 mosaics: 4 training photos shrunk into a 2 × 2 grid, then flipped, rotated by ±10°, with brightness, exposure, blur and noise changed.

`valid` (20) and `test` (20) are originals only: Roboflow never augments them. Evidence:

- the file names `<source>.rf.<hash>.jpg` reduce to 344 sources, with exactly 3 copies per training photo;
- Roboflow's own `README.roboflow.txt` in the export says "3 versions of each source image";
- the Roboflow API reports `images: 344` for the project;
- checked by eye.

**The real boxes.** 604 pigeons in the 340 distinct photos (before near-copies are removed, see below), not 3,732. The mosaics inflate the count, and pigeons cut at a mosaic's seams count as whole ones. Most photos show a single pigeon, close up:

| Pigeons in the photo | Photos (after cleaning) |
|---|---|
| 1 | 293 |
| 2 to 4 | 32 |
| 5 or more (flocks, up to 38) | 15 |

**Why we drop the generated copies.**

1. **Leakage.** A mosaic mixes 4 photos, and Roboflow does not record which ones. With our own split, pieces of a test photo would remain in `train` inside mosaics, and the test scores would be too good. The author's split does not have this problem, because its mosaics only mix training photos. But its test set is 20 photos, too few to measure anything: one wrong photo moves the score by 5%.
2. **No gain.** YOLO applies the same augmentations during training (mosaic, flip, rotation, colour, blur), freshly random at every epoch, instead of 2 fixed copies per photo.

To check this claim, train once with and once without the generated copies, and compare on the same frozen test set. DVC and MLflow make that comparison cheap.

**How `prepare_detection_data` keeps one image per photo.** A mosaic is cut by a straight seam across the whole image in both directions. The copy with the weakest seams is kept (`seam_score`).

Against the 265 training photos that also exist untouched in version 1 of the project, this picks the right copy 262 times. The 3 misses are photos of fences and cages, whose straight lines look like seams. The 39 photos with no version 1 reference were checked by a person, copy by copy: 1 more miss.

`curation/roverpi_originals.csv` records the checked copy for 58 photos: the 39 checked by a person (`checked_by: human`), and the 19 close calls settled against version 1 (`checked_by: v1 reference`), 3 of them misses. The 4 misses are corrected there. Any new close call is printed as a warning, to check and add to that file.

**Cleaning.** 4 photos are exact duplicates of another photo under a different name (same image uploaded twice) and are excluded. That leaves 340 photos.

**Near-copies.** The perceptual hash only catches copies that are the same image resized. RoverPi also holds:

- **the same web photo under several names**, cropped or letterboxed (`Rock-Pigeon-195` and `feralpigeon4`; `116`, `download-2-` and `ia_100000154`);
- **burst shots** from the pigeon loft: the same bird on the same perch, seconds apart (`IMG_4630` and `IMG_4631`).

These are found with image features (DINOv2-small) instead of the hash. Photos at least 0.92 similar form a group, and a group always stays in one split. Checked by eye: above 0.92, the same photo or a burst shot; below about 0.90, different photos. Both values are in `params.yaml`. Where a group holds a frozen test photo, only that test photo is kept: 12 train and valid copies of test photos, and 3 extra copies inside the test set, are excluded (`near_duplicate_of:<test photo>` in `processed/detection/excluded.csv`). They are all single pigeons. That leaves 325 photos.

`quality.json` reports `max_cross_split_similarity`, the highest similarity between two photos in different splits, and the stage stops if it reaches the threshold.

**Our split.** One image per photo, 70 / 15 / 15, stratified by pigeon count (1, 2–4, 5+) so flocks are in every split:

| Split | Photos | Pigeons | Flocks (5+) |
|---|---|---|---|
| train | 230 | 438 | 11 |
| valid | 47 | 63 | 2 |
| test (frozen in `curation/detection_test_set.csv`) | 48 | 88 | 2 |

The frozen file still lists 51 photos: the 3 test copies are excluded, not deleted from it, and the stage reports them as `test_set_missing`.

**Limits.**

- RoverPi says little about counting: with one pigeon in most photos, answering "1" is almost always right. The test set has only 2 flocks. The real counting test needs group photos: the phone photos, or another dataset with flocks.
- The `IMG_45xx` to `IMG_47xx` photos (112, a third of the set) come from one session in a pigeon loft. Even without near-copies, the same birds and cages are in every split, so scores on these photos are likely better than on photos from elsewhere.

## To do

- [x] Initialize DVC.
- [x] Set the DVC remote to Google Cloud Storage: `gs://piaf-hesso-machledata-dvc` (private, `europe-west6`).
- [x] Define the layout: `raw/`, `interim/`, `processed/detection/`, `processed/species/` (see [Layout](#layout)).
- [ ] Document each dataset: source, license, date, image count, classes (RoverPi done, see above).
- [x] Split without leakage, by photographer or observation instead of by image (species: stage `prepare_species_data`; detection: by source photo, stage `prepare_detection_data`).
- [x] Define and freeze the test set: the same images for every model, never touched (species: `curation/test_set.csv`; detection: `curation/detection_test_set.csv`).
- [x] Define the crop format for the classifier: 15 % margin around the box, square, 224 px, made by stage `crop_species` (settings in `params.yaml`).
- [x] Automatic quality checks (corrupt images, duplicates, class imbalance): stage `prepare_species_data`, report in `processed/species/quality.json`.
- [x] Run the quality checks in CI (`.github/workflows/data-checks.yml`, on the self-hosted runner that can pull the bucket).
- [x] Define how a reviewed correction becomes a new dataset version.
