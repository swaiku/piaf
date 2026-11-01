# modelling/data/

Owner: P1. DVC tracks everything here, not Git. The `raw/` folder is ignored by Git.

## Planned sources

| Dataset | Use | Source | Notes |
|---|---|---|---|
| RoverPi (COCO) | detector (counting) | Roboflow Universe, `reece/roverpi-v3` version 18, Public Domain | 952 images but only 344 photos; 340 kept after removing duplicates, with 604 pigeons, mostly one per photo; see [RoverPi: what is really in it](#roverpi-what-is-really-in-it) |
| iNaturalist, 3 species | classifier | iNaturalist API (research-grade observations, CC licenses) | about 300 images per species to download |
| Other birds | the `other` class | iNaturalist (sparrow, crow, duck and so on) | to build |
| Phone photos | real-world test, later training | photos taken with phones | to annotate; this is the most important set |
| User corrections | retraining | `pigeon-api` | consent required |

Respect the licenses. Do not redistribute iNaturalist photos without checking each image's license.

## Layout

```
data/
├─ raw/                  downloads as delivered, ignored by Git, DVC outputs
│  ├─ inat/              stage download_inat: photos per class and metadata.csv
│  └─ roverpi/           stage download_roverpi: the Roboflow COCO export
├─ interim/inat_crops/   bird crops (notebook 2_crop_birds.py)
├─ curation/             small hand-made decisions, in Git
│  ├─ inat_review.csv           manual review of the species crops
│  ├─ test_set.csv              frozen species test set
│  ├─ roverpi_originals.csv     checked non-mosaic copy for RoverPi photos
│  └─ detection_test_set.csv    frozen detection test set
└─ processed/
   ├─ species/           stage prepare_species_data: split.csv, excluded.csv, quality.json
   └─ detection/         stage prepare_detection_data: YOLO images/ and labels/, data.yaml,
                         metadata.csv, excluded.csv, quality.json
```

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

**The real boxes.** 604 pigeons in the 340 photos kept (see Cleaning below), not 3,732. The mosaics inflate the count, and pigeons cut at a mosaic's seams count as whole ones. Most photos show a single pigeon, close up:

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

**Our split.** One image per photo, 70 / 15 / 15, stratified by pigeon count (1, 2–4, 5+) so flocks are in every split:

| Split | Photos | Pigeons | Flocks (5+) |
|---|---|---|---|
| train | 238 | 441 | 11 |
| valid | 51 | 72 | 2 |
| test (frozen in `curation/detection_test_set.csv`) | 51 | 91 | 2 |

**Limit.** RoverPi says little about counting: with one pigeon in most photos, answering "1" is almost always right. The test set has only 2 flocks. The real counting test needs group photos: the phone photos, or another dataset with flocks.

## To do

- [x] Initialize DVC.
- [ ] Set the DVC remote to Google Cloud Storage once the bucket exists.
- [x] Define the layout: `raw/`, `interim/`, `processed/detection/`, `processed/species/` (see [Layout](#layout)).
- [ ] Document each dataset: source, license, date, image count, classes (RoverPi done, see above).
- [x] Split without leakage, by photographer or observation instead of by image (species: stage `prepare_species_data`; detection: by source photo, stage `prepare_detection_data`).
- [x] Define and freeze the test set: the same images for every model, never touched (species: `curation/test_set.csv`; detection: `curation/detection_test_set.csv`).
- [ ] Define the crop format for the classifier (margin around the box, size).
- [x] Automatic quality checks (corrupt images, duplicates, class imbalance): stage `prepare_species_data`, report in `processed/species/quality.json`.
- [ ] Run the quality checks in CI (needs the data in the Google Cloud bucket).
- [ ] Define how a photo corrected by a user becomes a new dataset version.
