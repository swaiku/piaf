# modelling/data/

Owner: P1. DVC tracks everything here, not Git. The `raw/` folder is ignored by Git.

## Planned sources

| Dataset | Use | Source | Notes |
|---|---|---|---|
| RoverPi v3 (COCO) | detector (counting) | Roboflow Universe | 952 images, 3,732 boxes, one class `pigeon` |
| iNaturalist, 3 species | classifier | iNaturalist API (research-grade observations, CC licenses) | about 300 images per species to download |
| Other birds | the `other` class | iNaturalist (sparrow, crow, duck and so on) | to build |
| Phone photos | real-world test, later training | photos taken with phones | to annotate; this is the most important set |
| User corrections | retraining | `pigeon-api` | consent required |

Respect the licenses. Do not redistribute iNaturalist photos without checking each image's license.

## To do

- [x] Initialize DVC.
- [ ] Set the DVC remote to Google Cloud Storage once the bucket exists.
- [ ] Define the layout: `raw/`, `interim/`, `processed/detection/`, `processed/species/`.
- [ ] Document each dataset: source, license, date, image count, classes.
- [ ] Split without leakage, by photographer or observation instead of by image.
- [ ] Define and freeze the test set: the same images for every model, never touched.
- [ ] Define the crop format for the classifier (margin around the box, size).
- [ ] Automatic quality checks (corrupt images, duplicates, class imbalance), wired into CI.
- [ ] Define how a photo corrected by a user becomes a new dataset version.
