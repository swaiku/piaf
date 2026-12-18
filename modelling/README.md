# modelling/

Data, models and the training pipeline. Owners: P1 (data, detector, counting evaluation) and P2 (classifier, distillation, quantization, release). The exploration notebooks are in `notebooks/`; the pipeline (`src/`, `dvc.yaml`) is still to write, and this README lists what to build.

## Setup and run

Everything is run from this folder with [uv](https://docs.astral.sh/uv/) and Python 3.12.

### 1. Install

PyTorch comes in one build per machine, so pick **exactly one** extra. A plain `uv sync` installs no PyTorch.

```sh
cd modelling
uv sync --extra cpu      # no GPU
uv sync --extra rocm     # AMD GPU (ROCm)
uv sync --extra cu128    # NVIDIA GPU (CUDA 12.8)
```

This also installs the export tools (`litert-torch`, `ai-edge-quantizer`, the LiteRT interpreter), which the `quantize_export` and `evaluate_exported` stages need. PyTorch is converted straight to `.tflite`; TensorFlow and ONNX are not installed. `litert-torch` requires `torch<2.15`.

To check that the GPU is seen (on ROCm, PyTorch reports an AMD GPU as `cuda`):

```sh
uv run python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
```

The ROCm index in `pyproject.toml` is `rocm7.2`: if your ROCm is older, change that URL. The first run of a notebook downloads pretrained weights, so it needs internet.

### 2. Get the data

`data/` is not in Git (see `data/README.md`). The quickest way is to pull it, with the models, from the team's DVC remote, the private bucket `gs://piaf-hesso-machledata-dvc` (needs access to the Google Cloud project `piaf-hesso-machledata`):

```bash
gcloud auth application-default login   # once, with the account that has access
uv run dvc pull
```

After a `dvc repro` that changes data or models, `uv run dvc push` uploads them, and the `dvc.lock` committed in Git records which version goes with the code.

To rebuild everything from the sources instead, download the photos with `uv run dvc repro download_inat` (about 3 minutes, needs internet), or copy an existing `data/` folder. The classifier trains on crops of one bird, made by `uv run dvc repro crop_species` (a few minutes): our fine-tuned detector (the one the app runs), its most confident box at the threshold of `choose_threshold`, a 15 % margin and a square crop resized to 224 px, the format agreed with P2 (settings in `params.yaml`). That detector learned the iNaturalist birds from boxes made by a generic COCO detector (stage `pseudo_label_inat`), because RoverPi alone missed too many doves and `other` birds. Then run notebooks 3 and 4 of `1_data_preparation` in order. The download is repeatable: the same `params.yaml` and the same `data/curation/inat_review.csv` give the same images on every machine, unless a photo was deleted or its license changed on iNaturalist since (the script prints those). Every image already reviewed is fetched again. The photos come from iNaturalist (CC0 and CC-BY only), and `data/ATTRIBUTIONS.md` lists their credits.

Then clean and split them with `uv run dvc repro prepare_species_data`. It excludes the photos rejected in the review, corrupt or too small files and duplicates, and splits by photographer into `data/processed/species/split.csv` (`train` with a cross-validation `fold`, or `test`). The test set is frozen in `data/curation/test_set.csv` (in Git): it never changes, and new photos of a test photographer are excluded. `uv run dvc metrics show` prints the quality report. The frozen test set was created once with `uv run python src/scripts/prepare_species_data.py --freeze-test`, which refuses to run again while the file exists.

The detection data (RoverPi) comes from Roboflow and needs a free Roboflow API key: copy `.env.example` to `.env` (ignored by Git) and fill in `ROBOFLOW_API_KEY`. Then `uv run dvc repro prepare_detection_data` downloads RoverPi version 18 and keeps one image per photo, dropping the mosaics Roboflow generated. It then cleans and splits the photos (70/15/15, stratified by pigeon count) into YOLO format in `data/processed/detection/`. The frozen test set is `data/curation/detection_test_set.csv`. **RoverPi is not what its numbers suggest:** 952 images, but 344 photos (325 after removing duplicates and near-copies) and 589 pigeons, mostly one per photo. Read [RoverPi: what is really in it](data/README.md#roverpi-what-is-really-in-it) before using it.

### 3. Run a notebook

The notebooks are [marimo](https://marimo.io/) files (plain `.py`). Open one in the browser, or run it top to bottom without a UI:

```sh
uv run marimo edit notebooks/3_model_training_and_evaluation/1_candidates.py   # interactive
uv run python notebooks/3_model_training_and_evaluation/1_candidates.py        # no UI
```

| Order | Notebook | What it does | Needs |
|---|---|---|---|
| 1 | `1_data_preparation/1_inat_download.py` | Downloads iNaturalist photos, writes `data/raw/inat/`. Replaced by `src/scripts/download_inat.py` (stage `download_inat`), kept as documentation | internet |
| 2 | `1_data_preparation/2_crop_birds.py` | Crops the birds with a COCO detector into `data/interim/inat_crops/`. Replaced by `src/scripts/crop_species.py` (stage `crop_species`), kept as documentation | `download_inat` |
| 3 | `1_data_preparation/3_review_images.py` | Review the crops by hand (feather, other bird, bad crop), writes `data/curation/inat_review.csv` | `crop_species` |
| 4 | `1_data_preparation/4_attributions.py` | Writes `data/ATTRIBUTIONS.md` for the images kept | 3 |
| 5 | `1_data_preparation/5_review_photos.py` | Same review as 3 on the whole photos, no crops needed. Shows the photos not reviewed yet (the ones a new download adds), test photos first | `download_inat` |
| 6 | `2_exploratory_data_analysis/1_species_eda.py` | Class balance, sizes, duplicates, licenses | 1 |
| 7 | `3_model_training_and_evaluation/1_candidates.py` | Compares teachers and students with a linear probe, caches the features | 3 |
| 8 | `3_model_training_and_evaluation/2_finetune_students.py` | Sandbox to try a fine-tuning recipe on one fold. Not the final training | 7 |
| 9 | `3_model_training_and_evaluation/3_export_formats.py` | Converts the students to LiteRT and compares answers, size and speed | 7 |
| 10 | `3_model_training_and_evaluation/4_distillation.py` | Controlled test: student alone against distilled student. Uses the GPU if there is one | 3 |

The notebooks are for exploration. The final training, distillation, quantization and export are pipeline stages (table below), written as scripts once the data split is fixed.

### 4. Check your changes

```sh
uv run ruff check notebooks && uv run ruff format notebooks
uv run marimo check notebooks
```

Install the Git hooks once with `pre-commit install` (from the repository root): they run `ruff` and basic file checks before each commit.

## Approach

As in the course example: numbered notebooks for exploration, then clean scripts, then a `dvc.yaml` pipeline run with `dvc repro`. Everything the pipeline produces (models, metrics) is tracked in DVC and MLflow.

The model names in this README (YOLO26n, DINOv2-base, EfficientNet-Lite0, MobileNetV3-Large) are proposals, to be defined after comparison.

```
modelling/
├─ data/         datasets, tracked by DVC (see data/README.md)
├─ notebooks/    1_data, 2_exploration, 3_training_and_evaluation (see notebooks/README.md)
├─ src/
│  ├─ scripts/   one script per pipeline stage
│  ├─ models/    model definitions (detector, teacher, student)
│  ├─ metrics/   counting, accuracy, abstention (coverage and precision)
│  └─ utils/
├─ outputs/      produced artifacts (models, reports), ignored by Git and tracked by DVC
├─ metrics/      stage results (scores), in Git so DVC can compare them across commits
├─ tests/
├─ params.yaml   the stages' settings
├─ dvc.yaml      the pipeline stages (below)
├─ dvc.lock      what each stage last ran with, written by DVC
└─ pyproject.toml  dependencies, managed with uv
```

## Pipeline stages (`dvc.yaml`)

| # | Stage | Owner | Input → output |
|---|---|---|---|
| 1 | `prepare_detection_data` | P1 | RoverPi (COCO), phone photos and the pseudo-labelled iNaturalist photos → detection set (train, valid, test), one class `bird` |
| 2 | `prepare_species_data` | P1 | iNaturalist photos of the four classes → cleaned photos, split without leakage (`split.csv`) |
| 2b | `pseudo_label_inat` | P1 | iNaturalist photos → bird boxes made by a COCO detector (no person checked them), for the detection set |
| 4b | `crop_species` | P1 | iNaturalist photos and our detector → one 224 x 224 crop of the bird per photo |
| 3 | `train_detector` | P1 | detection set → fine-tuned detector (YOLO26n) |
| 3b | `choose_threshold` | P1 | detector, RoverPi valid and the hand counts of the classifier's valid fold → confidence threshold |
| 4 | `eval_detector` | P1 | detector and test set → counting error, recall, precision |
| 4c | `label_app_photos` | P2 | consented app photos → reviewed crops where available, otherwise teacher-labelled crops when the detector agrees with the count and the teacher reaches 0.7; used in student training |
| 5 | `train_teacher` | P2 | crops → the teacher: logistic regression on frozen DINOv2-base features, with out-of-fold logits for distillation |
| 6 | `train_student_baseline` | P2 | crops → student trained alone (the reference without distillation) |
| 7 | `distill_student` | P2 | teacher and crops → distilled student |
| 8 | `eval_classifier` | P2 | models and test set → accuracy, confusion matrix, abstention coverage and precision |
| 9 | `export_student` | P2 | distilled student → LiteRT float32, float16 and int8 weights, with their parity against PyTorch, accuracy and size |
| 9b | `export_detector` | P2 | fine-tuned detector → LiteRT float32 and float16, with their parity against PyTorch, counting metrics and size |
| 10 | (phone) | P2, with P4 | exported model on a real phone → latency, memory |
| 11 | `build_release` | P2 | models and metrics → `releases/<version>/` and `manifest.json` (see `contracts/`) |
| 12 | `promotion_gate` | P3, with P1 and P2 | challenger against champion on the frozen test set → decision |

## P1: data and detection

- [x] Lay out the data (`data/README.md`) and version it with DVC, using a Google Cloud Storage remote.
- [x] Write the counting evaluation: mean error, exact-count rate, rate within one pigeon, and box precision and recall (`src/metrics/counting.py`, with a way to try every confidence threshold).
- [x] Prepare the detection data: stages `download_roverpi` and `prepare_detection_data` (one image per photo, quality checks, split stratified by count, frozen test set).
- [x] Fine-tune a detector (YOLO26n) on `data/processed/detection/` train (238 RoverPi photos, 441 pigeons; the README used to say 912 images and 3,645 boxes, which counted Roboflow's generated copies, see `data/README.md`). Evaluate on `valid` and the frozen `test`. The train split now also holds the pseudo-labelled iNaturalist photos (`data/processed/detection/quality.json`, `inat`). Stages `train_detector`, `choose_threshold` (confidence threshold) and `eval_detector`, metrics in `metrics/`, one MLflow run each.
- [ ] Annotate about thirty photos taken with a phone (count and species per pigeon) to test the full pipeline. Group photos are missing from the current sets.
- [x] Build the frozen test set: never used for training, never changed, shared by all models (`data/curation/test_set.csv` for the species, `data/curation/detection_test_set.csv` for the detection).
- [x] Split by photographer so the same person does not appear in training and test (species; RoverPi has no photographer, so its photos are split one image per photo).
- [x] Define [how reviewed user corrections enter the data](data/README.md#from-a-correction-to-a-training-crop).

### Detector: results

The scores are written by the stages, not copied here: `metrics/eval_detector.json` (frozen test set) and `metrics/choose_threshold.json` (the chosen threshold and the scores it was chosen on). Show them with `uv run dvc metrics show`.

**Read them against the baseline.** Most RoverPi test photos show a single pigeon, so a model that always answers "1" scores almost as well on the overall numbers: compare with `baseline_always_1` in `metrics/eval_detector.json`. The detector's real gain is on the few group photos, too few for a percentage. Read them one by one in `outputs/eval_detector/per_image.csv` (real and predicted count per photo). These scores do not show that counting works. That needs group photos from elsewhere.

## P2: classification, distillation, release

- [x] Teacher: DINOv2-base frozen features and a logistic regression (stage `train_teacher`), evaluated with abstention (confidence threshold against coverage and precision, in `eval_classifier`).
- [x] Student: **EfficientNet-Lite0** from timm (`tf_efficientnet_lite0`, designed for LiteRT, formerly TFLite), from ImageNet weights. Chosen by cross-validation against MobileNetV3-Large, EfficientNet-B0 and EfficientNet-B1 (see "Student and distillation: cross-validation" below): with feature distillation it matches B1 at half the size. 6.8 MB in float16, and the release runs in 121 ms per photo on a phone.
- [x] Write the distillation loop in PyTorch: a loss that combines the teacher's soft labels (with a temperature) and the true labels (`src/scripts/train_student.py`, stage `distill_student`). Since 2026-12-10 it also distills the teacher's features (`feat_weight` in `params.yaml`): the teacher runs on the augmented view the student sees, and a cosine loss pulls the student's projected features toward DINOv2's (see the cross-validation below).
- [x] Compare three models on the same data: the student alone, the distilled student and the teacher. The stage `eval_classifier` does it on the frozen test set and checks the iteration 2 criteria (`metrics/eval_classifier.json`). With feature distillation (release 0.3.0), one run each on 160 test crops: the distilled student reaches **93.5% of the teacher's top-80% accuracy** (0.898 against 0.961; target 85%, stretch 90%: both pass), against 0.867 for the student alone. Its macro-F1 equals the student alone's (0.811 against 0.812), so the "+2 points of macro-F1" criterion **fails on this test run**, while cross-validation measures +4.9 points over 10 paired runs (10/10 won, below). One run on 160 crops is about 3 points of noise; the cross-validation is the better estimate. When it answers, the distilled student is right 91.7% of the time (0.870 alone), and it answers 76% of the photos (82% alone) at its threshold (0.72).
- [x] Tune the student's hyperparameters, for the student alone and the distilled one with the same budget: `uv run python src/scripts/tune_student.py` (Optuna, scored on `valid`, never on the test set; the studies resume from `outputs/tuning/optuna.db`; settings in `params.yaml`, `tune_student`). Run on 2026-12-10, 20 trials per mode. **Not kept.** The learning rate explained almost everything (87 to 97% of the importance). The best trials gained 2.5 to 6 points on `valid` (130 crops) and lost 2.4 to 2.7 points of macro-F1 on the frozen test set: they fitted that one fold. The cross-validation below then found nothing better than the original recipe for `alpha` and `temperature` either. `params.yaml` keeps the original recipe.
- [x] Measure the effect of the `other` class (274 iNaturalist photos of other urban birds: house sparrow, stock dove, jackdaw, starling, hooded crow, …): `uv run python src/scripts/measure_other_class.py`, `metrics/other_class.json`. The student alone, trained with and without the `other` crops, 3 seeds, on the frozen test set (50 `other` crops of 160). Without `other`, the model is as good on the pigeons (macro-F1 0.847 against 0.850), but **77% of the other birds are answered as a pigeon species**, against 12% with it, and the precision of the answers the user sees drops from 0.87 to 0.63. The abstention threshold does not catch them. The class stays. Its cost: 9% of the real pigeons are called `other`, so they are missing from the displayed count.
- [x] Export to LiteRT, and check that exported outputs match the PyTorch outputs (stage `export_student`, `metrics/export_student.json`). The exported model follows the contract (`contracts/`): NHWC input in `[0, 1]`, with the normalization and the softmax inside the model. float32 (13.6 MB) gives the same probabilities as PyTorch.
- [x] Post-training quantization, same stage. float16 (6.9 MB) passes the contract's parity: same class on every valid and test crop, probabilities within 0.014 (limit 0.02). Dynamic-range int8 (3.8 MB, int8 weights) keeps the accuracy (0.831 on test, against 0.813) but changes the class of 4% of the crops, above the contract's 1%, so it fails parity. **float16 is the classifier that ships.** It fits the 20 MB budget with the detector: the exported YOLO26n is 9.9 MB in float32 and 5.1 MB in float16, so 16.8 or 12.0 MB in total. The generic COCO detector that makes the training crops (`rtdetr_r18vd`, about 20 M parameters) would not fit. Quantization-aware training is not needed for now. The full-integer model (int8 input) is not exported: the manifest and the app take a float image.
- [x] Export the detector to LiteRT (stage `export_detector`, `metrics/export_detector.json`), with Ultralytics' `litert` format (litert_torch, no TensorFlow). float32 (9.9 MB) finds the same boxes as PyTorch on every valid and test photo. float16 (5.1 MB) differs on one test photo of 48: a box scored 0.501 by PyTorch and 0.499 by float16, at the 0.5 threshold. That box is a false positive, so float16 counts that photo right, but it fails the parity limit (99% of photos). The output is raw, so the app runs an NMS (`contracts/`). **float16 ships**, despite that photo: the gap is a threshold tie, not a conversion error, and the release is 12.0 MB with the float16 classifier, against 16.8 MB with a float32 detector. A release check must accept this known gap rather than the 99% limit alone.
- [x] Write release building and the manifest (stage `build_release`, settings in `params.yaml`, `build_release`). It writes `outputs/release/<version>/` in pigeon-api's layout: the shipped `detector.tflite` and `classifier.tflite`, `manifest.json` validated against the contract, and `lineage.json` (commit, DVC versions, MLflow runs). Every manifest value comes from the pipeline: class order, input sizes, detection threshold (train_detector), abstention threshold (eval_classifier), NMS IoU (0.7, what eval_detector used). The stage refuses a variant that drifts from PyTorch. pigeon-api's release loader accepts release 0.1.0.
- [x] Publish the release with P3: release 0.1.0 is in `gs://piaf-hesso-machledata-releases/releases/0.1.0/` since 2026-11-24, and `current.json` points at it. `base_url` is the API's IP (`https://34.65.231.87/api`) until it has a domain, and `min_app_version` is 0.3.0.
- [x] Measure on a real phone, with P4 and the app: the telemetry of release 0.1.0 (`events.db` of pigeon-api, app 0.6.0, Android, 2 installs, 15 photos, 2026-12-07). Detector and classifier together: median **121 ms** per photo, 90th percentile 157 ms, max 215 ms, for a 12.0 MB release. Both iteration 3 limits hold (2 s, 20 MB). Not measured: memory (the app does not send it) and the phone model (`device_class` is empty).

### Distillation test: results

Run with `4_distillation.py` on 802 reviewed iNaturalist crops: 5 folds grouped by observer, 5 seeds per fold, the same fine-tuning recipe for every run, `ALPHA = 0.5`, `TEMPERATURE = 3`, teacher logits out-of-fold. The teacher is a linear probe on frozen DINOv2-base. Scores are macro-F1 on the validation crops, averaged over the seeds and then over the folds.

| Student | Alone | Distilled | Gain | Folds won | Distilled / teacher |
|---|---|---|---|---|---|
| EfficientNet-Lite0 | 0.768 | 0.795 | +0.027 | 4/5 | 85% |
| MobileNetV3-Large | 0.762 | 0.791 | +0.029 | 5/5 | 85% |
| MobileNetV4-Conv-Small | 0.731 | 0.763 | +0.032 | 5/5 | 82% |
| Teacher (DINOv2-base probe) | 0.936 | | | | |

Distillation adds about 3 points of F1 to every student and wins in 14 folds out of 15. That is right at the notebook's noise margin (0.03): clear for MobileNetV4-Conv-Small, borderline for the other two.

The students are still 14 to 17 points below the teacher. A fine-tuned student is barely better than a linear probe on its own frozen features (0.73 to 0.76), and distillation closes only about a sixth of the gap. Answering every photo, no student reaches 90% of the teacher's score, which would need about 0.84. The best has 0.795.

The target in the root README also lets the app skip uncertain photos. If a student answers only the 80% of crops it is most sure about, its accuracy is 0.85 to 0.88, against 0.983 for the teacher, so 86% to 90% of it. Distilled EfficientNet-Lite0 (0.884) sits exactly at 90%, the other two are below.

So the target is reachable, but only just. Things we have not checked:

- `ALPHA` and `TEMPERATURE` are common defaults. Checked later by cross-validation (below): 0.9 and 6 do no better. The in-sample teacher logits were not run.
- We did not look at which species get confused.
- Everything here is cross-validation on iNaturalist photos. The frozen test set and phone photos do not exist yet, so real accuracy may be lower.
- The accuracy lost to quantization is not measured on these models yet (`3_export_formats.py`).
- DINOv2-base is a reference only. It is far above the 20 MB limit and will not ship.

### Student and distillation: cross-validation

`uv run python src/scripts/compare_students.py [variant ...]` (run by hand, rows in `outputs/compare_students/runs.csv`). One test on 160 crops with one seed is about 3 points of noise, more than the effects we look for: the distilled student first looked 0.3 points *worse* than the student alone on test. So each variant is trained on the 5 folds of the training photos (valid = that fold) with 2 seeds, 10 runs, and compared run by run with the same student alone on the same fold and seed. The frozen test set is never read. Same recipe for all (`train_student` in `params.yaml`), so only the architecture and the loss change. Mean macro-F1 and top-80% accuracy on valid, in %.

| Student (float16 size) | Alone | Distilled (logits) | + feature distillation |
|---|---|---|---|
| EfficientNet-Lite0 (6.8 MB) | 76.4 / 84.1 | 79.1 / 86.9 | **81.3 / 89.9** |
| MobileNetV3-Large (8.4 MB) | 76.7 / 85.1 | 78.5 / 87.3 | |
| EfficientNet-B0 (8.0 MB) | 79.9 / 89.1 | 80.1 / 89.9 (teacher on the same view) | |
| EfficientNet-B1 (13.0 MB) | 79.1 / 86.3 | 80.9 / 90.0 (teacher on the same view) | |

What each variant gains over the same student alone, paired on the 10 runs:

| Variant (EfficientNet-Lite0) | Macro-F1 | Top-80% | Runs won (F1) |
|---|---|---|---|
| Distillation on logits (`alpha` 0.5, `temperature` 3) | +2.7 | +2.8 | 9/10 |
| `alpha` 0.9, or `temperature` 6, or both | +2.3 to +2.9 | +2.5 to +2.8 | no better than above |
| Teacher on the augmented view the student sees (consistent teaching) | +2.6 | +2.8 | 10/10, no better than above |
| 40 epochs instead of 15, distilled against alone | +0.9 | +1.7 | the student alone gains more from the long schedule |
| **Logits + feature distillation, weight 4** | **+4.9** | **+5.8** | **10/10** |
| Logits + feature distillation, weight 1 | +3.9 | +4.8 | 9/10 |

**Feature distillation** is what made the difference. The teacher is DINOv2 features (768 numbers) and a logistic regression, so almost all it knows is in its features; its probabilities over 4 classes say little more than the label. The student's pooled features (1280 numbers) go through a linear projection, used only in training and not exported, and a cosine loss pulls them toward DINOv2's on the same augmented view, centred on the train mean. The shipped model keeps its size. With it, EfficientNet-Lite0 matches the distilled B1, which is twice as large, so a larger student is not worth its megabytes. The teacher on the augmented view needs DINOv2 at every step (`ViewTeacher` in `train_teacher.py`, from the out-of-fold probes in `outputs/teacher/probes.npz`), so `distill_student` takes about twice as long.

Limits: one fold split and 2 seeds, standard deviations of the paired gains about 2 to 3 points; B0 and B1 were distilled with the teacher on the same view, which is equal to the logits teacher on the two other students; their recipe was not adapted to their size.

## Experiment tracking

MLflow with a SQLite backend store. The tracking server runs on the Google Cloud machine, and artifacts go to Cloud Storage.

- [x] Log one MLflow run per stage execution: parameters, metrics, the Git commit and the DVC data revision (done for the classifier stages, through `src/utils/tracking.py`). The DVC tags are only filled once the stages have run with `dvc repro` and `dvc.lock` is committed.
- [x] Set the tracking URI through an environment variable: `MLFLOW_TRACKING_URI`, in the shell or in `.env` (see `.env.example`). Without it, runs go to the local `mlflow.db`. The artifact store for the team server is in `infra/`.
- [x] Decided: **no MLflow model registry**. The release manifest (see `contracts/`) is the only registry, because the API and the app read it, not MLflow. MLflow tracks runs and logged models (a logged model is found by its `model_id`, with its params, scores and the Git and DVC versions as tags). Whether a challenger replaces the champion is decided by the promotion gate from the metrics files.
- [x] Each published model points to its MLflow run in `manifest.json` (the `lineage` field).
