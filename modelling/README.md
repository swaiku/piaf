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

This also installs the export tools (ONNX, `onnx2tf`, TensorFlow, the LiteRT interpreter), which the `quantize_export` and `evaluate_exported` stages need. TensorFlow is large, so the first install takes a while.

> **Import order.** In one Python process, `import torch` must come **before** `import tensorflow`. The other order crashes with `free(): invalid pointer` (seen with TensorFlow 2.21 and PyTorch 2.14). The export notebook is safe because it imports PyTorch first and runs `onnx2tf` in a separate process; keep that in mind for the pipeline scripts.

To check that the GPU is seen (on ROCm, PyTorch reports an AMD GPU as `cuda`):

```sh
uv run python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
```

The ROCm index in `pyproject.toml` is `rocm7.2`: if your ROCm is older, change that URL. The first run of a notebook downloads pretrained weights, so it needs internet.

### 2. Get the data

`data/` is not in Git (see `data/README.md`). Either run the four `1_data_preparation` notebooks in order, or copy an existing `data/` folder. The photos come from iNaturalist (CC0 and CC-BY only), and `data/ATTRIBUTIONS.md` lists their credits.

### 3. Run a notebook

The notebooks are [marimo](https://marimo.io/) files (plain `.py`). Open one in the browser, or run it top to bottom without a UI:

```sh
uv run marimo edit notebooks/3_model_training_and_evaluation/1_candidates.py   # interactive
uv run python notebooks/3_model_training_and_evaluation/1_candidates.py        # no UI
```

| Order | Notebook | What it does | Needs |
|---|---|---|---|
| 1 | `1_data_preparation/1_inat_download.py` | Downloads iNaturalist photos, incremental, writes `data/raw/inat/` | internet |
| 2 | `1_data_preparation/2_crop_birds.py` | Crops the birds with a COCO detector into `data/interim/inat_crops/`. About 8 minutes for 730 images on a 16-core CPU | 1 |
| 3 | `1_data_preparation/3_review_images.py` | Review the crops by hand (feather, other bird, bad crop), writes `data/curation/inat_review.csv` | 2 |
| 4 | `1_data_preparation/4_attributions.py` | Writes `data/ATTRIBUTIONS.md` for the images kept | 3 |
| 5 | `2_exploratory_data_analysis/1_species_eda.py` | Class balance, sizes, duplicates, licenses | 1 |
| 6 | `3_model_training_and_evaluation/1_candidates.py` | Compares teachers and students with a linear probe, caches the features | 3 |
| 7 | `3_model_training_and_evaluation/2_finetune_students.py` | Sandbox to try a fine-tuning recipe on one fold. Not the final training | 6 |
| 8 | `3_model_training_and_evaluation/3_export_formats.py` | Converts the students to ONNX and LiteRT and compares answers, size and speed | 6 |
| 9 | `3_model_training_and_evaluation/4_distillation.py` | Controlled test: student alone against distilled student. Uses the GPU if there is one | 3 |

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
├─ tests/
├─ dvc.yaml      to write (stages below)
└─ pyproject.toml  dependencies, managed with uv
```

## Pipeline stages (`dvc.yaml`)

| # | Stage | Owner | Input → output |
|---|---|---|---|
| 1 | `prepare_detection_data` | P1 | RoverPi (COCO) and phone photos → detection set (train, valid, test) |
| 2 | `prepare_species_data` | P1 | iNaturalist and `other` → crops per class, split without leakage |
| 3 | `train_detector` | P1 | detection set → fine-tuned detector (proposed: YOLO26n) |
| 4 | `eval_detector` | P1 | detector and test set → counting error, recall, precision |
| 5 | `train_teacher` | P2 | crops → large model with a classification head (the teacher; proposed: DINOv2-base) |
| 6 | `train_student_baseline` | P2 | crops → student trained alone (the reference without distillation) |
| 7 | `distill_student` | P2 | teacher and crops → distilled student |
| 8 | `eval_classifier` | P2 | models and test set → accuracy, confusion matrix, abstention coverage and precision |
| 9 | `quantize_export` | P2 | models → quantized ONNX and LiteRT |
| 10 | `evaluate_exported` | P2 | exported models and test set → accuracy loss, size, latency |
| 11 | `build_release` | P2 | models and metrics → `releases/<version>/` and `manifest.json` (see `contracts/`) |
| 12 | `promotion_gate` | P3, with P1 and P2 | challenger against champion on the frozen test set → decision |

## P1: data and detection

- [ ] Lay out the data (`data/README.md`) and version it with DVC, using a Google Cloud Storage remote.
- [ ] Write the counting evaluation: mean error, exact-count rate, rate within one pigeon, and box precision and recall.
- [ ] Fine-tune a detector (proposed: YOLO26n, to be defined) on `roverpi/train` (912 images, 3,645 boxes). Evaluate on `valid` and `test`.
- [ ] Annotate about thirty photos taken with a phone (count and species per pigeon) to test the full pipeline. Group photos are missing from the current sets.
- [ ] Build the frozen test set: never used for training, never changed, shared by all models.
- [ ] Split by photographer so the same person does not appear in training and test.
- [ ] Define with P4 how user corrections enter the data.

## P2: classification, distillation, release

- [ ] Teacher (proposed: DINOv2-base, to be defined): a large model with a head, evaluated with abstention (confidence threshold against coverage and precision).
- [ ] Student (to be defined): candidates are EfficientNet-Lite0 from timm (`tf_efficientnet_lite0`, designed for LiteRT, formerly TFLite) and MobileNetV3-Large. Start from ImageNet weights, and pick by measured accuracy, size and latency.
- [ ] Write the distillation loop in PyTorch: a loss that combines the teacher's soft labels (with a temperature) and the true labels.
- [ ] Compare three models on the same data: the student alone, the distilled student and the teacher.
- [ ] Add the `other` class (a few dozen images of other urban birds) and measure its effect.
- [ ] Post-training quantization. Consider quantization-aware training only if the loss is too large.
- [ ] Export to ONNX and LiteRT, and check that exported outputs match the PyTorch outputs.
- [ ] Write release building and the manifest, with P3.
- [ ] Measure on a real phone: size, time per photo, memory, with P4 and the app.

## Experiment tracking

MLflow with a SQLite backend store. The tracking server runs on the Google Cloud machine, and artifacts go to Cloud Storage.

- [ ] Log one MLflow run per stage execution: parameters, metrics, the Git commit and the DVC data revision.
- [ ] Set the tracking URI and the artifact store through environment variables (see `infra/`).
- [ ] Decide whether to use the MLflow model registry, or keep the release manifest (see `contracts/`) as the only registry.
- [ ] Each published model points to its MLflow run in `manifest.json` (the `lineage` field).
