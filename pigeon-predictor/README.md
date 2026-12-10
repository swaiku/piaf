# pigeon-predictor/

Python package that counts and names the pigeons of a photo with a piaf release, with the same pipeline as the app (`pigeon_finder`, `lib/features/detection`). Owner: P2.

It is the reference for what the phone computes ([contracts](../contracts/README.md), "Export boundary and app side"): if the phone and this package disagree on the same photo, that is a bug.

```
pigeon-predictor/
├─ src/pigeon_predictor/
│  ├─ predictor.py   Predictor, Prediction, Bird: the pipeline
│  └─ __main__.py    command line
├─ tests/
└─ pyproject.toml
```

## Use

```python
from pigeon_predictor import Predictor

predictor = Predictor("modelling/outputs/release/0.1.0")  # checks every SHA-256 of the manifest
result = predictor.predict("photo.jpg")
result.count, result.model_version
for bird in result.birds:
    bird.box, bird.species, bird.confidence, bird.abstained  # box in pixels of the upright photo
```

```sh
uv run pigeon-predictor photo.jpg --release ../modelling/outputs/release/0.1.0 [--json]
```

The release folder (two `.tflite` and `manifest.json`) comes from the `build_release` stage, through DVC. Sizes, normalization, class order and thresholds are read from the manifest. The package runs the `.tflite` files with LiteRT only, the runtime of the phone: comparing with PyTorch is the job of `modelling/` (`eval_detector`, `eval_classifier`, `check_exports`).

## Pipeline

Upright RGB photo (EXIF applied) → letterbox to the detector size with OpenCV's bilinear and grey 114 → detector → boxes above `thresholds.detection` → NMS at `thresholds.nms_iou` → boxes back to the photo, clipped, empty ones dropped → square crop centred on each box, side `max(w, h) × 1.3`, black outside the photo, bicubic to the classifier size → classifier → `other` and `abstained` when the highest probability is below `thresholds.abstention`.

## Tests

```sh
uv run pytest                                                         # pipeline pieces
PIGEON_RELEASE=../modelling/outputs/release/0.1.0 uv run pytest       # + the real models
PARITY_REFERENCE=reference.json PIGEON_RELEASE=… uv run pytest        # + known answers
```

`reference.json` maps a photo path to its birds (`box`, `score`, `species`, `confidence`, `abstained`), from `modelling/src/scripts/predict_photo.py` or from the app's parity test. Limits: boxes within 2 px, same class and abstention, confidence within 0.02.

Checked on 7 December 2026 with release 0.1.0: same birds as `predict_photo.py` and as the app on a 3-pigeon and a 27-bird photo.

## Not done yet

- Downloading a release from pigeon-api or the bucket (a local folder only).
- The classifier embedding for drift monitoring.
- Depending on it from pigeon-api and from `predict_photo.py`, which still has its own copy of the pipeline.
