# contracts/

The mobile app repository depends only on this folder. A change here changes the contract, so it goes through a pull request reviewed by P2, P3 and P4, with a version bump.

Owners: P3 and P4, reviewed by P2. The English [specification](specification.md)
defines the three contracts below.
Inference configuration is explicitly supplied by the manifest in v1.

## To produce

- [x] `model-manifest.schema.json`
- [x] `telemetry-event.schema.json`
- [x] `feedback-event.schema.json`
- [x] `api-openapi.md`: the endpoints the app can see (details live in `pigeon-api/`)
- [x] A versioning rule (see below)

## Model manifest (`manifest.json`)

Published with every release in the bucket. Schema:
[model-manifest.schema.json](model-manifest.schema.json). Example:
[model-manifest.json](examples/model-manifest.json).

| Field | Purpose |
|---|---|
| `schema_version` | JSON contract version (`1.0.0`) |
| `version` | SemVer of the release, for example `1.2.0` |
| `created_at` | model release creation time, RFC 3339 including timezone |
| `files[]` | name, role (`detector` or `classifier`), format (`litert` or `onnx`), HTTPS URL, SHA-256, optional size in bytes |
| `classes[]` | the four classes, in the order of the classifier outputs |
| `input` | per-model dimensions, RGB color space and explicit normalization |
| `thresholds` | detection and abstention thresholds; optional app-side NMS threshold |
| `min_app_version` | oldest app version that can read this release |

P2 must confirm the export/preprocessing boundary before publishing a real
release. Example values are illustrative.

A release in the bucket looks like this:

```
releases/<version>/
├─ detector.tflite      classifier.tflite       (plus .onnx for a web build)
├─ manifest.json
└─ lineage.json         commit, DVC versions and MLflow runs of the release (not read by the app)
```

`modelling/` builds this folder (stage `build_release`). `lineage.json` is a separate file because the manifest schema has no field for it.

## Export boundary and app side (P2)

What the app must compute before a model, and what the model returns. `pigeon-predictor` is the reference: if the phone and the package disagree on the same photo, that is a bug. P2 owns both sides: the models and the app code that runs them. Status: **fixed** means measured in `modelling/`, **to confirm** means a choice still open, **with P1** means it depends on how P1 trains or crops.

### Photo

- The app takes a JPEG with the `camera` package (`ResolutionPreset.high`, about 720p). Apply the EXIF orientation first, so the pixels are upright. Boxes in telemetry use this upright photo (`specification.md`, checks outside JSON Schema). **To check** on a real phone, in portrait and landscape.
- Convert to RGB, 8 bits per channel, no colour correction.

### Detector

- Input: one upright photo, resized to the detector's size in the manifest (`input.detector`). The fine-tuned YOLO26n is trained at `imgsz: 512` (`modelling/params.yaml`), and stays there: the example's 640 must become 512. **Fixed.** The detector has one class, `bird`: it boxes pigeons and other birds alike, and the classifier names the species.
- Resize with letterboxing (keep the ratio, pad). Use grey (114) as padding and bilinear resize, the Ultralytics defaults, and use the same in the app and in `pigeon-predictor`. **Bilinear without antialiasing** (OpenCV `INTER_LINEAR`): PIL's `BILINEAR` smooths when it shrinks, and on a 2048 px photo that made the detector add a false box spanning two pigeons. Checked against the exported model with `modelling/src/scripts/predict_photo.py`.
- Output boxes must be mapped back to the original photo and normalized `[left, top, right, bottom]` (telemetry contract).
- Exported model (stage `export_detector`, `modelling/metrics/export_detector.json`): the release ships **float16** (`detector_float16.tflite`, 5.1 MB), with weights in float16 and input and output in `float32`. Input `1 x 3 x 512 x 512`, **channels first (NCHW)**, RGB in `[0, 1]`, `float32`, unlike the classifier (NHWC). Raw output `1 x 5 x 5376`: per anchor, the box centre x, centre y, width and height **divided by the input size** (so in `[0, 1]`, relative to the 512 x 512 letterboxed input, not to the photo), then the bird score. **The app runs the NMS**, so `thresholds.nms_iou` is required (Ultralytics' default, 0.7, is what eval_detector measured). **Fixed.** YOLO26's NMS-free head (`nms=False`, output `1 x 300 x 6`) was tried and left out: with this fine-tuned model it finds fewer boxes (box recall 0.83 against 0.91 on the frozen test set).
- `thresholds.detection`: the example says 0.25. The release takes the value chosen by the stage `choose_threshold` (`modelling/outputs/detector/model.json`), not the example: the lowest counting error on photos the detector never saw (RoverPi valid, and the classifier's valid fold counted by hand). **To confirm**: the value is not computed yet.

### Crop (between the detector and the classifier)

The crops the classifier is trained on are made by the pipeline stage `crop_species` (P1, `modelling/src/scripts/crop_species.py`, settings in `modelling/params.yaml`, section `crop_species`). The format was agreed between P1 and P2, and the app must make the same crops:

1. Take the detector box `[x0, y0, x1, y1]` in pixels of the upright photo.
2. Centre of the box, `side = max(width, height) * (1 + 2 * 0.15)`: a square with a 15 % margin on each side of the longest one.
3. Cut that square. Where it goes past the photo border, fill with **black** (not edge pixels).
4. Resize to **224 x 224** with **bicubic** interpolation.

Notes:

- The training crops and the phone use **the same detector**, our fine-tuned YOLO26n, at the same threshold (`thresholds.detection`), the most confident box for training. It learned the iNaturalist birds from boxes made by a generic COCO detector (`PekingU/rtdetr_r18vd`, stage `pseudo_label_inat`), which is not shipped. No person checked those boxes. It never saw the classifier's test and valid photos. It did see the training photos, so training crops are a little cleaner than phone crops. **Fixed.**
- The phone has to use bicubic too: a different filter changes the scores, and the parity test below measures by how much.

### Classifier

- Input: `1 x 224 x 224 x 3`, RGB, channels last (NHWC), `float32`, values in `[0, 1]`. **Fixed** (`3_export_formats.py`).
- The mean and std of the pretrained backbone are **inside the model**. The manifest therefore says `scale = 1/255`, `mean = [0, 0, 0]`, `std = [1, 1, 1]`, and the app only divides by 255. If a release ever moves the normalization out of the model, the manifest must change with it.
- Output: 4 probabilities that sum to 1 (softmax inside the model), in the order of `classes`. The class order of the trained model must be copied into the manifest by `build_release`, not typed by hand. **Fixed**: `feral pigeon`, `wood pigeon`, `collared dove`, `other`.
- Confidence for telemetry: the maximum probability, before abstention.
- Abstention: if the maximum probability is below `thresholds.abstention`, the final class is `other` and the abstention flag is true. The value is chosen on the validation fold by `eval_classifier`, so that the model answers `coverage` of the photos (`params.yaml`), not taken from the example's 0.60. The frozen test set only reports the coverage and precision that this value gives. **To confirm** after the first real training.
- Integer models: the full-integer `.tflite` takes an `int8` image, not a `float32` one. Releases ship the float-input model, unless the manifest and the app both support integer input. **Fixed**: the classifier ships as **float16** (`student_float16.tflite`, stage `export_student`): weights in float16, input and output in `float32`, so the rules above do not change. int8 weights fail the parity limits below (4% of crops change class).

### Parity test (before the first real release)

Run the same fixed photos (one pigeon, a group, no pigeon, a rotated photo) through the PyTorch model, the exported LiteRT model in `pigeon-predictor`, and the app. Accept when:

- the exported model gives the same class as PyTorch on at least 99 % of crops, and
- the probabilities differ by less than 0.02 (float models) on the same crop, and
- the app and `pigeon-predictor` find the same boxes and classes on the photos above.

These limits are a proposal and are not measured yet. A float16 classifier below 99 % still ships when every probability moved by less than 0.02 and it loses at most 2 points of accuracy: the crops that changed class were near-ties (`check_exports` in `modelling/src/scripts/build_release.py`).

### App side (`pigeon_finder`)

Today the app only takes and uploads photos: no model runtime, no inference code. What it has to do, in order:

1. **Runtime.** Add a LiteRT plugin for Flutter that runs `.tflite` on the phone. `docs/mobile-app.md` plans `flutter_litert`, **to confirm** by running both exported models on a phone (size, speed, supported operators).
2. **Release.** Ask `GET /models/latest`, compare `min_app_version` with the app version (SemVer), download each file from its manifest URL, check every SHA-256, then swap the detector, classifier and configuration together. Keep the previous complete release for rollback (see OTA below).
3. **Inference**, per photo and fully on the phone: upright RGB photo → detector → boxes above `thresholds.detection` → crop (rules above) → classifier → abstention. Everything it needs (sizes, normalization, class order, thresholds) comes from the manifest, never from constants in the code.
4. **Result.** One entry per box kept, with its box, final species, confidence and abstention flag; the telemetry event carries all of them, and its `pigeon_count` is their number (`predictions.length`). The detector also boxes birds that are not pigeons, so the count **shown to the user, and the points**, leave out the entries that are `other` **without** abstention. An abstention is also `other`, but it stays counted. The app computes this number, and the server can recompute it from `predicted_class` and `abstained`. Note: the stock dove is a pigeon that the classifier puts in `other`, so it is not counted.
5. **Telemetry and feedback.** Build the event from the same result (contract below): inference time covers steps 3 and 4 only, without network or UI. Queue events offline and send them in batches.
6. **Performance.** Run inference off the UI thread. Measure size, time per photo and memory on a real low-end phone (`device_class`), and report them to the P2 checklist in `modelling/README.md`.

`pigeon-predictor` does the same steps in Python. A change to one must be made in the other, and the parity test above runs on both.

## OTA distribution

- `GET /models/latest` returns a compatible manifest, or "up to date". Request
  parameters and response details remain for `api-openapi.md` with P3.
- The app checks the SHA-256, swaps the model atomically and keeps the previous one for rollback.
- Files are downloaded from the bucket using their manifest URLs.

## Telemetry event (sent by the app, anonymous)

Schema: [telemetry-event.schema.json](telemetry-event.schema.json). Examples:
[two birds](examples/telemetry-event.json),
[no birds](examples/telemetry-event-empty.json).

One event per completed inference: random event, installation, prediction and
photo UUIDs; contract/app/model versions; platform; action timestamp; total
inference latency; bird count; per-bird UUID, normalized box, final species,
confidence before abstention and abstention flag. Optional: `device_class`
(`low`, `mid`, `high`, `unknown`), reduced embedding and its pipeline ID per bird,
photo dimensions and brightness.

The app queues events offline and sends them in batches when connected.

## Feedback event

Schema: [feedback-event.schema.json](feedback-event.schema.json). Example:
[feedback-event.json](examples/feedback-event.json).

One event per species correction: random event and installation UUIDs; original
prediction, bird and stored photo/crop UUIDs; contract/model versions; correction
timestamp; original species/abstention; corrected species. Feedback references
the already stored photo or crop by its `image_id`.

## Versioning and validation

The contract set starts at `1.0.0`. Contract, model-release and app versions are
independent.

- Patch: clarify descriptions without changing accepted payloads.
- Minor: add optional fields while preserving existing meanings.
- Major: add required fields, remove or rename fields, change meanings, or tighten
  constraints in a way that rejects previously valid payloads.

All schemas are self-contained JSON Schema Draft 2020-12. Their `$id` values
identify the schemas. Enable UUID, date-time and URI format
checking, and reject non-JSON numbers such as NaN and Infinity. Unknown fields
are rejected. Deploy support for a new schema version before emitting it and
retain validators for supported old versions and offline queues.

From the repository root, with Python 3.12 and `uv`:

```sh
uv run contracts/tests/test_contracts.py
```

The script declares its own `jsonschema[format]` dependency. Tests cover all three
schemas, linked examples and invalid payloads. Files in
[examples/invalid/](examples/invalid/) must be rejected. P3 must also implement
the [checks outside JSON Schema](specification.md#checks-outside-json-schema).
