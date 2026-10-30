# contracts/

The mobile app repository depends only on this folder. A change here changes the contract, so it goes through a pull request reviewed by P2, P3 and P4, with a version bump.

Owners: P3 and P4, reviewed by P2. There is no code here, only JSON schemas and their descriptions, still to be written.

## To produce

- [ ] `model-manifest.schema.json`, described in this README
- [ ] `telemetry-event.schema.json`
- [ ] `feedback-event.schema.json`
- [ ] `api-openapi.md`: the endpoints the app can see (details live in `pigeon-api/`)
- [ ] A versioning rule (SemVer: a new field is a minor change, a removed or renamed field is a major one)

## Model manifest (`manifest.json`)

Published with every release in the bucket. Fields to define:

| Field | Purpose |
|---|---|
| `version` | SemVer of the release, for example `1.4.0` |
| `channel` | `stable` or `canary` |
| `created_at` | creation date |
| `files[]` | per file: name, role (`detector` or `classifier`), format (`litert`, a `.tflite` file, or `onnx`), URL, size, SHA-256 |
| `classes[]` | the four classes, in the order of the classifier outputs |
| `input` | input size of the detector and the classifier, normalization |
| `thresholds` | detection threshold, abstention confidence threshold, NMS threshold |
| `min_app_version` | oldest app version that can read this release |
| `metrics` | evaluation metrics on the frozen test set (counting, species, abstention) |
| `lineage` | Git commit, DVC data revision, MLflow run id |
| `signature` | later: an Ed25519 signature of the manifest |

A release in the bucket looks like this:

```
releases/<version>/
├─ detector.tflite      classifier.tflite       (plus .onnx for a web build)
└─ manifest.json
channels/stable.json    channels/canary.json    (each points to a version)
```

## OTA distribution

- `GET /models/latest?channel=<c>&current=<v>&platform=<p>&install_id=<anonymous>` returns the manifest, or "up to date".
- The canary is assigned by hashing `install_id`, for example to 10% of installs.
- The app checks the SHA-256, swaps the model atomically and keeps the previous one for rollback.
- Files come from the bucket, not from the API.

## Telemetry event (sent by the app, anonymous)

Fields to define. The minimum: `install_id` (random, not tied to a person), `model_version`, `channel`, timestamp, inference time, pigeon count, and for each pigeon the predicted class, the confidence and an abstention flag. Optional: image statistics (brightness, resolution) and a reduced embedding.

The app sends events in batches and later, since it can be offline. It never sends images or location.

## Feedback event

Fields to define: a reference to the photo or crop, the predicted class, the class the user corrected it to, `model_version`, and a boolean for consent to upload the image. The image is sent only when consent is true.
