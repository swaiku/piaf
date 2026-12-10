# PIAF contract specification

The app sends observations and species corrections to the API. The API supplies
a model manifest so the app can download, verify and use a compatible release.
All example values are illustrative. All identifiers are random UUIDs,
unrelated to a person.

## Telemetry

One event describes one completed inference on one photo.

- **Identifiers**
  - Event, preserved on retries to avoid duplicates
    (`98e01d4a-ad5d-4fa0-a90d-950158d54291`).
  - Anonymous installation (`e2f418d6-dc13-4b4b-8b53-5b2239e51216`).
  - Inference, used to link corrections
    (`bb9521d4-b22c-497e-bede-33442e7b29c3`).
  - Photo, using the same identifier in feedback
    (`80a43ada-8a77-4311-8005-48be60c845a9`).
- **Metadata**
  - JSON contract version (`1.0.0`).
  - Inference time, RFC 3339 including timezone (`2026-11-05T09:30:00Z`).
  - Model release actually used (`1.2.0`).
  - App version and platform (`0.3.0`; `android`, `ios` or `web`).
  - Optional device performance tier (`device_class`: `low`, `mid`, `high` or
    `unknown`; example: `mid`), for comparing inference latency across devices.
- **Performance**
  - Total inference time including preprocessing and postprocessing, excluding
    networking and UI (`425.6` milliseconds).
- **Results**
  - Bird count, equal to the number of prediction entries (`2`; `0` if none).
  - For each bird:
    - Object identifier reused in feedback
      (`a90ed4f0-7f97-4e51-bbf9-99c81e3220ef`).
    - Bounding box in the original photo, normalized
      `[left, top, right, bottom]` (`[0.10, 0.20, 0.40, 0.60]`). The origin is
      the top-left corner; coordinates must have positive width and height.
    - Final species after abstention (`wood pigeon`).
    - Maximum classifier class probability before abstention (`0.94`).
    - Abstention flag (`false`); when true, the final class must be `other`.
- **Optional drift data**
  - Reduced embedding per bird and its immutable extraction/reduction pipeline
    identifier (`[0.12, -0.34, 0.56, 0.08]`; `classifier-pca-v1`).
  - Photo dimensions and optional mean brightness (`1920` by `1080` pixels;
    `0.61` on a scale from 0 to 1).

Monitoring computes totals, class distributions and abstention rates from these
observations. Compare embeddings only with a reference sharing both the model
version and pipeline identifier; the pipeline fixes the vector dimension.
Brightness is the mean of `(0.2126 R + 0.7152 G + 0.0722 B) / 255` over decoded
8-bit sRGB pixels before model resizing.

## Species feedback

One event corrects the species of one detected bird.

- **Identifiers**
  - Correction event, preserved on retries
    (`71f132c1-642b-4ce1-9983-06b5b0551728`).
  - Anonymous installation (`e2f418d6-dc13-4b4b-8b53-5b2239e51216`).
  - Original inference and object, using their telemetry identifiers
    (`bb9521d4-b22c-497e-bede-33442e7b29c3`;
    `a90ed4f0-7f97-4e51-bbf9-99c81e3220ef`).
  - Already stored photo or crop
    (`80a43ada-8a77-4311-8005-48be60c845a9`).
- **Metadata**
  - JSON contract version (`1.0.0`).
  - Correction time with timezone (`2026-11-05T09:31:00Z`).
  - Model version that produced the original prediction (`1.2.0`).
- **Prediction and correction**
  - Original final species and abstention flag (`wood pigeon`; `false`).
  - Species supplied by the user (`collared dove`).

Feedback references the already stored photo or crop by its `image_id`.
If a stored crop has a separate ID, storage retains its parent-photo/object
mapping. P1 reviews corrections before they enter training data.

## Model manifest

The manifest describes one release comprising a detector and a classifier.

- **Metadata**
  - JSON contract version (`1.0.0`).
  - Release version to download (`1.2.0`).
  - Model release creation time, RFC 3339 including timezone
    (`2026-11-05T08:00:00Z`).
  - Minimum compatible app version (`0.3.0`).
- **Files**, for each model artifact:
  - Filename and role (`classifier.tflite`; `classifier` or `detector`).
  - Runtime format (`litert` for `.tflite`, or `onnx` for `.onnx`).
  - HTTPS download URL
    (`https://storage.example.org/releases/1.2.0/classifier.tflite`).
  - SHA-256 checksum to verify integrity (64 hexadecimal characters).
  - Optional size for download progress (`4200000` bytes).
- **Inference configuration applied by the app**
  - All four classes in classifier-output order
    (`feral pigeon`, `wood pigeon`, `collared dove`, `other`).
  - Input dimensions and preprocessing for each model
    (classifier: `224` by `224` pixels, `RGB`, pixel values divided by `255`).
  - Detection threshold applied by the app (`0.25`).
  - Abstention threshold applied by the app (`0.60`).
  - Optional NMS IoU threshold enabling app-side suppression of overlapping
    boxes (`0.45`).

In v1 the manifest explicitly supplies class order, preprocessing and external
thresholds. P2 must confirm the export boundary and preprocessing implementation
with the app before a release is published. The app applies the configuration
provided by the manifest.

For RGB inputs, normalization is defined per channel as
`(pixel * scale - mean[channel]) / std[channel]`, with pixels initially in
`[0, 255]`. Example: `scale = 1/255`, `mean = [0, 0, 0]`, `std = [1, 1, 1]`.
Other preprocessing conventions, including resizing/cropping and tensor handling,
must match the predictor implementation agreed with P2.

The app verifies compatibility and every checksum before swapping the detector,
classifier and configuration together. It retains the previous complete release
for rollback. Files are downloaded from their manifest URLs.

## Shared event rules

- Generate random IDs; keep both IDs and payloads unchanged when retrying. A new
  correction receives a new event ID. The API deduplicates accepted events and
  rejects conflicting reuse of the same ID.
- Offline sending preserves the action time and original model version. The API
  records receipt time separately and defines how it handles late arrivals.
- The four species strings are exactly `feral pigeon`, `wood pigeon`,
  `collared dove`, and `other`. `other` with no abstention is an actual class
  prediction; `other` with abstention means the classifier declined to answer.
- Repeated edits of one prediction must not count as several erroneous
  predictions. The reviewed label used for training is decided with P1.

## Checks outside JSON Schema

P3 must also enforce:

- Bird count equals prediction-list length; object IDs are unique per inference.
- Bounding boxes have `left < right` and `top < bottom`, and use the same photo
  orientation as stored images. Correct mapping requires P2/app parity checks.
- Referenced images/crops exist and are accessible to the installation. Feedback
  agrees with the original prediction when available. Feedback can arrive before
  telemetry, so ingestion must allow reconciliation of out-of-order events.
- Embeddings have the registered dimension and matching reference pipeline.
- Manifest release files exist, match their advertised checksums/sizes, and
  provide exactly one detector and classifier per offered runtime format. Names
  and `(role, format)` pairs are unique. App compatibility uses SemVer comparison.
- Request authentication, batch limits, supported schema versions and retry
  acknowledgements, to be specified with P3 in `api-openapi.md`.
