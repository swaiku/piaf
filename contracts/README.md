# contracts/

The mobile app repository depends only on this folder. A change here changes the contract, so it goes through a pull request reviewed by P2, P3 and P4, with a version bump.

Owners: P3 and P4, reviewed by P2. The English [specification](specification.md)
defines the three contracts below.
Inference configuration is explicitly supplied by the manifest in v1.

## To produce

- [x] `model-manifest.schema.json`
- [x] `telemetry-event.schema.json`
- [x] `feedback-event.schema.json`
- [ ] `api-openapi.md`: the endpoints the app can see (details live in `pigeon-api/`)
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
└─ manifest.json
```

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
