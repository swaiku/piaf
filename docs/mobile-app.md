# Mobile app spec (separate repository)

The app code is written by P2 (repository `pigeon_finder`), who also owns the models it runs. P4 owns the spec and the follow-up of the telemetry and metrics the app sends. The app is not in this repository. It depends only on `contracts/`: the preprocessing, crop and thresholds it must apply are in [Export boundary and app side](../contracts/README.md#export-boundary-and-app-side-p2).

## What the app does

1. Takes or receives a photo, at most one every 10 seconds.
2. Runs the detector and the classifier locally, offline.
3. Shows the pigeon count and the species of each one, or "unknown".
4. Lets the user correct a species.
5. Sends telemetry and corrections, with consent, in the background.
6. Updates its models over the air.

## Stack

The app is built with Flutter and runs the models with LiteRT (the new name of TensorFlow Lite, same `.tflite` files), on Android and iOS. The plan is to use the [`flutter_litert`](https://pub.dev/packages/flutter_litert) package, to be confirmed by a first test on a phone.

A web build is an optional extra test. The `flutter_litert` page lists Web among its supported platforms, so the same code might run in the browser. This is not tested: if it does not work, a web test needs another runtime (ONNX Runtime Web or TF.js) and is a separate small prototype, not the same code. It is useful for demos without installing anything, and the course lists the browser as an edge target.

Nobody has measured inference time on a phone or in a browser. Test it early.

## Photo identity for retraining

The consumer is implemented in this repository. The producer change below must be made in the separate `pigeon_finder` app repository before new uploads carry the link automatically; this document does not mean the mobile change is deployed.
This procedure is not required for the simulator. This PR does not migrate Supabase or enable automatic acceptance of real user corrections. Linking training photos to installation telemetry requires a separate decision and producer change.

1. Agree on a photo identity contract and its privacy implications before changing `training_samples`. No database migration is included here.
2. Make one upright, EXIF-free JPEG before inference. Run inference on those pixels and upload that **same JPEG** to the consented `dataset` bucket. Keep its dimensions unchanged after inference. Compute the lowercase SHA-256 on these final JPEG bytes.
3. When writing `training_samples`, persist the telemetry's existing `install_id` and `image_id` plus that digest as `image_sha256`. The sample `id` can remain separate. Upload retries reuse the identifiers and digest. Never generate a new `image_id` for a copy of this photo.
4. Keep the original `object_id` and its normalized box in telemetry; feedback references that same object. Each bird in a group photo has a distinct `object_id`. Include `image_stats.width_px` and `height_px` for the upright JPEG so the resolver can check the coordinate frame.
5. Check with one real two-bird photo: the downloaded sample resolves to the same `image_id`, its SHA-256 matches, and a correction of the second bird produces the second bird's box. Verify this also after a queued upload retry and a portrait capture.

Existing app databases remain downloadable without producer changes; missing identifiers remain empty. Historical corrections are retained for repair, using a private verified image-link CSV rather than guessing by date. See [the resolver procedure](../modelling/data/README.md#from-a-correction-to-a-training-crop).

## To do (in the app repository)

- [x] Create the repository with a starter README that points to `contracts/` here.
- [x] Fetch the manifest (`GET /models/latest`), download the files, check the SHA-256 and swap the model atomically.
- [x] Keep the previous version for rollback.
- [x] Check `min_app_version` and refuse an incompatible release (pigeon-api does it: the app sends its version to `GET /models/latest`).
- [x] Apply the manifest's thresholds (detection, abstention). Never hardcode them in the app.
- [x] Use the same preprocessing and crop as `pigeon-predictor` (rules in `contracts/`), with a parity test on fixed images.
- [x] Generate the random install id, and ask for explicit consent before any photo upload.
- [x] Send telemetry in batches, with a local queue when offline.
- [x] Build the correction screen (one quick action).
- [x] Measure and report latency (median 121 ms on release 0.1.0). Memory and battery are not measured.
