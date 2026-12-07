# PIAF HTTP API

This increment uses the existing event schemas at version `1.0.0` unchanged.
The app-facing routes below are implemented in `pigeon-api/`. P2/P4 review this
HTTP contract before mobile integration. OpenAPI: `/openapi.json`; interactive
documentation: `/docs`.

## Routes and authentication

`GET /health` is public and checks database access. Success returns HTTP 200
with `{"status":"ok"}`. Database failures do not return a healthy response.

`POST /telemetry` and `POST /feedback` require an `X-API-Key` header matching
`PIAF_API_KEY`. Both require `Content-Type: application/json`. The body is an
object containing only `events`, an array of 1–100 corresponding event objects.
The request limit is 1 MiB. See the event objects in `examples/`.

## Acknowledgements and retries

A successful request returns HTTP 200:

```json
{"results":[{"event_id":"98e01d4a-ad5d-4fa0-a90d-950158d54291","status":"accepted"}]}
```

One result appears per input event, in input order: `accepted` for a new durable
event, `duplicate` for an identical retry. Object-key order is irrelevant.
The server records receipt time separately in UTC and retains it on retries.
Offline events keep their original action time/model version, without an age cutoff.

Each batch is atomic: an invalid event or conflict rejects the whole batch.
Keep IDs and payloads unchanged after a timeout and retry the batch. A new user
correction gets a new ID. There is no partial-success response.

| HTTP status | Meaning |
|---|---|
| 401 | Missing or incorrect API key |
| 409 | Conflicting event ID, or inference already stored with another telemetry event ID |
| 413 | Request exceeds 1 MiB |
| 415 | Unsupported content type |
| 422 | Invalid JSON/envelope/schema or inconsistent cross-field data |

Errors use `{"detail": ...}`. Correct 4xx requests before resending. For network
errors and 5xx use capped exponential backoff with jitter in the client.

## Validation and feedback state

Schemas enforce version `1.0.0`, formats, species, ranges and unknown-field
rejection. Non-finite numbers are rejected. Telemetry also requires count/list
agreement, unique object IDs, positive-area boxes and registered embedding dimensions.

Feedback is stored even before telemetry arrives. Internal states are
`pending_telemetry`, `matched` or `conflict`. Matching uses installation,
inference, object, photo, model version and original prediction, in either arrival
order. These states are not training approvals. Image existence/access and
crop-parent mapping need the future storage registry. A crop ID without a known
mapping currently produces a conflict. All corrections still require P1 review.
The shared app key does not authenticate an individual installation; installation
IDs are client supplied.

## Model releases and internal metrics

`GET /models/latest?app_version=<SemVer>&current_version=<SemVer>` is public.
`app_version` is required; `current_version` is optional. The server returns the
active model manifest with HTTP 200, or HTTP 204 without a body when the client's
full version string matches the active release, including `+build` metadata.
App compatibility uses SemVer precedence, which ignores build metadata. An
incompatible app receives HTTP 409; malformed versions receive HTTP 422. An
unavailable or invalid release returns HTTP 503. Responses use `Cache-Control:
no-store`. The active release is offered even when it is a rollback to an older version.

`GET /releases/{version}/{filename}` publicly serves files listed in a validated
release manifest. Unknown filenames return HTTP 404; unavailable or invalid
releases return HTTP 503. Downloads use `Cache-Control: no-store`.

`GET /metrics` exposes internal Prometheus metrics without an API key. It is
excluded from OpenAPI and blocked on the public `/api/metrics` route by Caddy.

`/upload-url` is not implemented yet.
