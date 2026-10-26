# pigeon-api/

Cloud API. Owner: P3. There is no code yet.

Inference runs on the phone, so the API does not predict (apart from an optional fallback, below). It distributes models, receives telemetry and corrections, and exposes metrics.

```
pigeon-api/
├─ src/pigeon_api/
│  ├─ routes/     HTTP endpoints
│  ├─ services/   logic (releases, channels, storage, active selection)
│  └─ db/         data models and database access
├─ tests/
├─ Dockerfile     to write
└─ pyproject.toml to write
```

Stack: FastAPI, SQLite (WAL mode) as the only database, Google Cloud Storage for photos and releases, Docker.

## Endpoints to design

| Endpoint | Purpose |
|---|---|
| `GET /models/latest` | returns the manifest for a channel, or "up to date" (see `contracts/`) |
| `POST /telemetry` | receives batches of anonymous telemetry events |
| `POST /feedback` | receives a correction (the corrected class) and, with consent, an upload reference |
| `POST /upload-url` | returns a signed URL for putting a photo in the bucket, so images never pass through the API |
| `GET /health` | service status |
| `GET /metrics` | Prometheus metrics (see `monitoring/`) |
| `POST /predict` (optional) | server-side prediction, a fallback for phones that are too old and a test bench for the package |

## To do

- [ ] Write the OpenAPI spec and agree on it with P4 (telemetry) and P2 (manifest) before coding.
- [ ] Channel handling: `channels/stable.json` and `channels/canary.json`, with the canary assigned by hashing the install id.
- [ ] Check that the manifest references files that exist (hash and size).
- [ ] Storage for telemetry and feedback events: database schema, indexes on date, model version and class.
- [ ] Signed upload URLs, with size and rate limits.
- [ ] Anonymity: no personal data, a random install id, EXIF metadata stripped on the server.
- [ ] Prometheus metrics: latency, errors, telemetry volume, active model versions.
- [ ] Simple authentication for v1 (an API key per app), no user accounts.
- [ ] Tests: the OpenAPI contract, the "up to date" case, the canary case, an invalid telemetry batch.
- [ ] Dockerfile and deployment (see `infra/`).
