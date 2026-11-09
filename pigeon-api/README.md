# pigeon-api/

P3's FastAPI service. Inference runs on the phone. This first increment implements
health checks and persistent ingestion of telemetry and species corrections.
See the [HTTP contract](../contracts/api-openapi.md).

## Local development

From `pigeon-api/`, with Python 3.12 and uv:

```sh
uv sync --frozen --python 3.12
export PIAF_API_KEY="$(openssl rand -hex 32)"
uv run uvicorn pigeon_api.app:create_app --factory --host 127.0.0.1 --port 8000
```

The service reads environment variables; `.env.example` is a reference and is not
loaded automatically. Keep the real key out of Git. The default database is
`data/events.db`, relative to the working directory, in an ignored directory.
SQLite uses WAL mode.

In another terminal: `curl --fail http://127.0.0.1:8000/health`.
Interactive docs: <http://127.0.0.1:8000/docs>; OpenAPI: `/openapi.json`.

`PIAF_EMBEDDING_DIMENSIONS` is a JSON mapping of immutable pipeline IDs to positive
vector dimensions. None are enabled by default. Register measured pipelines with
P2/P4; the example pipeline is illustrative, not a production registration.

## Checks

```sh
uv run --frozen ruff check src tests
uv run --frozen ruff format --check src tests
uv run --frozen pytest -q
```

From the repository root: `uv run --python 3.12 contracts/tests/test_contracts.py`.
The `API checks` workflow runs these checks and builds the container.

## Container

Build from the repository root to include the shared schemas. Export
`PIAF_API_KEY` in this terminal first. Port 8001 avoids the local development server.

```sh
docker build -f pigeon-api/Dockerfile -t piaf-api:dev .
docker volume create piaf-api-data
docker run -d --name piaf-api -p 127.0.0.1:8001:8000 \
  -e PIAF_API_KEY -v piaf-api-data:/app/data piaf-api:dev
curl --fail http://127.0.0.1:8001/health
docker logs piaf-api
```

The container runs as UID/GID 10001. Bind-mounted directories must be writable
by that user. The named volume retains SQLite across replacement; retain it when
removing the container. Dependencies come from `uv.lock`, without development
packages. The application and schemas are installed into the image, which needs
no source checkout at runtime. The Docker ignore file excludes local data/secrets.

## Scope and remaining integration

- Implemented: `/health`, `/telemetry`, `/feedback`, shared schema validation,
  cross-field checks, API key, atomic batches, retries, receipt timestamps and
  reconciliation of out-of-order corrections with telemetry.
- All corrections are unreviewed. A metadata match does not establish image
  existence, image ownership or label quality. Storage and crop-parent mapping
  are future work; crop IDs with no known mapping currently produce conflicts.
- The shared API key authenticates the app, not individual installations or people.
- Remaining: model distribution and validated publication/rollback, signed image
  uploads, consent/EXIF cleanup, metrics, rate limiting, HTTPS deployment and
  SQLite backup/restoration. One current release is planned, retaining older ones.
- MLflow is a separate service. Ingesting telemetry does not trigger training or
  publish models.
