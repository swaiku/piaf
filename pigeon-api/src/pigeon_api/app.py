"""HTTP boundary using the shared JSON schemas as the source of truth."""

import hmac
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.openapi.utils import get_openapi
from fastapi.responses import FileResponse
from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import ValidationError

from pigeon_api.feedback_metrics import metrics as feedback_metrics
from pigeon_api.metrics import HTTPMetrics, Metrics
from pigeon_api.releases import Releases, version_key
from pigeon_api.store import Store


def create_app(
    *,
    db_path=None,
    api_key=None,
    embedding_dimensions=None,
    releases_dir=None,
    allow_test_releases=None,
):
    key = api_key if api_key is not None else os.environ.get("PIAF_API_KEY", "")
    if not key:
        raise ValueError("Set a non-empty PIAF_API_KEY")
    store = Store(db_path or os.environ.get("PIAF_DB_PATH", "data/events.db"))
    dimensions = embedding_dimensions
    if dimensions is None:
        dimensions = json.loads(os.environ.get("PIAF_EMBEDDING_DIMENSIONS", "{}"))
    if not isinstance(dimensions, dict) or any(
        not isinstance(k, str) or type(v) is not int or v < 1 for k, v in dimensions.items()
    ):
        raise ValueError("Embedding dimensions must map pipeline IDs to positive integers")
    schema_dir = Path(__file__).parent / "contracts"
    if not schema_dir.exists():
        schema_dir = Path(__file__).resolve().parents[3] / "contracts"
    schemas = {
        kind: json.loads((schema_dir / f"{kind}-event.schema.json").read_text())
        for kind in ("telemetry", "feedback")
    }
    validators = {
        kind: Draft202012Validator(schema, format_checker=FormatChecker())
        for kind, schema in schemas.items()
    }
    manifest_schema = json.loads((schema_dir / "model-manifest.schema.json").read_text())
    releases = Releases(
        releases_dir or os.environ.get("PIAF_RELEASES_DIR", "data/releases"),
        manifest_schema,
        allow_test_releases
        if allow_test_releases is not None
        else os.environ.get("PIAF_ALLOW_TEST_RELEASES") == "1",
    )
    simulation_releases = Releases(
        releases.root.parent / "simulation/releases", manifest_schema, allow_test_releases is True
    )

    @asynccontextmanager
    async def lifespan(app):
        store.initialize()
        yield

    app = FastAPI(title="PIAF API", version="0.1.0", lifespan=lifespan)
    app.state.store = store
    metrics = Metrics()
    app.state.metrics = metrics
    app.add_middleware(HTTPMetrics, metrics=metrics)

    @app.get("/metrics", include_in_schema=False)
    def scrape_metrics():
        content, content_type = metrics.render()
        return Response(
            content=content + feedback_metrics(store.path.resolve()),
            headers={"Content-Type": content_type},
        )

    @app.get("/health")
    def health():
        store.check()
        return {"status": "ok"}

    @app.get("/simulation/models/latest")
    @app.get("/models/latest")
    def latest(request: Request, app_version: str, current_version: str | None = None):
        try:
            app_key = version_key(app_version, manifest_schema)
            if current_version is not None:
                version_key(current_version, manifest_schema)
        except ValidationError:
            raise HTTPException(422, "Use valid SemVer versions") from None
        storage = (
            simulation_releases
            if request.scope["route"].path.startswith("/simulation/")
            else releases
        )
        manifest, _ = storage.load()
        if app_key < version_key(manifest["min_app_version"], manifest_schema):
            raise HTTPException(409, "App version incompatible with current release")
        headers = {"Cache-Control": "no-store"}
        if current_version == manifest["version"]:
            return Response(status_code=204, headers=headers)
        from fastapi.responses import JSONResponse

        return JSONResponse(manifest, headers=headers)

    @app.get("/simulation/releases/{version}/{filename}")
    @app.get("/releases/{version}/{filename}")
    def download(request: Request, version: str, filename: str):
        storage = (
            simulation_releases
            if request.scope["route"].path.startswith("/simulation/")
            else releases
        )
        manifest, folder = storage.load(version)
        if filename not in {artifact["name"] for artifact in manifest["files"]}:
            raise HTTPException(404, "Unknown release file")
        return FileResponse(
            folder / filename,
            media_type="application/octet-stream",
            filename=filename,
            headers={"Cache-Control": "no-store"},
        )

    async def ingest(request, kind):
        provided = request.headers.get("x-api-key", "")
        if not hmac.compare_digest(provided.encode(), key.encode()):
            raise HTTPException(401, "Invalid API key")
        if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
            raise HTTPException(415, "Use application/json")
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > 1_048_576:
                raise HTTPException(413, "Request exceeds 1 MiB")

        def invalid_constant(value):
            raise ValueError("Non-finite JSON number")

        try:
            payload = json.loads(body, parse_constant=invalid_constant)
            # Also catches numeric overflow such as 1e999.
            json.dumps(payload, allow_nan=False)
        except (ValueError, UnicodeDecodeError):
            raise HTTPException(422, "Invalid JSON or non-finite number") from None
        if not isinstance(payload, dict) or set(payload) != {"events"}:
            raise HTTPException(422, "Expected an object containing only events")
        events = payload["events"]
        if not isinstance(events, list) or not 1 <= len(events) <= 100:
            raise HTTPException(422, "Supply between 1 and 100 events")
        for index, event in enumerate(events):
            error = next(validators[kind].iter_errors(event), None)
            if error:
                raise HTTPException(422, {"event_index": index, "message": error.message})
            if kind == "telemetry":
                predictions = event["predictions"]
                if event["pigeon_count"] != len(predictions):
                    raise HTTPException(422, "pigeon_count must equal predictions length")
                ids = [p["object_id"] for p in predictions]
                if len(ids) != len(set(ids)):
                    raise HTTPException(422, "Duplicate object_id")
                for prediction in predictions:
                    left, top, right, bottom = prediction["bbox"]
                    if left >= right or top >= bottom:
                        raise HTTPException(422, "Bounding boxes must have positive area")
                    embedding = prediction.get("embedding")
                    if embedding and dimensions.get(embedding["pipeline_id"]) != len(
                        embedding["values"]
                    ):
                        raise HTTPException(422, "Unknown embedding pipeline or wrong dimension")
        result = store.ingest(kind, events)
        # Update only after the complete SQLite transaction committed successfully.
        for event, item in zip(events, result["results"], strict=True):
            metrics.events.labels(kind, item["status"]).inc()
            if kind == "telemetry" and item["status"] == "accepted":
                metrics.observe_telemetry(event)
        return result

    for kind in ("telemetry", "feedback"):

        def endpoint_factory(event_kind):
            async def endpoint(request: Request):
                try:
                    return await ingest(request, event_kind)
                except HTTPException as error:
                    metrics.rejected.labels(event_kind, str(error.status_code)).inc()
                    raise

            return endpoint

        app.add_api_route(
            f"/{kind}",
            endpoint_factory(kind),
            methods=["POST"],
            name=kind,
            openapi_extra={
                "security": [{"AppKey": []}],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["events"],
                                "properties": {
                                    "events": {
                                        "type": "array",
                                        "minItems": 1,
                                        "maxItems": 100,
                                        "items": {
                                            "$ref": f"#/components/schemas/{kind.title()}Event"
                                        },
                                    }
                                },
                            }
                        }
                    },
                },
            },
        )

    def openapi():
        if app.openapi_schema is None:
            document = get_openapi(title=app.title, version=app.version, routes=app.routes)
            components = document.setdefault("components", {})
            components.setdefault("securitySchemes", {})["AppKey"] = {
                "type": "apiKey",
                "in": "header",
                "name": "X-API-Key",
            }

            def relocate(value, name):
                if isinstance(value, dict):
                    return {
                        k: f"#/components/schemas/{name}/{v[2:]}"
                        if k == "$ref" and isinstance(v, str) and v.startswith("#/")
                        else relocate(v, name)
                        for k, v in value.items()
                    }
                if isinstance(value, list):
                    return [relocate(item, name) for item in value]
                return value

            for kind, schema in schemas.items():
                name = f"{kind.title()}Event"
                components.setdefault("schemas", {})[name] = relocate(schema, name)
            app.openapi_schema = document
        return app.openapi_schema

    app.openapi = openapi
    return app
