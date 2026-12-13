"""Verify metric counting, label cardinality and app-instance isolation."""

import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from pigeon_api.app import create_app


def application(tmp_path):
    return create_app(db_path=tmp_path / "events.db", api_key="private-test-key")


def event():
    path = Path(__file__).resolve().parents[2] / "contracts/examples/telemetry-event-empty.json"
    return json.loads(path.read_text())


def sample(app, name, labels):
    return app.state.metrics.registry.get_sample_value(name, labels) or 0


def test_feedback_counts_are_available_in_existing_api_and_survive_restart(tmp_path):
    examples = Path(__file__).resolve().parents[2] / "contracts/examples"
    events = {
        kind: json.loads((examples / f"{kind}-event.json").read_text())
        for kind in ("telemetry", "feedback")
    }
    for prediction in events["telemetry"]["predictions"]:
        prediction.pop("embedding", None)
    for value in events.values():
        value["model_version"] = "0.0.0-review-degraded-test"
        value["occurred_at"] = datetime.now(UTC).isoformat()
    app = application(tmp_path)
    with TestClient(app) as client:
        for kind, value in events.items():
            assert (
                client.post(
                    f"/{kind}", json={"events": [value]}, headers={"X-API-Key": "private-test-key"}
                ).status_code
                == 200
            )
    with TestClient(application(tmp_path)) as client:
        body = client.get("/metrics").text
        assert (
            'piaf_quality_feedback_objects_7d{model_version="0.0.0-review-degraded-test",outcome="disagree"} 1'
            in body
        )


def test_http_status_latency_and_scrape_exclusion(tmp_path):
    app = application(tmp_path)
    with TestClient(app) as client:
        client.get("/health")
        client.get("/missing/private-image-123")
        for _ in range(2):
            result = client.get("/metrics")
            assert result.status_code == 200
            assert "text/plain" in result.headers["content-type"]
            assert "private-image-123" not in result.text
            assert "private-test-key" not in result.text
        assert (
            sample(
                app,
                "piaf_http_requests_total",
                {
                    "method": "GET",
                    "route": "/health",
                    "status": "200",
                },
            )
            == 1
        )
        assert (
            sample(
                app,
                "piaf_http_requests_total",
                {
                    "method": "GET",
                    "route": "unmatched",
                    "status": "404",
                },
            )
            == 1
        )
        assert (
            sample(
                app,
                "piaf_http_request_duration_seconds_count",
                {
                    "method": "GET",
                    "route": "/health",
                },
            )
            == 1
        )
        assert 'route="/metrics"' not in result.text


def test_only_committed_events_count_and_duplicates_are_separate(tmp_path):
    app = application(tmp_path)
    headers = {"X-API-Key": "private-test-key"}
    original = event()
    with TestClient(app) as client:
        for _ in range(2):
            assert (
                client.post("/telemetry", json={"events": [original]}, headers=headers).status_code
                == 200
            )
        new = deepcopy(original)
        new.update(event_id=str(uuid4()), prediction_id=str(uuid4()))
        conflict = deepcopy(original)
        conflict["model_version"] = "99.0.0"
        assert (
            client.post("/telemetry", json={"events": [new, conflict]}, headers=headers).status_code
            == 409
        )
        assert (
            sample(
                app,
                "piaf_ingestion_events_total",
                {
                    "event_type": "telemetry",
                    "outcome": "accepted",
                },
            )
            == 1
        )
        assert (
            sample(
                app,
                "piaf_ingestion_events_total",
                {
                    "event_type": "telemetry",
                    "outcome": "duplicate",
                },
            )
            == 1
        )
        assert (
            sample(
                app,
                "piaf_ingestion_rejected_requests_total",
                {
                    "event_type": "telemetry",
                    "status": "409",
                },
            )
            == 1
        )
        assert original["event_id"] not in client.get("/metrics").text


def test_authentication_failure_counted_as_rejected_request(tmp_path):
    app = application(tmp_path)
    with TestClient(app) as client:
        assert client.post("/feedback", json={"events": []}).status_code == 401
        assert (
            sample(
                app,
                "piaf_ingestion_rejected_requests_total",
                {
                    "event_type": "feedback",
                    "status": "401",
                },
            )
            == 1
        )


def test_registry_is_independent_per_app_instance(tmp_path):
    first, second = application(tmp_path), application(tmp_path)
    with TestClient(first) as client:
        client.get("/health")
    with TestClient(second) as client:
        assert "piaf_http_requests_total{" not in client.get("/metrics").text


def test_download_metrics_use_route_template(tmp_path):
    app = application(tmp_path)
    with TestClient(app) as client:
        client.get("/releases/0.0.0-test.987/private-name.tflite")
        result = client.get("/metrics")
        assert 'route="/releases/{version}/{filename}"' in result.text
        assert "private-name.tflite" not in result.text


def test_model_metrics_share_simulator_contract_and_count_only_accepted_telemetry(tmp_path):
    app = application(tmp_path)
    headers = {"X-API-Key": "private-test-key"}
    path = Path(__file__).resolve().parents[2] / "contracts/examples/telemetry-event.json"
    payload = json.loads(path.read_text())
    payload.pop("device_class")
    for bird in payload["predictions"]:
        bird.pop("embedding", None)
    version = {"model_version": payload["model_version"]}
    with TestClient(app) as client:
        for outcome in ("accepted", "duplicate"):
            result = client.post("/telemetry", json={"events": [payload]}, headers=headers)
            assert result.status_code == 200
            assert result.json()["results"][0]["status"] == outcome
        assert (
            sample(
                app,
                "piaf_model_inference_duration_seconds_bucket",
                {
                    **version,
                    "platform": payload["platform"],
                    "device_class": "unknown",
                    "le": "0.5",
                },
            )
            == 1
        )
        assert sample(app, "piaf_model_birds_per_photo_sum", version) == payload["pigeon_count"]
        assert sample(app, "piaf_model_prediction_confidence_count", version) == len(
            payload["predictions"]
        )
        for bird in payload["predictions"]:
            labels = {
                **version,
                "predicted_class": bird["predicted_class"],
                "abstained": str(bird["abstained"]).lower(),
            }
            assert sample(app, "piaf_model_predictions_total", labels) == 1
