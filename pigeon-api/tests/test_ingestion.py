"""Exercise the public HTTP contract against a real temporary SQLite database."""

import json
import sqlite3
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from pigeon_api.app import create_app

CONTRACTS = Path(__file__).resolve().parents[2] / "contracts"
HEADERS = {"X-API-Key": "test-key"}


@pytest.fixture
def events():
    return {
        kind: json.loads((CONTRACTS / "examples" / f"{kind}-event.json").read_text())
        for kind in ("telemetry", "feedback")
    }


@pytest.fixture
def database(tmp_path):
    return tmp_path / "events.db"


def application(database):
    return create_app(
        db_path=database,
        api_key="test-key",
        embedding_dimensions={"classifier-pca-v1": 4},
    )


@pytest.fixture
def client(database):
    with TestClient(application(database)) as session:
        yield session


def send(client, kind, *events):
    return client.post(f"/{kind}", headers=HEADERS, json={"events": list(events)})


def rows(database):
    with sqlite3.connect(database) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute("SELECT * FROM events ORDER BY rowid")]


def test_health_and_authentication(client, events):
    assert client.get("/health").json() == {"status": "ok"}
    for headers in ({}, {"X-API-Key": "wrong"}):
        assert (
            client.post(
                "/telemetry", headers=headers, json={"events": [events["telemetry"]]}
            ).status_code
            == 401
        )


@pytest.mark.parametrize("kind", ["telemetry", "feedback"])
def test_retry_and_conflicting_id(client, database, events, kind):
    event = events[kind]
    first = send(client, kind, event)
    assert first.status_code == 200
    assert first.json()["results"][0]["status"] == "accepted"
    received = rows(database)[0]["received_at"]
    assert send(client, kind, event).json()["results"][0]["status"] == "duplicate"
    changed = deepcopy(event)
    changed["model_version"] = "2.0.0"
    assert send(client, kind, changed).status_code == 409
    assert len(rows(database)) == 1
    assert rows(database)[0]["received_at"] == received


def test_persistence_after_application_restart(database, events):
    with TestClient(application(database)) as first:
        assert send(first, "telemetry", events["telemetry"]).status_code == 200
    with TestClient(application(database)) as restarted:
        result = send(restarted, "telemetry", events["telemetry"])
        assert result.json()["results"][0]["status"] == "duplicate"
    with sqlite3.connect(database) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


@pytest.mark.parametrize("feedback_first", [True, False])
def test_feedback_reconciles_in_either_order(client, database, events, feedback_first):
    order = ("feedback", "telemetry") if feedback_first else ("telemetry", "feedback")
    for kind in order:
        assert send(client, kind, events[kind]).status_code == 200
        if kind == "feedback" and feedback_first:
            assert rows(database)[0]["reconciliation"] == "pending_telemetry"
    feedback = next(row for row in rows(database) if row["kind"] == "feedback")
    assert feedback["reconciliation"] == "matched"


def test_inconsistent_feedback_is_preserved_for_review(client, database, events):
    events["feedback"]["predicted_class"] = "other"
    assert send(client, "feedback", events["feedback"]).status_code == 200
    assert send(client, "telemetry", events["telemetry"]).status_code == 200
    assert rows(database)[0]["reconciliation"] == "conflict"


def test_installations_are_not_reconciled_together(client, database, events):
    events["feedback"]["install_id"] = str(uuid4())
    send(client, "telemetry", events["telemetry"])
    send(client, "feedback", events["feedback"])
    assert rows(database)[1]["reconciliation"] == "pending_telemetry"


@pytest.mark.parametrize("case", ["count", "box", "object", "embedding", "abstention", "unknown"])
def test_invalid_telemetry_is_rejected(client, database, events, case):
    event = events["telemetry"]
    prediction = event["predictions"][0]
    if case == "count":
        event["pigeon_count"] += 1
    elif case == "box":
        prediction["bbox"] = [0.5, 0.2, 0.1, 0.6]
    elif case == "object":
        event["predictions"][1]["object_id"] = prediction["object_id"]
    elif case == "embedding":
        prediction["embedding"]["values"].append(0.5)
    elif case == "abstention":
        prediction["abstained"] = True
    else:
        event["unexpected"] = True
    assert send(client, "telemetry", event).status_code == 422
    assert rows(database) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", "2.0.0"),
        ("event_id", "bad"),
        ("occurred_at", "2026-11-09"),
        ("corrected_class", "sparrow"),
    ],
)
def test_feedback_schema_is_enforced(client, events, field, value):
    events["feedback"][field] = value
    assert send(client, "feedback", events["feedback"]).status_code == 422


def test_conflict_rolls_back_entire_batch(client, database, events):
    original = events["telemetry"]
    assert send(client, "telemetry", original).status_code == 200
    new = deepcopy(original)
    new.update(event_id=str(uuid4()), prediction_id=str(uuid4()))
    conflict = deepcopy(original)
    conflict["model_version"] = "2.0.0"
    assert send(client, "telemetry", new, conflict).status_code == 409
    assert len(rows(database)) == 1


def test_same_inference_cannot_be_counted_twice(client, database, events):
    event = events["telemetry"]
    send(client, "telemetry", event)
    event["event_id"] = str(uuid4())
    assert send(client, "telemetry", event).status_code == 409
    assert len(rows(database)) == 1


@pytest.mark.parametrize(
    "body", [{"events": []}, {"events": [{}] * 101}, {"events": [], "extra": 1}, []]
)
def test_batch_envelope(client, body):
    assert client.post("/telemetry", headers=HEADERS, json=body).status_code == 422


@pytest.mark.parametrize("number", ["NaN", "Infinity", "1e999"])
def test_non_finite_json_is_rejected(client, number):
    response = client.post(
        "/telemetry",
        headers={**HEADERS, "Content-Type": "application/json"},
        content='{"events": [], "number": ' + number + "}",
    )
    assert response.status_code == 422


def test_request_size_and_media_type(client):
    assert client.post("/telemetry", headers=HEADERS, content="{}").status_code == 415
    response = client.post(
        "/telemetry",
        headers={**HEADERS, "Content-Type": "application/json"},
        content=b" " * 1_048_577,
    )
    assert response.status_code == 413


def test_key_is_required():
    with pytest.raises(ValueError, match="PIAF_API_KEY"):
        create_app(api_key="")


def test_openapi_resolves_shared_schema_references_and_declares_key(client):
    document = client.get("/openapi.json").json()
    assert document["components"]["securitySchemes"]["AppKey"]["name"] == "X-API-Key"
    for kind in ("telemetry", "feedback"):
        operation = document["paths"][f"/{kind}"]["post"]
        assert operation["security"] == [{"AppKey": []}]

    def check_refs(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "$ref" and item.startswith("#/"):
                    resolved = document
                    for part in item[2:].split("/"):
                        resolved = resolved[part]
                    assert resolved
                else:
                    check_refs(item)
        elif isinstance(value, list):
            for item in value:
                check_refs(item)

    check_refs(document)
