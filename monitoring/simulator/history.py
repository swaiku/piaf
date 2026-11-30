"""Populate local Prometheus with simulated model metrics."""

import argparse
import gzip
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import groupby, pairwise
from os import environ
from random import Random
from uuid import uuid4

import requests
from prometheus_client import CollectorRegistry, Counter

from engine import Config, generate_user
from metrics import SimulatorMetrics

PROMETHEUS_URL = environ.get("PIAF_PROMETHEUS_URL", "http://127.0.0.1:9090").rstrip("/")
SAMPLE_INTERVAL = 15
SAMPLES_PER_BATCH = 3600 // SAMPLE_INTERVAL
MAX_HISTORY_HOURS = 24
MAX_USERS = 500


@dataclass(frozen=True)
class HistorySettings:
    users: int = 40
    hours: int = MAX_HISTORY_HOURS
    average_gap_minutes: int = 300
    gap_variation: float = 0.3
    model: Config = Config(
        average_latency_ms=180, average_abstention_threshold=0.72, feedback_rate=0,
    )

    def __post_init__(self):
        if not 1 <= self.users <= MAX_USERS or not 1 <= self.hours <= MAX_HISTORY_HOURS:
            raise ValueError("User count or duration is outside the supported range")
        if self.average_gap_minutes <= 0 or not 0 <= self.gap_variation < 1:
            raise ValueError("Photo intervals must remain positive")


@dataclass(frozen=True)
class History:
    instance: str
    start: datetime
    end: datetime
    photos: int


def string_attribute(key, value):
    return {"key": key, "value": {"stringValue": value}}


def series_labels(sample):
    return tuple((key, value) for key, value in sample.labels.items() if key != "le")


def record_snapshot(batch, registry, at, start):
    time_ns = str(at * 1_000_000_000)
    start_ns = str(start * 1_000_000_000)
    for metric in registry.collect():
        kind = "histogram" if metric.type == "histogram" else "sum"
        if metric.name not in batch:
            data = {"aggregationTemporality": 2, "dataPoints": []}  # cumulative
            if kind == "sum":
                data["isMonotonic"] = True
            batch[metric.name] = {"name": metric.name, "description": metric.documentation, kind: data}
        points = batch[metric.name][kind]["dataPoints"]
        for labels, samples in groupby(metric.samples, key=series_labels):
            point = {
                "timeUnixNano": time_ns,
                "startTimeUnixNano": start_ns,
                "attributes": [string_attribute(key, value) for key, value in labels],
            }
            if kind == "histogram":
                buckets = []
                bounds = []
                for sample in samples:
                    if sample.name.endswith("_bucket"):
                        buckets.append(int(sample.value))
                        if sample.labels["le"] != "+Inf":
                            bounds.append(float(sample.labels["le"]))
                    elif sample.name.endswith("_count"):
                        point["count"] = str(int(sample.value))
                    elif sample.name.endswith("_sum"):
                        point["sum"] = sample.value
                point["explicitBounds"] = bounds
                point["bucketCounts"] = [str(right - left) for left, right in pairwise([0, *buckets])]
            else:
                total = next(sample.value for sample in samples if sample.name.endswith("_total"))
                point["asInt"] = str(int(total))
            points.append(point)


def write_batch(session, batch, instance):
    resource = {
        "attributes": [
            string_attribute("service.name", "piaf-simulator"),
            string_attribute("service.instance.id", instance),
        ],
    }
    payload = {
        "resourceMetrics": [{
            "resource": resource,
            "scopeMetrics": [{"metrics": list(batch.values())}],
        }],
    }
    response = session.post(
        f"{PROMETHEUS_URL}/api/v1/otlp/v1/metrics",
        data=gzip.compress(json.dumps(payload, separators=(",", ":")).encode(), compresslevel=1),
        headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
        allow_redirects=False,
        timeout=30,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Prometheus ({response.status_code}) · {response.text.strip()}")


def load_demo_history(settings: HistorySettings = HistorySettings()):
    end_seconds = int(datetime.now(UTC).timestamp()) // SAMPLE_INTERVAL * SAMPLE_INTERVAL
    end = datetime.fromtimestamp(end_seconds, UTC)
    start = end - timedelta(hours=settings.hours)
    start_seconds = int(start.timestamp())
    rng = Random()
    events = [
        event
        for _ in range(settings.users)
        for event in generate_user(
            settings.model, rng, start, end, settings.average_gap_minutes, settings.gap_variation,
        ).telemetry
    ]
    pending = iter(sorted(events, key=lambda event: event["occurred_at"]))
    event = next(pending, None)
    metrics = SimulatorMetrics()
    instance = f"history-{uuid4().hex[:12]}"
    batch = {}
    try:
        with requests.Session() as session:
            session.trust_env = False
            for index, at in enumerate(range(start_seconds, end_seconds + 1, SAMPLE_INTERVAL), 1):
                cutoff = datetime.fromtimestamp(at, UTC)
                while event is not None and datetime.fromisoformat(event["occurred_at"]) <= cutoff:
                    metrics.observe(event)
                    event = next(pending, None)
                record_snapshot(batch, metrics.registry, at, start_seconds - SAMPLE_INTERVAL)
                if index % SAMPLES_PER_BATCH == 0 or at == end_seconds:
                    write_batch(session, batch, instance)
                    batch.clear()
    except requests.RequestException as error:
        raise RuntimeError(f"Impossible d’écrire dans Prometheus local ({PROMETHEUS_URL}).") from error
    return History(instance, start, end, len(events))


def load_quality_scenario(disagreements):
    registry = CollectorRegistry()
    feedback = Counter(
        "piaf_quality_feedback_total", "Matched feedback for non-abstained predictions",
        ("model_version", "outcome"), registry=registry,
    )
    version = Config().model_version
    agree = feedback.labels(version, "agree")
    disagree = feedback.labels(version, "disagree")
    end = int(datetime.now(UTC).timestamp())
    start = end - SAMPLE_INTERVAL
    batch = {}
    record_snapshot(batch, registry, start, start - SAMPLE_INTERVAL)
    agree.inc(40 - disagreements)
    disagree.inc(disagreements)
    record_snapshot(batch, registry, end, start - SAMPLE_INTERVAL)
    instance = f"quality-{uuid4().hex[:12]}"
    with requests.Session() as session:
        session.trust_env = False
        write_batch(session, batch, instance)
    return instance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", choices=("normal", "degraded"))
    args = parser.parse_args()
    try:
        if args.quality:
            print(load_quality_scenario(4 if args.quality == "normal" else 12))
            return
        result = load_demo_history()
    except (RuntimeError, requests.RequestException) as error:
        raise SystemExit(str(error)) from error
    print(
        f"{result.photos} photos | {result.start.isoformat()} / "
        f"{result.end.isoformat()} | {result.instance}"
    )


if __name__ == "__main__":
    main()
