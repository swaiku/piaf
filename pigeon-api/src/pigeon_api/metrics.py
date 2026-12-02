"""Process-local technical metrics; Prometheus retains their scrape history."""

from time import perf_counter

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "piaf_http_requests_total",
            "HTTP responses, excluding metrics scrapes.",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.duration = Histogram(
            "piaf_http_request_duration_seconds",
            "HTTP time including response streaming.",
            ["method", "route"],
            registry=self.registry,
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
        )
        self.events = Counter(
            "piaf_ingestion_events_total",
            "Committed ingestion outcomes since process start.",
            ["event_type", "outcome"],
            registry=self.registry,
        )
        self.rejected = Counter(
            "piaf_ingestion_rejected_requests_total",
            "Rejected ingestion requests; these are requests, not individual events.",
            ["event_type", "status"],
            registry=self.registry,
        )

        self.latency = Histogram(
            "piaf_model_inference_duration_seconds",
            "Mobile inference time from accepted telemetry.",
            ("model_version", "platform", "device_class"),
            buckets=(0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 2, 5, 10),
            registry=self.registry,
        )
        self.birds = Histogram(
            "piaf_model_birds_per_photo",
            "Detected birds per photo in accepted telemetry.",
            ("model_version",),
            buckets=(0, 1, 2, 3),
            registry=self.registry,
        )
        self.predictions = Counter(
            "piaf_model_predictions_total",
            "Predictions in accepted telemetry.",
            ("model_version", "predicted_class", "abstained"),
            registry=self.registry,
        )
        self.confidence = Histogram(
            "piaf_model_prediction_confidence",
            "Confidence before abstention in accepted telemetry.",
            ("model_version",),
            buckets=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1),
            registry=self.registry,
        )

    def render(self):
        return generate_latest(self.registry), CONTENT_TYPE_LATEST

    def observe_telemetry(self, event):
        version = event["model_version"]
        self.latency.labels(
            version, event["platform"], event.get("device_class", "unknown")
        ).observe(event["inference_time_ms"] / 1000)
        self.birds.labels(version).observe(event["pigeon_count"])
        confidence = self.confidence.labels(version)
        for bird in event["predictions"]:
            self.predictions.labels(
                version, bird["predicted_class"], str(bird["abstained"]).lower()
            ).inc()
            confidence.observe(bird["confidence"])


class HTTPMetrics:
    """ASGI middleware measuring the full response with bounded route labels."""

    def __init__(self, app, metrics):
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = perf_counter()
        status = 500

        async def observe_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, observe_send)
        finally:
            route = getattr(scope.get("route"), "path", "unmatched")
            if route != "/metrics":
                method = scope["method"]
                if method not in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}:
                    method = "OTHER"
                self.metrics.requests.labels(method, route, str(status)).inc()
                self.metrics.duration.labels(method, route).observe(perf_counter() - started)
