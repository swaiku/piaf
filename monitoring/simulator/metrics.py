"""Prometheus counters and histograms for simulated telemetry."""

from prometheus_client import CollectorRegistry, Counter, Histogram

from engine import DEVICE_FACTORS, PLATFORMS, SPECIES, Config


class SimulatorMetrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.latency = Histogram(
            "piaf_model_inference_duration_seconds",
            "Mobile inference time for simulated telemetry.",
            ("model_version", "platform", "device_class"),
            buckets=(0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 2, 5, 10),
            registry=self.registry,
        )
        self.birds = Histogram(
            "piaf_model_birds_per_photo",
            "Detected birds per simulated photo.",
            ("model_version",),
            buckets=(0, 1, 2, 3),
            registry=self.registry,
        )
        self.predictions = Counter(
            "piaf_model_predictions_total",
            "Predictions in simulated telemetry.",
            ("model_version", "predicted_class", "abstained"),
            registry=self.registry,
        )
        self.confidence = Histogram(
            "piaf_model_prediction_confidence",
            "Confidence before abstention in simulated telemetry.",
            ("model_version",),
            buckets=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1),
            registry=self.registry,
        )
        # Initialize zero-valued series for the first historical snapshot.
        version = Config().model_version
        for platform in PLATFORMS:
            for device_class in DEVICE_FACTORS:
                self.latency.labels(version, platform, device_class)
        self.birds.labels(version)
        self.confidence.labels(version)
        for species in SPECIES:
            for abstained in ("true", "false"):
                self.predictions.labels(version, species, abstained)

    def observe(self, event):
        version = event["model_version"]
        self.latency.labels(version, event["platform"], event["device_class"]).observe(
            event["inference_time_ms"] / 1000
        )
        self.birds.labels(version).observe(event["pigeon_count"])
        confidence = self.confidence.labels(version)
        for bird in event["predictions"]:
            self.predictions.labels(
                version, bird["predicted_class"], str(bird["abstained"]).lower()
            ).inc()
            confidence.observe(bird["confidence"])
