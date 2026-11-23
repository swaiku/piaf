"""Generate linked synthetic fixtures; never write to or call a production API."""

import json
import math
import random
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from uuid import UUID

from jsonschema import Draft202012Validator, FormatChecker

CONTRACTS = Path(__file__).resolve().parents[2] / "contracts"
SPECIES = ("feral pigeon", "wood pigeon", "collared dove", "other")
PLATFORMS = ("android", "ios", "web")
PROFILES = ("normal", "sudden", "gradual")
DEVICE_FACTORS = {"low": 1.6, "mid": 1.0, "high": 0.65}
AVERAGE_DEVICE_FACTOR = sum(DEVICE_FACTORS.values()) / len(DEVICE_FACTORS)


@dataclass(frozen=True)
class Config:
    count: int = 120
    seed: int = 42
    start_at: str = "2026-01-01T00:00:00Z"
    interval_seconds: float = 2
    model_version: str = "0.0.0-sim.1"
    feedback_rate: float = 0.2
    profile: str = "normal"
    single_install: bool = False
    average_latency_ms: float = 178.75
    latency_variation: float = 0.4
    average_abstention_threshold: float = 0.6
    abstention_variation: float = 0.08
    average_birds: float = 1.2
    bird_count_variation: float = 0.2


@dataclass
class Bundle:
    telemetry: list[dict]
    feedback: list[dict]


@lru_cache(maxsize=1)
def validators():
    return {
        kind: Draft202012Validator(
            json.loads((CONTRACTS / f"{kind}.schema.json").read_text()),
            format_checker=FormatChecker(),
        )
        for kind in ("telemetry-event", "feedback-event")
    }


def timestamp(value):
    return value.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def change_strength(profile, index, count):
    progress = index / max(count - 1, 1)
    if profile == "sudden":
        return float(progress >= 0.5)
    return progress if profile == "gradual" else 0.0


def generate_user(config, rng, start, end, average_gap_minutes, gap_variation):
    first_photo_window = min((end - start).total_seconds(), average_gap_minutes * 60)
    minimum_gap = average_gap_minutes * (1 - gap_variation)
    maximum_gap = average_gap_minutes * (1 + gap_variation)
    photo_at = start + timedelta(seconds=rng.uniform(0, first_photo_window))
    photo_times = []
    while photo_at <= end:
        photo_times.append(photo_at)
        photo_at += timedelta(minutes=rng.uniform(minimum_gap, maximum_gap))
    return generate(
        replace(config, count=len(photo_times), seed=rng.getrandbits(128), single_install=True),
        photo_times=photo_times,
    )


def generate(config: Config, *, photo_times=None) -> Bundle:
    if type(config.count) is not int or not 1 <= config.count <= 5000:
        raise ValueError("Photo count must be between 1 and 5000")
    if not math.isfinite(config.feedback_rate) or not 0 <= config.feedback_rate <= 1:
        raise ValueError("Feedback rate must be between 0 and 1")
    if not 0 <= config.average_abstention_threshold <= 1:
        raise ValueError("Average abstention threshold must be between 0 and 1")
    if not 0 <= config.average_birds <= 3:
        raise ValueError("Average birds per photo must be between 0 and 3")
    if not all(
        0 <= variation <= 1
        for variation in (config.latency_variation, config.abstention_variation, config.bird_count_variation)
    ):
        raise ValueError("Variations must be between 0 and 1")
    if not math.isfinite(config.interval_seconds) or not 0 < config.interval_seconds <= 30 * 86400:
        raise ValueError("Interval must be greater than 0 and at most 30 days")
    if config.profile not in PROFILES:
        raise ValueError("Unknown profile")
    start = datetime.fromisoformat(config.start_at)
    if start.tzinfo is None:
        raise ValueError("Start time must include a timezone")
    rng = random.Random(config.seed)
    feedback_rng = random.Random(config.seed ^ 0x50494146)
    install_rng = random.Random(config.seed ^ 0x50494141)

    def identifier(source=rng):
        return str(UUID(int=source.getrandbits(128), version=4))

    installs = [identifier() for _ in range(1 if config.single_install else 8)]
    threshold = config.average_abstention_threshold
    jitter = min(threshold * config.abstention_variation, threshold, 1 - threshold)
    thresholds = {
        install: threshold + install_rng.uniform(-jitter, jitter) for install in installs
    }
    bird_jitter = min(config.average_birds * config.bird_count_variation, 3 - config.average_birds)
    bird_weights = {}
    for install in installs:
        probability = (config.average_birds + install_rng.uniform(-bird_jitter, bird_jitter)) / 3
        bird_weights[install] = [
            math.comb(3, count) * probability**count * (1 - probability)**(3 - count)
            for count in range(4)
        ]
    telemetry, feedback = [], []
    for index in range(config.count):
        strength = change_strength(config.profile, index, config.count)
        occurred = (
            photo_times[index]
            if photo_times is not None
            else start + timedelta(seconds=index * config.interval_seconds)
        )
        device = rng.choice(tuple(DEVICE_FACTORS))
        install = rng.choice(installs)
        birds = rng.choices(range(4), weights=bird_weights[install])[0]
        predictions = []
        for bird in range(birds):
            confidence = round(rng.uniform(0.65, 0.99) - strength * rng.uniform(0.2, 0.45), 4)
            abstained = confidence < thresholds[install]
            species = rng.choices(SPECIES, weights=(60 - 35 * strength, 25, 10, 5 + 35 * strength))[
                0
            ]
            left = 0.03 + bird * 0.3
            prediction = {
                "object_id": identifier(),
                "bbox": [round(left, 3), 0.2, round(left + 0.22, 3), 0.7],
                "predicted_class": "other" if abstained else species,
                "confidence": confidence,
                "abstained": abstained,
            }
            predictions.append(prediction)
        device_factor = DEVICE_FACTORS[device]
        event = {
            "schema_version": "1.0.0",
            "event_id": identifier(),
            "install_id": install,
            "prediction_id": identifier(),
            "image_id": identifier(),
            "occurred_at": timestamp(occurred),
            "model_version": config.model_version,
            "app_version": "0.3.0",
            "platform": rng.choice(PLATFORMS),
            "device_class": device,
            "inference_time_ms": round(
                config.average_latency_ms * device_factor / AVERAGE_DEVICE_FACTOR
                * rng.uniform(1 - config.latency_variation, 1 + config.latency_variation)
                * (1 + strength),
                2,
            ),
            "pigeon_count": birds,
            "predictions": predictions,
            "image_stats": {
                "width_px": 1920,
                "height_px": 1080,
                "brightness": round(rng.uniform(0.5, 0.9) - strength * 0.35, 4),
            },
        }
        validators()["telemetry-event"].validate(event)
        telemetry.append(event)
        for prediction in predictions:
            if feedback_rng.random() >= config.feedback_rate:
                continue
            correction = {
                "schema_version": "1.0.0",
                "event_id": identifier(feedback_rng),
                **{
                    key: event[key]
                    for key in ("install_id", "prediction_id", "image_id", "model_version")
                },
                "object_id": prediction["object_id"],
                "occurred_at": timestamp(
                    occurred + timedelta(seconds=feedback_rng.randint(10, 120))
                ),
                "predicted_class": prediction["predicted_class"],
                "predicted_abstained": prediction["abstained"],
                "corrected_class": feedback_rng.choice(
                    [value for value in SPECIES if value != prediction["predicted_class"]]
                ),
            }
            validators()["feedback-event"].validate(correction)
            feedback.append(correction)

    return Bundle(telemetry, feedback)
