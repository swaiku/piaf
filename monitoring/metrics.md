# Telemetry metrics

Metrics derived from [telemetry](../contracts/telemetry-event.schema.json) and
[feedback](../contracts/feedback-event.schema.json), shared with P3 and the mobile team.
API HTTP and ingestion counters/histograms are exposed by P3's
`feat/p3-platform` branch. Model-level metrics below are not exported yet.

## Model usage

One inference processes one photo. One prediction describes one detected bird.

- **Inference count**
  - Number of validated telemetry events, deduplicated by `event_id`.
  - Includes photos with no birds.
  - Group by `model_version` and `platform`.
- **Model usage**
  - Inferences per model version / all inferences in the same period.
  - Measures inference traffic, not installed phones.
- **Birds per photo**
  - Distribution of `pigeon_count`, including zero.
  - Group by `model_version`.

## Inference performance

- **Latency**
  - Distribution of `inference_time_ms`; report p50 and p95 in milliseconds.
  - Includes preprocessing and postprocessing; excludes networking and UI.
  - Group by `model_version`, `platform` and `device_class`.
  - Missing `device_class` maps to `unknown`.

## Prediction quality

Metrics use validated events, deduplicated by `event_id`, grouped by `model_version`.

- **Species distribution**
  - Predictions per `predicted_class` / all bird predictions.
- **Confidence**
  - Distribution and p50 of `confidence`, before abstention.
  - Confidence does not measure accuracy.
- **Abstention rate**
  - Predictions with `abstained=true` / all bird predictions.
  - The class `other` alone does not indicate abstention.
- **Correction rate**
  - Distinct birds whose latest correction differs from the original class /
    all bird predictions in the same inference period.
  - Group by original `model_version` and `predicted_class`.
  - Match feedback using `prediction_id` and `object_id`; keep unmatched feedback pending.
  - Deduplicate feedback by `event_id`; count each bird once.
  - State the feedback observation cutoff. Use the latest correction by correction
    `occurred_at` before that cutoff.
  - Biased user signal; does not measure accuracy.

## Integration

- **Event ingestion**
  - Number of accepted, duplicate and rejected events, by event type (`telemetry`, `feedback`).
  - Count at server receipt time. Duplicates and rejected events do not update model metrics.
- **Reporting**
  - Use inference `occurred_at` for reporting periods; late events update their original period.
  - Ratios use the same period and filters; a zero denominator gives no value.
- **API and monitoring**
  - P3 receives and stores events; exposes counters and histograms through `/metrics`.
  - Prometheus records events at ingestion time. Reports by inference time use stored events.
  - No UUIDs in Prometheus labels.
- **Missing measurements**
  - Memory and battery require mobile measurements; absent from current events.
