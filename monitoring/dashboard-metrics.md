# Dashboard metrics

The three model dashboards use the historical simulations in the Prometheus job `piaf-simulator`. Links from the simulator select one run and its time range.
API Health & Ingestion uses `piaf-api`.

## Dashboard - Inference Traffic

| Metric | Calculation | Group by | Required inputs |
| --- | --- | --- | --- |
| Inference volume | Total photos in the selected period and photos per minute over time. Includes photos with zero birds. | Total, platform, or model version and platform | Simulated telemetry, `model_version`, `platform` |
| Model traffic share | Inference rate for one version ÷ total inference rate over the same window. | Model version | `model_version`, inference rate |
| Birds per photo | Histogram across all models, including zero. Mean per version = birds detected ÷ photos. | All models for the histogram, model version for the mean | `pigeon_count`, `model_version` |

## Dashboard - Mobile Inference Latency

| Metric | Calculation | Group by | Required inputs |
| --- | --- | --- | --- |
| Mobile inference latency | Distribution and histogram estimates of p50/p95. The simulator records latency in seconds. | Overall distribution and percentiles. Percentiles also by device class and by version, platform and device class. | `inference_time_ms`, `model_version`, `platform`, `device_class` |

## Dashboard - Prediction Outputs

| Metric | Calculation | Group by | Required inputs |
| --- | --- | --- | --- |
| Species distribution | Prediction rate for one class ÷ total prediction rate in the same group and window. | Predicted class, overall and per model version | `predictions[].predicted_class`, `model_version` |
| Confidence | Histogram and estimated p50 of confidence before abstention. | Overall histogram and p50, plus p50 per model version | `predictions[].confidence`, `model_version` |
| Abstention rate | Predictions with `abstained=true` ÷ all bird predictions in the same group and window. | Overall and per model version | `predictions[].abstained`, `model_version` |

## Dashboard - API Health & Ingestion

| Metric | Calculation | Group by | Required inputs |
| --- | --- | --- | --- |
| API scrape status | `up=1` when Prometheus can scrape the API. | API scrape target | Prometheus `up` |
| Accepted and duplicate events | Total and rate of accepted or duplicate events. | Event type, outcome | Ingestion outcome per event |
| Rejected requests | Total and rate of rejected ingestion requests. One request can carry multiple events. | Event type, HTTP status | Ingestion route, HTTP status |
| HTTP latency | Histogram estimate of p95 response time. | Route | HTTP duration histogram |
| HTTP server errors | Rate of HTTP 5xx responses. | Route, HTTP status | HTTP response counter |

## Shared rules

- **Counting.** Each simulated photo updates the model metrics. The API deduplicates real events by `event_id`. Ratios use the same window and filters, with no value for a zero denominator.
- **Timing.** The simulator writes one snapshot every 15 seconds across the selected run. Prometheus scrapes API counters every 15 seconds, so late uploads appear around receipt time. `increase()` estimates counts from the samples.
- **Labels.** The `instance` label identifies a simulation run. Keep per-event IDs out of metric labels.

[Telemetry schema](../contracts/telemetry-event.schema.json) · [Feedback schema](../contracts/feedback-event.schema.json) · [Local Swagger](http://localhost:8000/docs)
