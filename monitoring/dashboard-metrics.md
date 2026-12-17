# Dashboard metrics

The three model dashboards default to `piaf-simulator` while the mobile app is unavailable. The **Source** selector switches to `piaf-api` to view accepted telemetry. Links from the simulator select `piaf-simulator`, one run and its time range. Both jobs expose the same model metric names, labels and histogram buckets.
API Health & Ingestion uses `piaf-api`.

## Dashboard - Inference Traffic

| Metric | Calculation | Group by | Required inputs |
| --- | --- | --- | --- |
| Inference volume | Total photos and stacked counts per UTC hour. The first and last bars cover the selected parts of those hours. | Total, platform | Telemetry, `platform` |
| Birds detected | Total birds and average birds per photo across the selected period. | Total | `pigeon_count` |
| Detected birds per photo | Number of photos with 0, 1, 2 or 3+ detections. | Detection count | `pigeon_count` |
| Active model versions | Versions with at least one photo in the selected period. | Model version | `model_version` |
| Version comparison | With at least two active versions, stacked hourly bars show each version’s share of photos. Hours with traffic sum to 100%. | Model version | `model_version` |

## Dashboard - Mobile Inference Latency

| Metric | Calculation | Group by | Required inputs |
| --- | --- | --- | --- |
| Mobile inference latency | Histogram estimates of p50 and p95, displayed in milliseconds for the selected period, by 3-hour UTC window, and by device class. | Total, time window, device class | `inference_time_ms`, `device_class` |
| Latency samples | Number of photos with a recorded inference duration. | Total | `inference_time_ms` |

## Dashboard - Prediction Outputs

| Metric | Calculation | Group by | Required inputs |
| --- | --- | --- | --- |
| Bird predictions | Number of bird predictions, including abstentions. | Total | `predictions` |
| Assigned species | Number of non-abstained predictions in each class. | Predicted class | `predictions[].predicted_class`, `predictions[].abstained` |
| Median confidence | Histogram estimate of p50 before applying the abstention threshold. | Total | `predictions[].confidence` |
| Abstention rate | Predictions with `abstained=true` ÷ all bird predictions. | Total, 3-hour UTC window | `predictions[].abstained` |

### Correction rate (specified for future display)

Count distinct birds whose latest correction differs from the original class, divided by all bird predictions in the same inference period. Group by original model version and predicted class. Match feedback by prediction ID and object ID, keep unmatched feedback pending, and deduplicate feedback by event ID. Count each bird once using the latest correction by `occurred_at` before the stated feedback observation cutoff. This metric measures user corrections and is subject to feedback bias.

## Dashboard - API Health & Ingestion

| Metric | Calculation | Group by | Required inputs |
| --- | --- | --- | --- |
| API scrape status | `up=1` when Prometheus can scrape the API. | API scrape target | Prometheus `up` |
| Accepted and duplicate events | Total and rate of accepted or duplicate events. | Event type, outcome | Ingestion outcome per event |
| Rejected requests | Total and rate of rejected ingestion requests. One request can carry multiple events. | Event type, HTTP status | Ingestion route, HTTP status |
| HTTP latency | Histogram estimate of p95 response time. | Route | HTTP duration histogram |
| HTTP server errors | Rate of HTTP 5xx responses. | Route, HTTP status | HTTP response counter |

## Dashboard - Model Quality

| Metric | Calculation | Group by | Required inputs |
| --- | --- | --- | --- |
| Corrections | Birds marked `disagree` ÷ all evaluated birds over the last seven days. | Model version, scrape target | Matched telemetry and feedback |
| Evaluated birds | Birds with a matched prediction and feedback over the last seven days. | Model version, scrape target | Matched telemetry and feedback |
| Retraining threshold | Reached when at least 30 birds are evaluated and at least 20% disagree. | Model version, scrape target | `piaf:feedback_review_decision` |
| Prometheus alert | Active when `PiafModelFeedbackReview` is firing. | Model version, scrape target | Prometheus `ALERTS` |

## Shared rules

- **Counting.** Each simulated photo updates the simulator metrics. The API updates the same metric families only for newly accepted telemetry after the database commit. Ratios use the same window and filters, with no value for a zero denominator.
- **Timing.** The simulator writes one snapshot every 15 seconds. Model dashboards calculate counts from differences between cumulative samples at the window boundaries. The first and last windows can be partial. Prometheus scrapes API counters every 15 seconds, so late uploads appear around receipt time. Model counter differences can undercount across API restarts. API stat panels count observed counter increases without extrapolation and treat a decrease as a reset. They subtract the increase before the selected start, looking back 15 days to cover scrape gaps. A series first observed in the selected period starts from zero. Events between scrapes can go uncounted if the process resets before Prometheus observes them. A restart is only detectable here if the next sample is lower than the previous one. Rate charts need at least two samples for a series.
- **Labels.** The `instance` label identifies a simulation run for `piaf-simulator` and a scrape target for `piaf-api`. Keep per-event IDs out of metric labels.

[Telemetry schema](../contracts/telemetry-event.schema.json) · [Feedback schema](../contracts/feedback-event.schema.json) · [Local Swagger](http://localhost:8000/docs)
