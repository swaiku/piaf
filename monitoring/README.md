# monitoring/

Monitoring a model that runs on phones. Owner: P4, with P3 for deploying the stack. Nothing is implemented yet.

```
monitoring/
├─ telemetry/    definition and processing of the events received from phones
├─ drift/        drift computation (images and outputs)
├─ dashboards/   Grafana dashboards, exported as files
└─ alerts/       alert rules and the triggers for retraining and rollback
```

## The core problem

Inference runs on the phone, so the server sees no prediction unless the app sends it. Without telemetry from the app there is nothing to monitor about the model. That is the main difference from a model served behind an API.

The course separates service performance, data quality, drift (data and concept) and model metrics (accuracy, confidence). Here is how each one applies.

## Three layers

### Layer 1: service and model distribution

This is what the server sees directly: API latency and errors, the volume of telemetry received, whether model downloads succeed, adoption by model version (how many phones run which version), and hosting cost. The tools are Prometheus metrics exposed by `pigeon-api` and Grafana for display.

### Layer 2: prediction quality in the field

Some signals need no ground truth:

- the distribution of predicted classes (chi-squared against the training reference);
- the confidence histogram (median, share below the threshold);
- the abstention rate (`other`);
- the distribution of pigeon counts per photo;
- inference latency, by device class;
- the model version, to compare canary and stable.

Users give us a little ground truth:

- The correction rate is the share of predictions a user corrects, by version and by class. It is a useful error signal, but biased. Only some users correct, and obvious errors get corrected more often than subtle ones.
- A periodic audit relabels a small sample of photos by hand, mostly low-confidence ones, to estimate true precision.

### Layer 3: image drift

The course says to track embeddings for images instead of pixels.

- Compare the distribution of the classifier's production embeddings with the training one (the reference).
- Methods to compare: per-dimension tests (Kolmogorov-Smirnov) after dimensionality reduction, MMD, or a domain classifier (a model that tries to tell production from reference; if it succeeds, there is drift).
- Tools named in the course: Evidently AI and alibi-detect.
- Embeddings come either from telemetry (a reduced vector sent by the app) or from photos uploaded with consent and embedded on the server with `pigeon-predictor`.

The course lists sudden, gradual and recurring drift. A new phone model or camera app update is sudden, the season or the light is gradual, and day and night recur. The type of drift affects how often we retrain.

## Automatic triggers (the core of level 4)

Rules evaluated daily. The thresholds are to be calibrated.

| Signal | Example rule | Action |
|---|---|---|
| median confidence falling | below X for N days | run `retrain.yml` |
| abstention rate rising | above X% | run `retrain.yml` and start active selection |
| embedding drift | score above the threshold | alert and run `retrain.yml` |
| canary correction rate | worse than stable beyond a margin, with enough samples | run `rollback.yml` |
| canary correction rate | not worse over the observation period | promote to `stable` |

The technical path is a Grafana alert (or Alertmanager), then a webhook, then a GitHub Actions `workflow_dispatch`.

Active selection picks, among the uploaded photos, those with low confidence or far from the reference, and puts them first in the annotation queue. This is how production helps improve the model.

## Limits to state to the professor

- With few users there are few statistics. Deciding a promotion or a rollback on a handful of photos is fragile, so automatic decisions need a minimum sample size.
- There is no true ground truth in production. The correction rate and the audit are proxies.
- During development there will probably be no real traffic. We need a traffic simulator that replays photos (the test set, phone photos) to `/telemetry` the way the app would, then injects artificial drift (night photos, blur, a new phone model, a species absent from training). This is how we show that detection and the trigger work.

## Privacy

- The install id is random and never tied to a person.
- No location and no EXIF metadata.
- Photos are sent only with explicit, clear consent in the app.
- Retention time is defined and documented.
- User photos can show people, so we need a filter or a blur before storage (to discuss).

## To do

### Telemetry (with P3 and the app repository)
- [ ] Fix the event schema (`contracts/`): fields, sizes, send frequency, deferred sending when offline.
- [ ] Decide whether the app sends a reduced embedding or only the model outputs.
- [ ] Define what the app does when telemetry is refused (it must still work).

### Metrics and dashboards
- [ ] Choose the exposed metrics (counters, histograms) and their labels (version, channel, class).
- [ ] Grafana dashboards: (1) service, (2) prediction quality, (3) drift, (4) canary against stable.
- [ ] Export the dashboards as files into `dashboards/` so they are versioned.

### Drift
- [ ] Build the reference: embeddings of the training set, versioned with the model because they change with each version.
- [ ] Compare two or three detection methods on simulated drift and keep the most reliable one.
- [ ] A daily job that computes drift and exposes the score to Prometheus.

### Alerts and the closed loop
- [ ] Write the alert rules from the table above, with thresholds justified by simulations.
- [ ] Wire alert to `workflow_dispatch` (with P3).
- [ ] Set the minimum sample size and the canary observation period.
- [ ] Active selection: the criterion, the volume per week and the annotation queue.

### Simulator
- [ ] A script that replays images to the API like an app, with modes for normal traffic, sudden drift and gradual drift.
- [ ] A demo scenario for the presentation: injected drift, alert, retraining, canary release, promotion.

### App measurements
- [ ] Agree with the app repository on how to measure latency, memory and battery on real phones.
