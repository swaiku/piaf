# PIAF simulator

The screen has three activity settings (users, hours, average photo interval), the existing
collapsed advanced settings, and two actions:

| Action | Result |
|---|---|
| **Simuler l’activité** | Populate Prometheus and open the corresponding Grafana view. |
| **Simuler les retours** | Send the selected number of evaluated birds and species corrections, then verify the expected alert and workflow. |

Each simulation has its own title, parameter form and compact dated history. The latest three
entries are shown initially; **Charger +** reveals three older entries at a time without deleting
anything. Completed entries are closed by default; opening one shows the same verification steps
and their recorded evidence. The run being followed stays open after completion in the current
browser session; older runs
remain closed by default.
Activity receipts preserve the simulation parameters, exact Prometheus query, expected and observed counts,
and raw response. Feedback entries preserve the client output, observed quality signal and, when
validated, the workflow attempt, critical steps and artifact link. These receipts survive browser
refreshes and new sessions; verified receipts are not replaced by a later connection failure.
Activity verification reads back the exact simulation’s photo count from Prometheus. Feedback
defaults to 30 evaluated birds and 6 corrections; 5/30 keeps the alert inactive, while 6/30 triggers
it. Counts below 30 never trigger this alert.

Only one local simulation runs at a time. Both submit buttons are disabled while it runs, and a
SQLite transaction also rejects a competing submission from an older tab. The history entry is
created before work starts, opens immediately and displays its current stage and progress.
Execution runs outside the page's script, so refreshing or loading more history does not cancel
it. Buttons become available again when local sending and verification finish; a downstream
GitHub workflow can then continue independently. Restarting the simulator server itself marks
unfinished jobs as interrupted instead of silently leaving them running or resending their events.

`PIAF_REVIEW_HISTORY_DB` selects the SQLite history file. Docker stores it in the simulator's
persistent volume. Existing feedback records are migrated without deletion. New runs are appended;
older results are no longer pruned to the latest two. Prometheus retains its own metrics for its
configured duration; the saved verification response remains in the history independently.
The history file is dedicated to one simulator server process; do not point it at the API or
MLflow database. Unrelated schemas are refused. Before upgrading an older history schema, the
simulator creates a sibling `*.before-simulator-*.bak` SQLite backup; backup failure stops the upgrade.
The simulator does not require the Supabase migration documented for future mobile uploads.
On the VM, feedback uses the existing API and its key (`PIAF_REVIEW_API_KEY`, or `PIAF_API_KEY`).
Simulation versions (`0.0.0-review-*` and `0.0.0-sim*`) separate their feedback counts from real
model versions. The webhook routes them to `target=test`; the workflow refuses `target=cloud`.
The existing API exposes rolling feedback counts on `/metrics`, so no additional exporter is
needed on the VM. This does not mean a complete training workflow has been validated.
The same API serves simulation models under `/simulation/models/latest` and
`/simulation/releases/...`, using `/app/data/simulation/releases` and its own `current.json`.
The `test` GitHub environment must use `piaf-api`, the HTTPS API URL ending in
`/api/simulation`, and the host directory `/srv/piaf/api/simulation/releases`.
Activate these settings only after the matching workflow and publisher changes reach the
dispatched branch; older publishers always write to the application's release directory.

Workflow results refresh automatically. A green workflow is insufficient: the simulator checks the exact
run attempt, executed training/comparison, successful evidence and served-version verification,
and an available evidence artifact. Skipped training, failed publication or missing evidence
prevent validation. A rejected candidate is valid when the workflow verifies that the active
model stayed unchanged. Workflow and evidence links are shown with the result; logs are collapsed.

## Run locally

```sh
docker compose -p piaf-review -f monitoring/docker-compose.local.yml \
  -f monitoring/docker-compose.review.yml up -d --build --wait api feedback-exporter prometheus simulator
```

Open [the review simulator](http://127.0.0.1:28501). The regular activity-only stack remains
available through `monitoring/docker-compose.local.yml` at port 8501.
The review stack starts Grafana with the simulator at [port 23000](http://127.0.0.1:23000),
using the same Prometheus. `PIAF_REVIEW_GRAFANA_PORT` changes both the exposed port and the
simulator's Grafana link. The regular activity-only stack keeps Grafana on port 3000.

## Automatic retraining on the VM

The **Simuler un réentraînement** button starts `model-iteration.yml` on `develop`,
with `target=test` and `force=false`. It uses the GitHub token already mounted in
the VM simulator. GitHub prepares the dataset and trains the student automatically.
No annotation CSV or GitHub settings change is needed for this scenario.

The workflow selects 30 distinct iNaturalist training crops with existing species
labels. It excludes the validation fold, frozen test images and exact crop duplicates
of held-out images. Each crop becomes a simulated photo with a full-image bird box.
Six initial predictions deliberately disagree with the existing species labels.
`training_lot.py` sends the linked telemetry and feedback through the real API handlers
in a local API instance. A local storage server supplies the same sample fields and JPEG
download endpoints as Supabase. Installation runs `download_app_photos.sync`, then resolves
the imported corrections with the same identity and consent checks as the real workflow.
`simulation-source.json` records the original crop names and SHA-256 hashes.
These are reused training images. This scenario exercises actual retraining and
publication checks, and provides no evidence of improvement from new mobile corrections.

The runner discovers the public API address from its current manifest, uses the
existing `piaf-api` container and verifies the result through
`http://127.0.0.1:8000/simulation`. It reads the simulation baseline through Docker.
If there is no simulation baseline, it installs a checked copy of the current API
release under the simulation directory. The existing GCP identity supplies DVC,
MLflow and GPU launcher access. Supabase downloads are skipped for this scenario.

After this change is merged into `develop`, **Deploy the VM simulator** updates the
existing simulator automatically using Docker access on the existing runner. It
preserves the mounted history, credentials, network and listening port. It packages
the current Python source in the new image. Deployment fails if the existing token
mount is missing.

To run the test after deployment completes:

1. Open the simulator on the VM.
2. Click **Simuler un réentraînement** once.
3. Follow **Voir le réentraînement dans GitHub**. The page refreshes its status automatically.

GitHub prepares the photos, trains, compares the candidate and applies the existing
promotion criteria. The simulator checks the executed steps and the evidence artifact
before displaying success. A rejected candidate can complete the test with the
previous model still served. Test iterations run sequentially to protect their shared baseline.

The cloud workflow refreshes the consent inventory from Supabase, makes a consistent SQLite
backup of the existing API's events and resolves user corrections automatically. A correction
supplies the human species label. Its photo, bird, checksum, dimensions, consent and latest edit
must all match. An alert-triggered run fails before training if no correction for the alerted
model can be resolved. The weekly run can still train on other eligible photos.

For both input sources, `label_app_photos` checks that every eligible correction keeps its
species, photo ID, bird ID and JPEG checksum in crop metadata. Its report records
`feedback_crops_verified`. The simulation evidence requires this count to match the lot's bird
count, alongside the existing DVC input, student training count and served-version checks.

A successful simulation establishes that the shared server pipeline handles these input
contracts. A phone-to-Supabase trial is still needed to establish that the separate app sends
the expected JPEG, identifiers, checksum and upright dimensions. The producer requirements
are listed in [mobile photo identity](../../docs/mobile-app.md#photo-identity-for-retraining).

## Configure a consented photo lot

- Supply a directory of consented, upright EXIF-free JPEGs and a CSV containing the selected number of **reviewed birds** (30 by default): `file,xmin,ymin,xmax,ymax,label`, normalized boxes, classifier labels.
  Use `PIAF_SIMULATOR_SOURCE_DIR` and `PIAF_SIMULATOR_REVIEW_FILE` for Docker bind mounts.
  If the source contains `metadata.csv`, every selected photo must be listed there with
  `label_source=user` and a positive `pigeon_count`. A missing or moderated photo stops lot
  creation before any output is written; the review CSV must be updated to select eligible photos.
  A separate directory without an inventory remains supported for operator-selected consented JPEGs.
- The simulator receives `PIAF_SIMULATOR_PHOTOS`, `PIAF_SIMULATOR_REVIEW_CSV` and
  `PIAF_SIMULATOR_LOTS`. The button prepares the linked lot for the selected scenario automatically before replay.
  Without the reviewed lot, alert checks still run, but the screen explicitly blocks full-loop validation.
- The runner must see the same generated lots at its `PIAF_SIMULATOR_LOTS` path. Configure that
  directory in the GitHub `test` environment; use a shared host mount for simulator and runner.
  The native Docker lot directory is `/var/lib/piaf-simulator/lots`; the cloud overlay uses
  `/var/lib/piaf-review/lots`. A named Docker volume alone does not share files with a remote runner.
- Connect Alertmanager/the dispatch webhook to the `test` workflow, and provide read access through
  `PIAF_REVIEW_GITHUB_REPOSITORY` and `PIAF_REVIEW_GITHUB_TOKEN_FILE` or `PIAF_REVIEW_GITHUB_TOKEN`.
  The workflow still needs its existing real baseline, DVC/MLflow access and test runner configuration.

The simulator invents initial predictions and takes correction targets from the reviewed CSV.
No manual correction-to-JPEG matching is required. Neither validation nor frozen test photos
belong in these training lots. The real workflow checks new data, trains, evaluates and conditionally
publishes to **test**. A refusal can preserve the active model. No training-force option is sent.

`training_lot.py build/install/replay` remains available for CLI diagnosis. Drawn fixtures are
restricted to plumbing checks and cannot train the bird model. JPEG hashes and event IDs travel
with the lot; replay retries do not duplicate events.

## Tests

```sh
uv run --project monitoring/simulator --frozen --python 3.12 python -m unittest discover -s monitoring/simulator -v
```
