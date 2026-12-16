# PIAF platform on Google Cloud

## Current deployment

| Resource | Value |
|---|---|
| Project | `piaf-hesso-machledata` |
| VM | `piaf-platform`, `europe-west6-a`, `e2-standard-2` |
| OS / boot disk | Debian 12 / 30 GB |
| Data disk | `piaf-platform-data`, 20 GB, automatic deletion disabled |
| Mount | `/srv/piaf`, ext4, mounted by UUID in `/etc/fstab` |
| Runtime identity | `piaf-platform@piaf-hesso-machledata.iam.gserviceaccount.com` |
| MLflow artifacts | `gs://piaf-hesso-machledata-mlflow/artifacts` |
| Docker registry | `europe-west6-docker.pkg.dev/piaf-hesso-machledata/piaf` |

The runtime identity has `roles/storage.objectAdmin` on the MLflow bucket and
`roles/artifactregistry.reader` on the `piaf` repository. No service-account key
is needed: the container obtains credentials from the VM metadata service.
MLflow metadata and registry records live in `/srv/piaf/mlflow/mlflow.db`.
Artifacts live in GCS; bucket access alone does not grant SSH or MLflow access.

## Prerequisites

The VM, attached disk, bucket, registry and IAM bindings were created manually.
These files describe that deployment; they do not provision those resources.
Docker Engine and the Compose plugin must be installed on the VM using the
[Docker Debian instructions](https://docs.docker.com/engine/install/debian/).
Use the project's Python 3.12 baseline for the MLflow image.

## Connect and check storage

From your computer:

```sh
gcloud compute ssh piaf-platform \
  --project=piaf-hesso-machledata --zone=europe-west6-a
```

On the VM:

```sh
findmnt /srv/piaf
lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS
sudo findmnt --verify --verbose
```

The existing data disk is already formatted. Do not run `mkfs` on it again.
For a replacement VM, attach the existing disk, add its filesystem UUID to
`/etc/fstab`, mount it at `/srv/piaf`, and check the mount before starting Docker.

## Deploy the versioned configuration

Place a checkout of this repository on the VM, for example at `~/piaf`.
Use your normal Git access; do not put access tokens in configuration files.
The existing experimental Compose project is at `~/piaf-platform`.

First install the storage guard from the repository root on the VM:

```sh
sudo mkdir -p /etc/systemd/system/docker.service.d
sudo install -m 0644 infra/cloud/docker-storage.conf \
  /etc/systemd/system/docker.service.d/piaf-storage.conf
sudo systemctl daemon-reload
systemctl cat docker.service
```

This guard applies to the VM's entire Docker daemon. `RequiresMountsFor` orders
startup after the mount, and `mountpoint` blocks Docker if `/srv/piaf` is merely
an unmounted directory. It takes effect on the next Docker start. Restart Docker
only during a maintenance window because it affects all containers on the VM.

Prepare the configuration and build before stopping the running service:

```sh
cd ~/piaf/infra/docker
cp -n .env.example .env
mountpoint -q /srv/piaf
sudo install -d -o 10001 -g 10001 /srv/piaf/mlflow
sudo docker compose --env-file .env config --quiet
sudo docker compose --env-file .env build
```

Keep the existing container running if validation or build fails. When the image
is ready, stop the old Compose project, then start this one with the same project
name and the same database path. Never run both servers against SQLite at once.

```sh
sudo docker compose -f "$HOME/piaf-platform/compose.yaml" \
  -p piaf-platform down
sudo docker compose --env-file .env -p piaf-platform up -d --wait --wait-timeout 240
sudo docker compose --env-file .env -p piaf-platform ps
curl --fail http://127.0.0.1:5000/health
```

Keep the old files until the checks pass. If startup fails, stop the new project
before starting the old one. This change keeps MLflow at 3.17.2; it is not a
database upgrade or migration. A consistent SQLite backup and restoration
procedure is still to implement before any MLflow version upgrade.

## Team access and validation

MLflow binds to loopback on the VM. From each team member's computer:

```sh
gcloud compute ssh piaf-platform \
  --project=piaf-hesso-machledata --zone=europe-west6-a \
  -- -N -L 15000:127.0.0.1:5000
```

Keep this terminal open and visit <http://localhost:15000>. Clients use
`MLFLOW_TRACKING_URI=http://127.0.0.1:15000`. Members need SSH permissions and
permission to use the VM's service account. Google Cloud IAM does not provide
per-user permissions inside MLflow: everyone accessing this server through SSH
can use its tracking and artifact APIs. Public HTTPS/authentication is not set up.

The initial deployment passed an artifact upload/download test and retrieved the
same run after container recreation. Repeat this check after deployment: create
an infrastructure-only experiment, log a text file, download it and compare its
contents, recreate the container, then retrieve the same run and file. Check
that the Compose service becomes healthy. Real training scripts should log the
Git commit, DVC revision and model metrics; this image does not include Git.

## Stop and start to reduce costs

Run these from your computer, after coordinating with teammates and finishing
active training/logging jobs:

```sh
gcloud compute instances stop piaf-platform \
  --project=piaf-hesso-machledata --zone=europe-west6-a
gcloud compute instances start piaf-platform \
  --project=piaf-hesso-machledata --zone=europe-west6-a
```

Use `stop` when finished and `start` when needed, not both consecutively.
Compute charges stop while the VM is stopped; disks and stored artifacts remain
billable. The ephemeral public IP can change, so connect using the VM name.
After a start, check the mount and `docker compose ps`; `unless-stopped` restarts
the container automatically unless it was explicitly stopped beforehand.

## Remaining work

SQLite backups/restoration, image publication and GitHub Actions deployment,
FastAPI, DVC training orchestration, and monitoring are not implemented here.
PIAF will publish one current numbered release, without stable/canary channels,
while keeping previous releases available for rollback.

## P4 monitoring deployment

Grafana and Caddy use `/opt/piaf-grafana/.env` on `piaf-platform`. Read the public host
with `sudo grep '^GRAFANA_DOMAIN=' /opt/piaf-grafana/.env`. Use that value for the public
Grafana URL, the API under `/api`, and the REST Client environment. When the public IP
changes, update that setting and recreate the Grafana/Caddy services with their existing
Compose project before deploying P4.

On the VM, check out the desired revision and run these commands from the repository root:

```bash
sudo env PIAF_API_IMAGE="piaf-api:$(git rev-parse --short HEAD)" docker compose \
  -p piaf-api -f infra/docker/compose.api.yaml up -d --build --wait
bash infra/cloud/deploy-p4.sh
```

The API command uses the existing `/srv/piaf/config/api.env` and keeps the existing event
store. The P4 script loads Prometheus and the simulator with Compose on the existing
`piaf-grafana_default` network, backs up and updates the provisioned dashboard files,
and preserves `/srv/piaf/prometheus`. Prometheus scrapes `piaf-api:8000/metrics` every
15 seconds and keeps up to 14 days or 1 GB of samples. Prometheus and the simulator listen
on loopback. Check `up{job="piaf-api"}` in Grafana and use the [SSH tunnel](../../monitoring/CLOUD.md)
to verify a simulation. Public `/api/metrics` returns 404.

### Historical demo events

The read-only comparison on 2026-11-30 found five telemetry events and four feedback
events from version `0.0.0-sim.3775790361` in both `/srv/piaf/simulation/events.db` and the
production `/srv/piaf/api/events.db`, with matching IDs and payloads. Production also
contained three telemetry events from version `0.0.0-sim.997713468`.

Before running drift analysis or retraining, review the selection and quarantine the
two demo runs. The script moves the selected rows into `quarantined_events` and removes
them from `events` in one transaction. Exports for drift and training use `events`.

```bash
sudo python3 infra/cloud/quarantine-simulated-events.py /srv/piaf/api/events.db
sudo python3 infra/cloud/quarantine-simulated-events.py /srv/piaf/api/events.db --apply
```

The current simulator writes only to Prometheus.

## P4 GPU training

### One remaining training run

`model-iteration.yml` defaults to `check_only=true`, including alert dispatches,
the simulator button and the weekly schedule. It prepares the exact data, checks
the deployed publisher and active model, downloads and runs both models, checks
MLflow, and forces the CPU evaluation/export/release path with the existing student.
The cloud target also checks publication IAM permissions and the bucket pointer.
The report says **PREFLIGHT PASSED — NO GPU TRAINING OR PUBLICATION**; it does not
claim a completed model iteration. CPU preflights still use CPU, storage and MLflow.

After merging, run this mode first on the intended target and observed version.
Inspect its `decision.html` and `preflight/check.json`. A preflight failure blocks
training. Only a manual dispatch with `check_only=false` can request new training.
`force` bypasses the unchanged-data skip; it does not bypass these checks or the budget.

Before creating a VM, the launcher atomically consumes the sole slot in
`/srv/piaf/runner/gpu-budget.db`. This file persists across jobs and targets.
Retries cannot consume a second slot. A failed launch also leaves the slot consumed:
inspect the run before deliberately provisioning another budget. Do not delete
the file to retry an export or publication failure.

Prefer recovery of an already paid run. In **PIAF model iteration → Run workflow**:

1. Use `target=test`, `observed_version=0.0.0-review-degraded-784adda1a4b84ad694383d4fbffcc2e6`,
   `resume_run=49624655205-1`, `force=false`, `check_only=true` to check run #19's saved student.
2. Once these checks pass, use the same inputs with `check_only=false` to export,
   compare and conditionally publish that student. A nonempty `resume_run` always
   reuses weights and never falls back to training, even on missing/corrupt evidence.

Recovery requires the original target and observed version, unchanged modelling
code/settings/frozen inputs, matching SHA-256 and MLflow run, and recoverable DVC outputs.
The candidate gets the next free version against the currently active release;
the original training provenance is retained. The gate is applied again, unchanged.
An old approval cannot guarantee approval against a newer active model.

New runs retain the complete student directory in their evidence. The GPU also
uploads `checkpoint.tar`, its lock and metrics, and `checkpoint-ready` before
`dvc push`. If DVC upload fails after training, the launcher retrieves this paid result.
If failure occurs before a checkpoint is saved, inspect `runs/p4/<vm>/` and the
training log; recovery cannot recreate weights that were never saved.

The preflight cannot prove future model quality, CUDA execution, trainer-identity
permissions, Spot capacity or absence of preemption. Spot preemption remains a risk
for the final run. The current default-branch workflow stays in effect until these
changes reach that branch; a merge only into `develop` does not update `main`'s schedule.

The `PIAF model iteration` workflow runs on the self-hosted runner `piaf-platform`
(label `piaf-model`, user `piaf-runner`, home `/srv/piaf/runner`). Only the
`distill_student` stage leaves it: [train-on-gpu.sh](train-on-gpu.sh) signs in as
`piaf-launcher` through the GitHub workload identity pool (refs `develop` and `main`),
creates a `g2-standard-4` Spot VM with one L4 in `europe-west6-b` (or `-c`) running as
`piaf-trainer`, and waits for it. The VM runs [trainer-startup.sh](trainer-startup.sh):
it trains, logs to MLflow, runs `dvc push`, writes its lock file, metrics, log and a
`done` marker under `gs://piaf-hesso-machledata-releases/runs/p4/<vm>/`, then shuts down.
The runner pulls the outputs and continues with evaluation, export and comparison.

The VM never outlives the job: the workflow deletes it, and Compute Engine deletes it
after `--max-run-duration=3h` or on Spot preemption. A preempted run fails; inspect
the saved results before attempting recovery. Never blindly rerun new GPU training.
`piaf-platform` reads the DVC bucket and may create objects only under `runs/p4/`.
A 15-epoch distillation takes about 3 minutes on the L4 (macro-F1 0.835 on 2026-12-10).
