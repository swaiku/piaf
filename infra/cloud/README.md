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

- Updated: 2026-11-09; existing VM `piaf-platform`, `europe-west6-a`, project `piaf-hesso-machledata`.
- VM left running for setup, as requested. No additional VM or disk created.
- Grafana: https://34.65.177.254; API docs: https://34.65.177.254/api/docs.
- Recorded cloud API image: `piaf-api:9fccfcb`, from `origin/feat/p3-platform`. This deployment previously added a fixture-manifest route.
- SQLite backup: `/srv/piaf/backups/api/before-metrics-20261109T142410Z.db`.
- Prometheus: `prom/prometheus:v3.13.5`, container `piaf-prometheus`; scrapes `http://piaf-api:8000/metrics` every 15 seconds.
- Prometheus storage: `/srv/piaf/prometheus`, existing data disk; retention capped at 14 days / 1 GB.
- Grafana data source: `PIAF Prometheus`, UID `piaf-prometheus`, URL `http://piaf-prometheus:9090`.
- Docker network: `piaf-grafana_default`; Prometheus host port `9090` binds to loopback only.
- Earlier cloud simulations sent events to the main API under `/api`. The `piaf-api-sim` instance was removed after transferring its events to `/srv/piaf/api/events.db`.
- The [local simulator](../../monitoring/README.md) writes historical model metrics directly to local Prometheus. The recorded cloud Prometheus setup scrapes `piaf-api:8000`.
- Grafana provisioning: `/opt/piaf-grafana/provisioning/datasources/prometheus.yaml`; Grafana data remains in its existing volume.
- Caddy: PIAF API routes forwarded explicitly; Grafana's own `/api/*` routes preserved; public `/api/metrics` returns 404. Versioned configuration: `infra/docker/Caddyfile`.
- Verified through Grafana: data-source health `OK`; `up{job="piaf-api"}` returns `1`.
- The VM originally provisioned P4 Telemetry and API Service. The repository now provisions Inference Traffic, Mobile Inference Latency, Prediction Outputs, and API Health & Ingestion.
- Dashboard provider installed under `/opt/piaf-grafana/provisioning/`; 20 panel queries validated through Grafana. Ingestion series remain empty until matching traffic is received.
- Login: `admin`; existing password in local `infra/cloud/.env` (Git-ignored).
- The public IP is ephemeral and may change after a VM stop/start.

Stop the VM after setup, from **PowerShell**:

```powershell
$projectId = "piaf-hesso-machledata"
$zone = "europe-west6-a"
$vmName = "piaf-platform"
gcloud compute instances stop $vmName --project=$projectId --zone=$zone
```

Existing disks and stored artifacts remain billable while the VM is stopped.
