# Monitoring deployment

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
