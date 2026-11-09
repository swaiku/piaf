# Run Grafana locally

Start Docker Desktop. Open **PowerShell** at the repository root:

```powershell
$composeFile = "monitoring/docker-compose.yml"
$grafanaUrl = "http://localhost:3000"
$env:PROMETHEUS_URL = "http://host.docker.internal:9090"

docker compose -f $composeFile up -d
Start-Process $grafanaUrl
```

Sign in with **admin / admin**, then choose a new password.

`PIAF Prometheus` is configured automatically. Set `PROMETHEUS_URL` to the
Prometheus server reachable from the Grafana container. The default above uses
Prometheus on your PC, port 9090; this Compose starts Grafana only.
The `PIAF` folder contains the provisioned Telemetry and API Service dashboards.

To stop, in the same **PowerShell** session:

```powershell
docker compose -f $composeFile down
```

Data stays in the Docker volume. Do not add `-v` if you want to keep it.

[Google Cloud deployment status](../infra/cloud/README.md).
