# Run Grafana locally

Start Docker Desktop. Open **PowerShell** at the repository root:

```powershell
$composeFile = "monitoring/docker-compose.yml"
$grafanaUrl = "http://localhost:3000"

docker compose -f $composeFile up -d
Start-Process $grafanaUrl
```

Sign in with **admin / admin**, then choose a new password.

To stop, in the same **PowerShell** session:

```powershell
docker compose -f $composeFile down
```

Data stays in the Docker volume. Do not add `-v` if you want to keep it.

[Google Cloud deployment status](../infra/cloud/README.md).
