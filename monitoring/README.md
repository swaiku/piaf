# Local monitoring

État du déploiement cloud et liens : [CLOUD.md](CLOUD.md).

## Start Grafana, Prometheus and the simulator

The local stack builds the API from this checkout. Set `PIAF_API_WORKTREE` to use another compatible API checkout.

Run this command from the repository root:

```powershell
docker compose -f monitoring/docker-compose.local.yml up -d --build --wait
```

- [Simulator](http://127.0.0.1:8501)
- [Grafana dashboards](http://127.0.0.1:3000/dashboards)
- [Prometheus](http://127.0.0.1:9090)
- [API health](http://127.0.0.1:8000/health)

## Test with 24 hours of simulated metrics

Open the [simulator](http://127.0.0.1:8501), choose the traffic settings and click **Simuler dans Prometheus**. The default is 40 users over 24 hours. The simulator writes a sample every 15 seconds to local Prometheus. Click **Voir cette simulation dans Grafana** to open the selected run. **API Health & Ingestion** displays metrics scraped from the API.

To load the same demo from PowerShell:

```powershell
docker compose -f monitoring/docker-compose.local.yml exec -T simulator python monitoring/simulator/history.py
```

The model dashboards open on `piaf-simulator` while the mobile app is unavailable. The **Source** selector also offers `piaf-api` to view accepted telemetry.

## Reset local Prometheus history

Run these commands from the repository root to delete all stored Prometheus samples and start collecting again:

```powershell
docker compose -f monitoring/docker-compose.local.yml rm --stop --force --volumes prometheus
docker compose -f monitoring/docker-compose.local.yml up -d --no-deps --wait prometheus
```

## Reset Grafana settings and Prometheus history

```powershell
docker compose -f monitoring/docker-compose.local.yml down --volumes
docker compose -f monitoring/docker-compose.local.yml up -d --build --wait
```
