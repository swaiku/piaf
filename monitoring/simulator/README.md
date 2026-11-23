# PIAF Prometheus simulator

Start the [local monitoring stack](../README.md) from the repository root:

```powershell
docker compose -f monitoring/docker-compose.local.yml up -d --build --wait
```

Open [the simulator](http://127.0.0.1:8501) to set the user count, the period (1–24 hours) and the average time between each user's photos. **Paramètres avancés** sets variations, latency, the abstention threshold and birds per photo. Click **Simuler dans Prometheus**, then **Voir cette simulation dans Grafana**. The default run simulates 40 users over 24 hours.

## Tests

```powershell
docker compose -f monitoring/docker-compose.local.yml exec -T simulator python -m unittest discover -s monitoring/simulator
```
