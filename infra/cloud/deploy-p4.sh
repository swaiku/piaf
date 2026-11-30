#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/piaf-deploy"
chmod -R u+w contracts 2>/dev/null || true
tar -xf piaf-simulator-deploy.tar

sudo mkdir -p /opt/piaf-grafana/provisioning/dashboard-files
sudo cp -a /opt/piaf-grafana/provisioning/dashboard-files "/opt/piaf-grafana/dashboard-files-backup-$(date +%Y%m%dT%H%M%S)"
sudo rm -f /opt/piaf-grafana/provisioning/dashboard-files/*.json
sudo cp dashboard-files/*.json /opt/piaf-grafana/provisioning/dashboard-files/
sudo rm -f /opt/piaf-grafana/provisioning/dashboard-files/piaf-api-service.json /opt/piaf-grafana/provisioning/dashboard-files/piaf-p4-telemetry.json

docker build -t piaf-simulator:p4 -f monitoring/simulator/Dockerfile .

prom_config=/home/ismaboy/piaf/monitoring/prometheus/prometheus.yml
if ! sudo grep -q out_of_order_time_window "$prom_config"; then
  printf '\nstorage:\n  tsdb:\n    out_of_order_time_window: 25h\n' | sudo tee -a "$prom_config" >/dev/null
fi
sudo docker stop piaf-prometheus
sudo docker rm piaf-prometheus
sudo docker run -d --name piaf-prometheus --restart unless-stopped \
  --network piaf-grafana_default -p 127.0.0.1:9090:9090 \
  -v /srv/piaf/prometheus:/prometheus \
  -v "$prom_config":/etc/prometheus/prometheus.yml:ro \
  prom/prometheus:v3.13.5 \
  --config.file=/etc/prometheus/prometheus.yml \
  --storage.tsdb.path=/prometheus \
  --storage.tsdb.retention.time=14d \
  --storage.tsdb.retention.size=1GB \
  --enable-feature=promql-duration-expr,promql-extended-range-selectors,promql-experimental-functions \
  --web.enable-otlp-receiver

sudo docker rm -f piaf-simulator 2>/dev/null || true
grafana_domain=$(sudo sed -n 's/^GRAFANA_DOMAIN=//p' /opt/piaf-grafana/.env)
sudo docker run -d --name piaf-simulator --restart unless-stopped \
  --network piaf-grafana_default -p 127.0.0.1:8501:8501 \
  -e PIAF_PROMETHEUS_URL=http://piaf-prometheus:9090 \
  -e "PIAF_GRAFANA_URL=https://$grafana_domain" \
  piaf-simulator:p4
