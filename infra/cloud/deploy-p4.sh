#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

compose=(sudo docker compose -p piaf-p4 --env-file /opt/piaf-grafana/.env -f infra/docker/compose.monitoring.yaml)
"${compose[@]}" config --quiet
"${compose[@]}" build simulator
"${compose[@]}" run --rm --no-deps --entrypoint /bin/promtool prometheus \
  check config /etc/prometheus/prometheus.yml

# The first Compose deployment adopts the names used by the old docker run commands.
for container in piaf-prometheus piaf-simulator; do
  if owner=$(sudo docker container inspect --format '{{index .Config.Labels "com.docker.compose.project"}}' "$container" 2>/dev/null); then
    case "$owner" in
      piaf-p4) ;;
      "") sudo docker container rm -f "$container" ;;
      *) echo "$container belongs to Compose project $owner" >&2; exit 1 ;;
    esac
  fi
done
"${compose[@]}" up -d --wait

grafana_dir=/opt/piaf-grafana
dashboard_dir=$grafana_dir/provisioning/dashboard-files
sudo mkdir -p "$dashboard_dir"
sudo cp -a "$dashboard_dir" "$grafana_dir/dashboard-files-backup-$(date -u +%Y%m%dT%H%M%S%N)"
sudo install -m 0644 monitoring/grafana/provisioning/dashboard-files/*.json "$dashboard_dir/"
sudo rm -f "$dashboard_dir/piaf-api-service.json" "$dashboard_dir/piaf-p4-telemetry.json"
