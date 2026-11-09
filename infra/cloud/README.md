# Grafana shutdown

- Date: 2026-11-09.
- Project: `piaf-hesso-machledata`.
- Existing VM `piaf-platform` (`europe-west6-a`) stopped: `TERMINATED`.
- Static IP reservation `piaf-grafana-ip` deleted; previous public URL is no longer valid.
- Firewall rule and VM tag `piaf-grafana-web` removed.
- Local cloud deployment and HTTPS proxy configuration removed.
- Certificates were free; no paid certificate subscription was created.
- Grafana and Caddy data remain on the stopped VM's existing boot disk.
- Existing disks remain billable. No VM or disk was created for Grafana.
- Existing VM's original network configuration retained.
- Grafana and Caddy containers explicitly stopped; restart policy changed to `no`.
- Public endpoint checked after shutdown: connection timeout, no HTTP response.
- Starting the VM again resumes compute costs and may restart other existing services.
- Local Grafana remains available through `monitoring/docker-compose.yml`.
