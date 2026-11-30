# P4 — monitoring sur Google Cloud

État au 25 novembre 2026 : la VM `piaf-platform` héberge l'API P3, Prometheus et Grafana. Les derniers commits P4 ajoutent quatre dashboards (usage du modèle, performance de l'inférence, qualité des prédictions, santé et ingestion de l'API) ainsi qu'un simulateur de métriques. Le simulateur crée des données de démonstration dans Prometheus ; elles ne représentent pas du trafic réel.

## Liens utiles

- Ouvrir Grafana sur `https://<GRAFANA_DOMAIN>/` et vérifier l’API sur `https://<GRAFANA_DOMAIN>/api/health`. Lire [la configuration de l’hôte](../infra/cloud/README.md#p4-monitoring-deployment).
- [VM de la plateforme](https://console.cloud.google.com/compute/instances?project=piaf-hesso-machledata)
- [Dernier commit des dashboards P4](https://github.com/swaiku/piaf/commit/91fb289)
- [GitHub Actions](https://github.com/swaiku/piaf/actions)
- [Dashboards et métriques dans le dépôt](dashboard-metrics.md)

Le simulateur est accessible uniquement via un tunnel SSH depuis son ordinateur :

```powershell
gcloud compute ssh piaf-platform --project=piaf-hesso-machledata --zone=europe-west6-a --ssh-flag="-L 8501:127.0.0.1:8501"
```

Puis ouvrir <http://127.0.0.1:8501/>. Le bouton du simulateur ouvre le dashboard Grafana de la simulation sélectionnée.

Le [guide de déploiement](../infra/cloud/README.md#p4-monitoring-deployment) décrit la mise à jour de l’API, des dashboards, de Prometheus et du simulateur à partir d’un checkout Git sur la VM.

La VM doit être en marche. Son IP publique est éphémère et peut changer après un arrêt/redémarrage ; dans ce cas, mettre à jour `GRAFANA_DOMAIN` dans le fichier `.env` de Grafana et relancer le déploiement. Les métriques historiques simulées sont conservées au maximum 14 jours ou 1 Go dans Prometheus. Les séries d'ingestion restent vides tant que l'API ne reçoit pas les événements correspondants.
