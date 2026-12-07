# Local monitoring

État du déploiement cloud et liens : [CLOUD.md](CLOUD.md).

## Start Grafana, Prometheus and the simulator

The local stack builds the API from this checkout. Set `PIAF_API_WORKTREE` to use another compatible API checkout.

Run this command from the repository root:

```powershell
docker compose -f monitoring/docker-compose.local.yml up -d --build --wait
```

**Verify** — the command exits with code `0`. [API health](http://127.0.0.1:8000/health) responds with HTTP `200`, and the simulator opens at the address below.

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

**Expected output** — one line in the form `<photos> photos | <start> / <end> | history-<id>`. The photo count is positive. Use the printed instance ID in the Prometheus query below.

The model dashboards open on `piaf-simulator` while the mobile app is unavailable. The **Source** selector also offers `piaf-api` to view accepted telemetry.

## Vérifier le simulateur dans le cloud

Depuis ton ordinateur, ouvre un tunnel vers la VM en marche. Garde ce terminal ouvert pendant le test.

```powershell
gcloud compute ssh piaf-platform --project=piaf-hesso-machledata --zone=europe-west6-a --ssh-flag="-L 18501:127.0.0.1:8501" --ssh-flag="-L 19090:127.0.0.1:9090"
```

**À vérifier** — la commande ouvre un terminal SSH sur la VM. Le [simulateur](http://127.0.0.1:18501/) et [Prometheus](http://127.0.0.1:19090/graph) s’ouvrent dans ton navigateur tant que le tunnel est actif.

1. Ouvre [le simulateur cloud](http://127.0.0.1:18501/). Garde les réglages par défaut et clique sur **Simuler dans Prometheus**. Le message vert indique le nombre de photos simulées sur 24 heures.
2. Clique sur **Voir cette simulation dans Grafana**. Vérifie la source `piaf-simulator`, l’instance `history-…` et des données dans les dashboards d’usage, de latence et de qualité des prédictions.
3. Dans [Prometheus sur la VM](http://127.0.0.1:19090/graph), exécute la requête ci-dessous en remplaçant `history-…` par l’instance affichée dans Grafana. Le résultat doit être une valeur positive pour ce run. Le même contrôle fonctionne en [local](http://127.0.0.1:9090/graph).

```promql
sum(piaf_model_inference_duration_seconds_count{job="piaf-simulator",instance="history-…"})
```

**Résultat attendu** — une seule valeur numérique strictement positive. Si Prometheus affiche un résultat vide, vérifie l’identifiant du run et utilise la vue **Table** juste après la simulation.

Ce test vérifie le trajet simulateur → Prometheus → Grafana. Pour rejouer des corrections via l’API et créer une demande de revue, suis la procédure suivante.

## Vérifier le trajet de l’API à la demande de revue

Le client de test envoie 30 prédictions à `POST /telemetry` puis 30 corrections liées à `POST /feedback`. L’exporteur lit les événements dans SQLite. Prometheus collecte les compteurs toutes les 15 secondes et évalue la règle toutes les 5 secondes. Le client vérifie l’état de `PiafModelFeedbackReview` via `/api/v1/alerts`. Quand la règle recommande une revue et que l’alerte est active, il enregistre une demande avec la version, la fenêtre de sept jours, le volume et le taux de désaccord. Une clé unique dans SQLite empêche une deuxième demande pour la même version.

### Local

Depuis la racine du dépôt, avec Python 3.12 et Docker Compose 2.24.4 ou plus récent, démarre le projet de test `piaf-review`. L’API et Prometheus écoutent sur les ports locaux 18000 et 19090. Le projet utilise son propre volume d’événements.

```powershell
docker compose -p piaf-review -f monitoring/docker-compose.local.yml -f monitoring/docker-compose.review.yml up -d --build --wait api feedback-exporter prometheus
python monitoring/alerts/verify_review.py
```

### Cloud sans application

Ouvre une session sur la VM PIAF. Le tunnel rend le Prometheus de test accessible depuis ton navigateur.

```powershell
gcloud compute ssh piaf-platform --project=piaf-hesso-machledata --zone=europe-west6-a --ssh-flag="-L 29090:127.0.0.1:19090"
```

**Préparer.** Sur la VM, depuis un checkout qui contient cette PR, lance la commande suivante. Elle démarre l’API de test, l’exporteur qui lit sa base SQLite et le Prometheus qui charge la règle `PiafModelFeedbackReview`.

```bash
docker compose -p piaf-review -f monitoring/docker-compose.local.yml -f monitoring/docker-compose.review.yml up -d --build --wait api feedback-exporter prometheus
docker compose -p piaf-review -f monitoring/docker-compose.local.yml -f monitoring/docker-compose.review.yml ps
```

Les trois services doivent être démarrés. Dans [Prometheus → Targets](http://127.0.0.1:29090/targets), vérifie que `piaf-feedback` est `UP`. Cela confirme que Prometheus arrive à lire le point d’accès `/metrics` de l’exporteur.

**Déclencher.** Toujours sur la VM, lance le client de test. Il joue le rôle du téléphone. Dans chaque scénario, il envoie 30 prédictions puis 30 retours associés à l’API, qui les stocke dans SQLite. Le sixième désaccord du scénario dégradé atteint le seuil de 20 % pour cette version.

```bash
python3 monitoring/alerts/verify_review.py
```

**Vérifier.** Attends `PASS`. Dans [Prometheus → Alerts](http://127.0.0.1:29090/alerts), ouvre `PiafModelFeedbackReview` et retrouve la `model_version` imprimée sur la ligne `degraded`. Elle doit être `firing`. La version de la ligne `normal` ne doit pas apparaître parmi les alertes actives. Dans le terminal, `review=created repeat=already_exists` confirme qu’une deuxième vérification ne crée pas de doublon.

Le rejeu a passé ces contrôles via l’API de Prometheus sur `piaf-platform` avec Python 3.11 et Docker Compose 5.6.1.

### Fonctionnement cible dans le cloud avec l’application

1. **Collecter.** Le téléphone analyse une photo et envoie la prédiction à `POST /telemetry`. Quand l’utilisateur corrige une espèce, l’appli envoie le retour associé à `POST /feedback`. L’API enregistre les deux événements dans SQLite.
2. **Déclencher.** L’exporteur rapproche les prédictions et les retours par version et expose les compteurs sur `/metrics`. Prometheus active `PiafModelFeedbackReview` dès qu’une version cumule au moins 30 objets rapprochés et 20 % de désaccords sur sept jours. Dans Prometheus, la version concernée apparaît avec l’état `firing`.
3. **Lancer le job.** Alertmanager transmet l’alerte au webhook, le point d’entrée qui reçoit la notification. Le webhook vérifie que les données sont admissibles, puis appelle `workflow_dispatch` pour démarrer un seul run GitHub Actions pour cette version. L’identifiant du run permet de vérifier le déclenchement.
4. **Entraîner et valider manuellement.** Le run entraîne un candidat avec DVC et produit un rapport de comparaison sur la qualité, la taille et la latence. Une personne examine ce rapport puis approuve ou refuse la publication. **L’approbation manuelle déclenche la publication** du manifeste et des fichiers. Un refus garde la version active.
5. **Vérifier.** Un client appelle `GET /models/latest`, charge le modèle, lance une prédiction et vérifie la version effectivement utilisée. Si le contrôle échoue, le job restaure le pointeur précédent. Les nouvelles prédictions alimentent ensuite la surveillance de la version utilisée.

Dans le scénario cible **sans app**, un client sur la VM joue le rôle du téléphone et envoie les deux séries de retours à l’API de test. À 5 désaccords sur 30, aucun run ne démarre. À 6 sur 30, l’alerte devient active et le webhook de test déclenche un seul run pour cette version lorsque les données sont admissibles. Le client final vérifie la version chargée depuis l’API de test.

### Déclencheurs et vérifications des trois parcours

Chaque case indique l’action qui démarre l’étape et le résultat qu’on vérifie. Ce tableau décrit la boucle cible.

| Étape | Local | Cloud avec app | Cloud sans app |
| --- | --- | --- | --- |
| Simuler ou collecter | Lancer le script de rejeu. Vérifier 30 prédictions et 30 retours acceptés par l’API par scénario. | Prendre une photo, puis corriger l’espèce dans l’app. Vérifier que l’API reçoit les deux événements liés. | Lancer le client sur la VM. Vérifier les retours de l’API de test pour les scénarios 5/30 et 6/30. |
| Détecter l’alerte | Démarrer l’exporteur et Prometheus avec Compose. Vérifier `piaf-feedback: UP`, puis `firing` pour la version à 6/30. | Prometheus lit automatiquement `/metrics`. Vérifier `firing` pour la version qui atteint 30 objets et 20 % de désaccords sur sept jours. | Prometheus de test lit `/metrics` sur la VM. Vérifier `firing` à 6/30 et l’absence d’alerte active à 5/30. |
| Déclencher un job | Le script lit `/api/v1/alerts`. Une alerte active déclenche une exécution locale par version. Vérifier l’identifiant de cette exécution. | Alertmanager appelle le webhook. Si les données sont admissibles, vérifier un seul run GitHub Actions par version, même si l’alerte est renvoyée. | Le webhook de test reçoit l’alerte de la VM. Vérifier zéro run à 5/30 et un seul run de test à 6/30 pour la même version. |
| Entraîner et valider | L’exécution lance `dvc repro`. Vérifier le candidat et son rapport de qualité, taille et latence. Une personne examine le rapport et décide. | GitHub Actions lance DVC. Le relecteur vérifie le rapport sur le jeu fixe et enregistre sa décision. | Le workflow de test lance DVC. Le relecteur vérifie le rapport du candidat de test et enregistre sa décision. |
| Publier | Une approbation manuelle publie le manifeste et les fichiers dans l’API locale. Un refus garde la version active. Vérifier la version annoncée par l’API. | Une approbation manuelle déclenche la sauvegarde du pointeur actif et la publication. Un refus garde le pointeur actif. Vérifier la version annoncée. | Une approbation manuelle publie le manifeste et les fichiers dans l’API de test. Un refus garde la version active. Vérifier la version annoncée par l’API de test. |
| Vérifier la version | Après publication, le client télécharge le modèle, prédit et contrôle la version utilisée. Une erreur fait échouer le test. | Après publication, le client télécharge le modèle, prédit et contrôle la version utilisée. Une erreur fait restaurer le pointeur précédent. | Le client sur la VM télécharge le modèle de test, prédit et contrôle la version utilisée. Une erreur fait restaurer le pointeur de test précédent. |

### Exécuter la validation manuelle de la publication de test

Avec la pile `piaf-review` démarrée, exécute les mêmes commandes en local ou sur la VM. Le rejeu écrit une demande `pending` dans `reviews.db`. Copie la version de la ligne `degraded` dans la commande d’approbation ou de refus.

```bash
python3 monitoring/alerts/verify_review.py --database reviews.db
python3 monitoring/alerts/review_release.py approve "$VERSION" --database reviews.db --candidate 0.0.0-test.2
curl -fsS 'http://127.0.0.1:18000/models/latest?app_version=0.3.0' | jq -r '.version'
```

Le déclencheur de la publication est la commande `approve` saisie par la personne qui valide. La sortie contient `review=approved` et `published_and_verified=0.0.0-test.2`. La requête renvoie `0.0.0-test.2`. Pour refuser une demande en attente, utilise `review_release.py reject "$VERSION" --database reviews.db`. La sortie indique `review=rejected` et `active=unchanged`.

Ce test utilise les fichiers factices déjà prévus par PIAF. Il vérifie le téléchargement, la taille et le SHA-256 (l’empreinte du contenu) et restaure le pointeur précédent si ce contrôle échoue. La prédiction sur un modèle entraîné appartient au parcours cible du tableau.

### Sortie attendue en local et sur la VM

Les identifiants de version changent à chaque rejeu. La commande sort avec le code `0` et affiche `PASS` après avoir vérifié les deux scénarios.

```text
normal | model_version=0.0.0-review-normal-<id>
telemetry: 30 accepted
feedback: 30 accepted
disagreements=5/30 alert=inactive review=none repeat=none
degraded | model_version=0.0.0-review-degraded-<id>
telemetry: 30 accepted
feedback: 30 accepted
disagreements=6/30 alert=firing review=created repeat=already_exists
PASS
```

Le rejeu utilise une base de revue temporaire. Pour enregistrer une demande dans un fichier que tu peux consulter ensuite, lance [review_request.py](alerts/review_request.py) avec la version figurant sur l’alerte active et un chemin de base persistant.

```bash
python3 monitoring/alerts/review_request.py "$VERSION" --prometheus-url http://127.0.0.1:19090 --database reviews.db
sqlite3 reviews.db 'SELECT model_version, status, evidence FROM reviews;'
```

Renseigne `VERSION` avec la version affichée par le rejeu dégradé. Une demande créée apparaît avec le statut `pending`. Le champ `evidence` contient les mesures qui ont motivé la revue. La suite de la boucle du schéma passe par la validation humaine, le lancement du job DVC, la publication et la vérification de la version chargée.

## Matched user corrections indicate when a deployed pigeon classifier needs review

PIAF uses distillation to improve quality, size, and speed on phones. The course asks us to demonstrate progress across model iterations with a working end-to-end prototype.

- **Before: check that monitoring works.** A simulated run sent usage, latency, and prediction metrics to Prometheus. The deployed Grafana dashboards displayed them.
- **Now: evaluate the signal automatically.** Local Prometheus evaluates the [versioned rule](alerts/feedback.rules.yml) every five seconds so the demo responds quickly. It recommends a review at **20% disagreement** with **at least 30 matched objects in 7 days**. Only live feedback can fire `PiafModelFeedbackReview`. The cloud deployment cadence is still to be decided.
- **Next: automate one model iteration.** Route the alert to one review per flagged version. A reviewer validates the corrections and approves the run. Approval starts the existing DVC distillation and evaluation stages on `develop`. The workflow publishes a versioned candidate and compares it with the active model using the same fixed test set and phone.

**Success criteria.** Normal feedback opens no review. Degraded feedback opens one review, even if the check runs again. Approval starts one run and produces the candidate and comparison. The workflow promotes the candidate only when it meets the release criteria defined in advance. A failed evaluation keeps the active model. If promoted, the next monitoring run identifies the new version.

**Where the rule lives.** [Compose](docker-compose.local.yml) loads the Prometheus rules. The [Python command](alerts/retraining_signal.py) displays their result. Grafana displays metrics. P4 and P3 handle the review. The test above polls Prometheus and records the pending review.

### Minimum local demonstration: verify the review signal

With Docker running, paste one of these blocks from the repository root. They recreate the local Prometheus container so it loads the rule from this checkout, including when an older P4 demo is already running. This simulation exercises the decision rule with metrics sent directly to Prometheus.

```bash
compose=monitoring/docker-compose.local.yml
docker compose -f "$compose" up -d --wait --force-recreate prometheus &&
docker compose -f "$compose" build simulator &&
for scenario in normal degraded; do
    run=$(docker compose -f "$compose" run --rm -T --no-deps simulator \
        python monitoring/simulator/history.py --quality "$scenario") &&
    python3 monitoring/alerts/retraining_signal.py 0.0.0-sim.1 --simulation "$run" ||
    { echo "Failed: $scenario" >&2; break; }
done
```

On Windows, the same in PowerShell:

```powershell
$compose = 'monitoring/docker-compose.local.yml'
docker compose -f $compose up -d --wait --force-recreate prometheus
if ($LASTEXITCODE) { throw 'Prometheus did not start. Check Docker Desktop with docker info.' }
docker compose -f $compose build simulator
if ($LASTEXITCODE) { throw 'Simulator build failed.' }

foreach ($scenario in 'normal', 'degraded') {
    $run = docker compose -f $compose run --rm -T --no-deps simulator python monitoring/simulator/history.py --quality $scenario
    if ($LASTEXITCODE -or !$run) { throw "Simulation failed: $scenario" }
    python monitoring/alerts/retraining_signal.py 0.0.0-sim.1 --simulation $run
    if ($LASTEXITCODE) { throw "Evaluation failed: $scenario" }
}
```

**Expected output for both command blocks** — the `quality-…` IDs change each time.

```text
Model 0.0.0-sim.1 | last 7 days | simulation quality-<normal-id>
Matched objects: 40
Disagreements: 4/40 (10.0%)
Decision: no review needed
Model 0.0.0-sim.1 | last 7 days | simulation quality-<degraded-id>
Matched objects: 40
Disagreements: 12/40 (30.0%)
Decision: review recommended
```

Prometheus returns decision `0` for the normal run and `1` for the degraded run.

Inspect the [`piaf:feedback_review_decision` series in Prometheus](http://127.0.0.1:9090/graph?g0.expr=piaf%3Afeedback_review_decision) and compare the two `quality-*` instances. In [Prometheus Alerts](http://127.0.0.1:9090/alerts), verify that neither simulation fires `PiafModelFeedbackReview`. Run `python -m unittest discover -s monitoring/alerts` to test the exporter's SQL and how the CLI reads rule results. Test the thresholds of the rules themselves with promtool:

```bash
docker run --rm -v "$PWD/monitoring/alerts:/w:ro" -w /w --entrypoint promtool prom/prometheus:v3.13.5 test rules feedback.rules.test.yml
```

**Expected output** — the Python test suite ends with `OK`, and `promtool` prints `SUCCESS`. Both commands exit with code `0`.

### Live feedback

The local exporter opens the P3 database in read-only mode. Its directory mount allows SQLite to create WAL sidecar files. Run `python monitoring/alerts/retraining_signal.py 1.2.0` with the model version to check the counts in Prometheus. The exporter still needs to be deployed to the cloud VM.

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
