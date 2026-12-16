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
- [Model Quality](http://127.0.0.1:3000/d/piaf-retraining-signal)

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
4. **Vérifier avant le dernier entraînement.** Les alertes et le simulateur lancent les précontrôles avec `check_only=true` : données, API, MLflow, export et inférence sur CPU. Un lancement manuel avec `check_only=false` autorise le dernier GPU ; un verrou persistant interdit un second entraînement. `resume_run` réutilise des poids déjà payés sans GPU. La comparaison décide ensuite de publier ou de conserver l’actif, avec les mêmes critères. Voir la [procédure de reprise du run #19](../infra/cloud/README.md#one-remaining-training-run).
5. **Vérifier.** Un client appelle `GET /models/latest`, charge le modèle, lance une prédiction et vérifie la version effectivement utilisée. Si le contrôle échoue, le job restaure le pointeur précédent. Les nouvelles prédictions alimentent ensuite la surveillance de la version utilisée.

Dans le scénario cible **sans app**, un client sur la VM joue le rôle du téléphone et envoie les deux séries de retours à l’API de test. À 5 désaccords sur 30, aucun run ne démarre. À 6 sur 30, l’alerte devient active et le webhook de test déclenche un seul run pour cette version lorsque les données sont admissibles. Le client final vérifie la version chargée depuis l’API de test.

### Déclencheurs et vérifications des trois parcours

Chaque case indique l’action qui démarre l’étape et le résultat qu’on vérifie. Ce tableau décrit la boucle cible.

| Étape | Local | Cloud avec app | Cloud sans app |
| --- | --- | --- | --- |
| Simuler ou collecter | Lancer le script de rejeu. Vérifier 30 prédictions et 30 retours acceptés par l’API par scénario. | Prendre une photo, puis corriger l’espèce dans l’app. Vérifier que l’API reçoit les deux événements liés. | Lancer le client sur la VM. Vérifier les retours de l’API de test pour les scénarios 5/30 et 6/30. |
| Détecter l’alerte | Démarrer l’exporteur et Prometheus avec Compose. Vérifier `piaf-feedback: UP`, puis `firing` pour la version à 6/30. | Prometheus lit automatiquement `/metrics`. Vérifier `firing` pour la version qui atteint 30 objets et 20 % de désaccords sur sept jours. | Prometheus de test lit `/metrics` sur la VM. Vérifier `firing` à 6/30 et l’absence d’alerte active à 5/30. |
| Déclencher un job | Le script lit `/api/v1/alerts`. Une alerte active déclenche une exécution locale par version. Vérifier l’identifiant de cette exécution. | Alertmanager appelle le webhook. Si les données sont admissibles, vérifier un seul run GitHub Actions par version, même si l’alerte est renvoyée. | Le webhook de test reçoit l’alerte de la VM. Vérifier zéro run à 5/30 et un seul run de test à 6/30 pour la même version. |
| Entraîner et valider | L’exécution lance `dvc repro`. Vérifier le candidat et son rapport de qualité, taille et latence. P4 examine le rapport et décide. | GitHub Actions lance DVC et compare automatiquement les mesures du candidat et de l’actif. Vérifier le rapport. | Le workflow de test lance DVC et compare automatiquement les mesures du candidat et de l’actif de test. Vérifier le rapport. |
| Publier | P4 lance la commande de publication après validation manuelle. Un refus garde la version active. | Un rapport valide déclenche la publication et la mise à jour du pointeur cloud. Vérifier la version annoncée. | Un rapport valide déclenche la publication et la mise à jour du pointeur de test. Vérifier la version annoncée par l’API de test. |
| Vérifier la version | Après publication, le client télécharge le modèle, prédit et contrôle la version utilisée. Une erreur fait échouer le test. | Après publication, le client télécharge le modèle, prédit et contrôle la version utilisée. Une erreur fait restaurer le pointeur précédent. | Le client sur la VM télécharge le modèle de test, prédit et contrôle la version utilisée. Une erreur fait restaurer le pointeur de test précédent. |

### Exécuter la validation manuelle de la publication de test

Avec la pile `piaf-review` démarrée, exécute les mêmes commandes en local ou sur la VM. Le rejeu écrit une demande `pending` dans `reviews.db`. Copie la version de la ligne `degraded` dans la commande d’approbation ou de refus.

```bash
python3 monitoring/alerts/verify_review.py --database reviews.db
python3 monitoring/alerts/review_release.py approve "$VERSION" --database reviews.db --candidate 0.0.0-test.2
curl -fsS 'http://127.0.0.1:18000/models/latest?app_version=0.3.0' | jq -r '.version'
```

Le déclencheur de la publication est la commande `approve` saisie par la personne qui valide. La sortie contient `review=approved` et `published_and_verified=0.0.0-test.2`. La requête renvoie `0.0.0-test.2`. Pour refuser une demande en attente, utilise `review_release.py reject "$VERSION" --database reviews.db`. La sortie indique `review=rejected` et `active=unchanged`.

Vérifié sur `piaf-platform` avec deux rejeux dégradés distincts. L’approbation a publié `0.0.0-test.2`. Après le refus suivant, `GET /models/latest` a encore renvoyé `0.0.0-test.2`.

Ce test utilise les fichiers factices déjà prévus par PIAF. Il vérifie le téléchargement, la taille et le SHA-256 (l’empreinte du contenu) et restaure le pointeur précédent si ce contrôle échoue. La prédiction sur un modèle entraîné appartient au parcours cible du tableau.

### Prouver l’itération 4 sur de nouvelles données

Le workflow automatique du simulateur remplace les photos de l’app dans son checkout de test par un lot de 30 photos d’entraînement existantes. Chaque nouvelle simulation crée de nouveaux identifiants et peut donc relancer l’entraînement sur les mêmes images. Ce parcours vérifie l’exécution, pas l’apprentissage de nouvelles photos mobiles ni le saut « pas de nouvelles données ».

Pour vérifier ces deux derniers points, utiliser la commande locale `model_iteration.py run` ci-dessous, sans déclencher le workflow automatique qui remplacerait le lot. Préparer avec P1 des photos consenties et des [corrections vérifiées](../modelling/data/README.md#from-a-correction-to-a-training-crop). `resolve_app_feedback.py` relie les corrections aux JPEG par les identifiants conservés à l’envoi, contrôle le fichier et retrouve l’oiseau dans la télémétrie. Chaque correction non résolue reste dans le rapport avec sa raison ; la vérification de l’espèce reste humaine.

Sur la même référence de test, rejouer une première fois avec le jeu déjà utilisé par l’actif, dont le lignage indique le nombre de crops de l’app utilisés (`n_train_app`). Le scénario 5/30 ne doit créer aucun run. Celui à 6/30 doit créer un run qui indique `skipped: no new training data`. Un ancien modèle avec des crops dans le verrou mais sans preuve de leur utilisation doit d’abord être réentraîné. Puis rejouer avec le lot revu, une nouvelle version de rejeu et `force=false`. Conserver le lien du run et vérifier dans ses artefacts :

- `run.json` identifie le rejeu et confirme `forced: false`. `input.lock` et `active-lineage.json` montrent des empreintes différentes pour `data/interim/app_crops`. `distillation.lock` reprend la nouvelle empreinte.
- `app-data.json` compte les crops revus. `student-training.json` indique combien de crops de l’app ont rejoint l’entraînement. `comparison.json` donne la décision et les mesures du candidat et de l’actif sur les mêmes entrées d’évaluation.
- `outcome.txt` et `api-after.json` confirment la publication et la version servie si le candidat passe. Si le candidat est refusé, garder le résultat et l’actif comme référence.

En production, les corrections viennent de l’app. La mémoire et la classe d’appareil (`device_class`) restent des limites de la télémétrie.

### Exécuter l’itération DVC et publier un vrai candidat

Le résumé GitHub **Result** affiche la décision, les conditions mesurées, la publication
et la version servie. Avant le GPU, le workflow de test vérifie la compatibilité de l’API,
le téléchargement des modèles actifs et leur inférence.
L’étape **Report model decision, publication and served version** affiche aussi ce rapport
dans les logs. L’artefact léger `model-decision-<run>-<tentative>` contient `decision.html`,
à ouvrir après téléchargement ; `model-evidence-…` conserve les preuves complètes.

Le [script d’itération](alerts/model_iteration.py) vérifie avant la distillation que la référence utilise les mêmes entrées d’évaluation que le checkout DVC. Le rapport exige un macro-F1 au moins égal et une erreur de comptage au plus égale à celle de la référence. Le détecteur et le classifieur doivent totaliser au plus 20 Mo (20 000 000 octets). La latence du candidat (médiane de 10 inférences LiteRT, pire de 3 mesures sur la photo de contrôle) doit rester sous 2 secondes. Celle de l’actif figure dans le rapport à titre indicatif.

**Local.** Une fois le rejeu dégradé reçu, lance la commande suivante depuis `modelling/` avec l’environnement `uv` et le cache DVC prêts. Donne le dossier du modèle actif avec son `benchmark.json` et une photo de contrôle. Pour une version active issue du même export, la commande `benchmark "$ACTIVE"` produit ce fichier après avoir vérifié que les fichiers exportés correspondent à la version active.

```bash
uv run --no-sync python ../monitoring/alerts/model_iteration.py run \
  "$VERSION" "$CANDIDATE" "$API_BASE_URL" "$REVIEWS_DB" "$OUTPUT" "$ACTIVE" "$PHOTO"
```

Le script interroge Prometheus et réserve une seule itération par version signalée. `iteration=started` annonce le lancement DVC. Une alerte inactive donne `iteration=not_triggered`. Vérifie `$OUTPUT/comparison.json`. **La décision de P4 est de lancer ou de ne pas lancer la commande suivante.** L’API locale sert les fichiers via son URL de vérification. Le manifeste conserve l’URL HTTPS de distribution attendue par le contrat.

Le fichier `$OUTPUT/distillation.json` prouve que DVC a terminé l’entraînement et écrit de nouveaux poids, même si l’export échoue ensuite. Pour vérifier que DVC a aussi produit un candidat distribuable, cherche `iteration=trained` et ouvre `$OUTPUT/training.json`. Il relie la version signalée au modèle candidat, au run MLflow et au SHA-256 des poids entraînés. Le dossier `$OUTPUT/$CANDIDATE` contient les deux modèles LiteRT, le manifeste et la provenance DVC. Sur GitHub Actions, télécharge l’artefact `model-evidence-…` du run pour retrouver ces fichiers et le rapport de comparaison, même si le rapport refuse la publication. Après une interruption, la même version signalée peut être relancée dans un nouveau dossier de sortie. Une comparaison terminée compte comme une itération, même si elle refuse le candidat.

**Essai réel sur la VM sans app.** À 5/30, le script a affiché `iteration=not_triggered`. À 6/30, il a lancé `distill_student` sur les données verrouillées par DVC. Le run MLflow `4b56323ae3e34c6fa511f0f3c53ebd2a` a produit un `model.pt` de 13 756 243 octets. L’export a été repris à partir de cette empreinte après correction des étapes DVC et MLflow. Il a produit le candidat `0.0.0-p4-short-proof`, avec un nouveau `classifier.tflite` de 6 939 472 octets, le détecteur existant et le manifeste. Le rapport a refusé la publication, avec un macro-F1 de 0,1200 contre 0,7658 pour la référence. L’API de test servait toujours `0.0.0-test.2`. L’essai utilisait une seule époque dans un checkout temporaire. La configuration de la PR reste à quinze époques.

```bash
uv run --no-sync python ../monitoring/alerts/model_iteration.py publish \
  "$OUTPUT/$CANDIDATE" "$OUTPUT/comparison.json" "$API_BASE_URL" "$API_CONTAINER" "$PHOTO" \
  --verify-api http://127.0.0.1:18000
```

La sortie `model_version=<candidat> inference_ms=<durée>` confirme que les vrais fichiers ont été téléchargés et exécutés avec LiteRT. La publication compare la version active au rapport avant de basculer. En cas d’échec du contrôle, la version précédente est restaurée.

**Cloud sans app et cloud avec app.** L’overlay [de notification](docker-compose.alert-dispatch.yml) branche Prometheus sur Alertmanager puis sur le webhook. Le webhook lit son secret et son jeton GitHub depuis des fichiers. Le secret partagé doit être lisible par l’utilisateur 65534 d’Alertmanager. Le jeton GitHub doit pouvoir déclencher le workflow [PIAF model iteration](../.github/workflows/model-iteration.yml) dans le dépôt. Le workflow ignore les versions déjà prises en charge et publie après un rapport valide.

GitHub enregistre `.github/workflows/model-iteration.yml` quand le fichier arrive sur la branche par défaut. Le flux de livraison passe par `develop`, puis par une release vers `main`. Une fois le workflow enregistré, la ref de dispatch détermine le code exécuté. Le workflow n’accepte que `develop` et `main` ; l’exemple déclenche `develop` avec `target=test`.

Démarre le projet de test sur l’hôte du runner. L’overlay `model-test` partage le dossier des releases entre le runner et l’API et désactive les paquets factices. `PIAF_ALERT_TOKEN_FILE` et `PIAF_GITHUB_TOKEN_FILE` contiennent les chemins absolus des fichiers de secrets. Le jeton du webhook a besoin de `Actions: write`.

```bash
export PIAF_DISPATCH_TARGET=test PIAF_DISPATCH_REF=develop
export PIAF_REVIEW_API_PORT=28000 PIAF_REVIEW_PROMETHEUS_PORT=39090 PIAF_REVIEW_SIMULATOR_PORT=38501
export PIAF_RELEASES_DIR=/srv/piaf-model-test/releases
sudo install -d -o 10001 -g 10001 -m 0755 "$PIAF_RELEASES_DIR"
compose=(docker compose -p piaf-model-test
  -f monitoring/docker-compose.local.yml -f monitoring/docker-compose.review.yml
  -f monitoring/docker-compose.model-test.yml -f monitoring/docker-compose.alert-dispatch.yml)
"${compose[@]}" up -d --build --wait api feedback-exporter prometheus alertmanager dispatch-webhook simulator
```

Fusionne d’abord la PR 14 après un `dvc repro` complet et la publication des artefacts DVC de la release `0.2.0`. Mets la branche P4 à jour avec ce verrou DVC. Pour le premier rejeu, installe la référence `0.2.0` dans l’API de test depuis ces exports, avec `PIAF_API_URL` réglée sur l’URL HTTPS de test et `PIAF_SMOKE_IMAGE` sur une photo de contrôle. Actions numérote ensuite chaque candidat avec le patch libre suivant la référence (`0.3.1` → `0.3.2`). Une version déjà présente dans le bucket, par exemple une publication annulée, est sautée.

```bash
baseline=$(mktemp -d)
version=0.2.0
(
  cd modelling
  uv sync --frozen --extra "${PIAF_TORCH_EXTRA:-cpu}"
  uv run --no-sync dvc pull
  uv run --no-sync python src/scripts/build_release.py --version "$version" --base-url "$PIAF_API_URL" --output "$baseline"
  uv run --no-sync python ../monitoring/alerts/model_iteration.py benchmark "$baseline/$version"
)
container=$("${compose[@]}" ps -q api)
stage=$(docker exec "$container" mktemp -d /app/data/.p4-baseline.XXXXXX)
docker cp "$baseline/$version/." "$container:$stage"
docker exec "$container" /app/pigeon-api/.venv/bin/python -m pigeon_api.release_admin \
  --root /app/data/releases --source "$stage" --version "$version" --base-url "$PIAF_API_URL"
docker exec "$container" rm -r -- "$stage"
(cd modelling && uv run --no-sync python ../monitoring/alerts/model_iteration.py \
  verify http://127.0.0.1:28000 "$version" "$PIAF_SMOKE_IMAGE")
```

Ouvre un tunnel avec `gcloud compute ssh piaf-platform --project=piaf-hesso-machledata --zone=europe-west6-a --ssh-flag="-L 38501:127.0.0.1:38501"`. Dans le [simulateur de test](http://127.0.0.1:38501/), clique sur **Rejouer les retours P4**. Le résultat affiche les versions créées et l’état de l’alerte pour les deux scénarios. Pour exécuter le même rejeu en terminal sur la VM, utilise `python3 monitoring/alerts/verify_review.py --api-url http://127.0.0.1:28000 --prometheus-url http://127.0.0.1:39090`.

Pour suivre Actions depuis le simulateur sur un dépôt privé, fournis au serveur Streamlit `PIAF_REVIEW_GITHUB_TOKEN` avec le droit de lire Actions sur ce dépôt. Le bouton **Simuler un réentraînement** exige aussi le droit de déclencher un workflow (`Actions: write` pour un jeton finement limité). Le serveur peut aussi lire ce jeton depuis un fichier monté avec `PIAF_REVIEW_GITHUB_TOKEN_FILE`. La carte du scénario à 6/30 actualise l’état du run et affiche l’artefact de la tentative lorsqu’il est disponible.

Pour vérifier le déclenchement côté webhook, lis sa base d’envois après la notification Alertmanager. Tu dois retrouver une ligne `test` pour la version `degraded` et aucune pour la version `normal` imprimées par le rejeu.

```bash
"${compose[@]}" exec -T dispatch-webhook python -c \
  'import sqlite3; print(sqlite3.connect("/data/dispatches.db").execute("SELECT target, version FROM dispatches").fetchall())'
```

Ce trajet a été vérifié sur la VM jusqu’au webhook avec une réponse GitHub simulée. L’alerte à 6/30 a produit un seul envoi et le scénario à 5/30 n’en a produit aucun.

Pour le cloud avec app, le projet monitoring utilise [l’overlay de l’exporteur cloud](../infra/docker/compose.feedback-exporter.yaml) et le même overlay de notification, avec `PIAF_DISPATCH_TARGET=cloud` et `PIAF_MONITORING_DIR=../../monitoring`. La publication écrit le pointeur GCS que le [service de synchronisation](../infra/cloud/sync-release.sh) applique à l’API. Si l’inférence de contrôle échoue, le workflow restaure l’ancien pointeur.

Le runner Linux porte le label `piaf-model` et a accès à DVC, à MLflow et au stockage de l’environnement concerné. Configure séparément les environnements GitHub `test` et `cloud` avec `PIAF_API_URL` (HTTPS des manifestes), `PIAF_RELEASES_DIR` (dossier du pointeur actif), `PIAF_ITERATION_STATE_DIR` (base persistante propre à l’environnement) et `PIAF_SMOKE_IMAGE` (chemin absolu de l’image de contrôle). En test, renseigne aussi `PIAF_API_CONTAINER=piaf-model-test-api-1` et `PIAF_VERIFY_API_URL=http://127.0.0.1:28000`. En cloud, renseigne `PIAF_RELEASE_BUCKET`. Si la version active n’a pas encore de `benchmark.json`, le runner le calcule sur une copie après avoir vérifié que ses fichiers correspondent exactement aux exports évalués du checkout. Le rapport est accessible dans les artefacts du run GitHub Actions. Une relance pour une version déjà comparée se termine sans nouvelle comparaison ni publication. Pour rejouer la boucle complète, le simulateur génère de nouvelles versions.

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
- **Run a model iteration.** The firing alert triggers a CPU preflight per flagged version. With one GPU run left, training requires a manual dispatch with `check_only=false`; `resume_run` reuses a paid checkpoint. The comparison uses the same fixed evaluation inputs and runtime for both releases. P4 decides whether to publish locally. In the cloud, a passing comparison triggers publication.

**Success criteria.** Normal feedback opens no review. Degraded feedback requests one iteration, even if the check runs again. The run produces the candidate and comparison. A failed evaluation keeps the active model. The post-publication check identifies the version actually downloaded and restores the previous version if inference fails.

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
