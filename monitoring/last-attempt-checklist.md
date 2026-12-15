# Contrôle avant le dernier essai — 16 décembre 2026

Une case cochée signifie « vérifié par les preuves indiquées », pas « garanti pour tout futur run ».
Aucun nouvel entraînement GPU n’a été déclenché pour ces contrôles.

## Déploiement et stockage : contrôles réels sur la VM

- [x] API `piaf-api` en bonne santé.
- [x] Simulateur en bonne santé.
- [x] Service du runner Actions actif.
- [x] MLflow répond sur son endpoint de santé.
- [x] `/srv/piaf` est bien un disque monté, pas un dossier de secours vide.
- [x] Environ 13 Go libres sur ce disque au contrôle.
- [x] Environ 4 Go de mémoire disponibles au contrôle.
- [x] Facturation du projet activée ; cela ne donne pas le solde de crédit.
- [x] Quota régional L4 : limite 1, usage 0 au contrôle.
- [x] Aucune VM `piaf-trainer-*` restante au contrôle.
- [x] Webhook utilisé par Prometheus configuré sur `develop`, cible `test`.
- [x] Prometheus ne pointe que sur l’Alertmanager de test attendu.
- [x] Le jeton du simulateur peut lire les journaux et les artefacts GitHub.

## Données, entraînement et export : preuves du run 49624655205

- [x] 30 télémétries acceptées et 30 retours acceptés.
- [x] 6 corrections sur 30 déclenchent l’alerte attendue.
- [x] Le lot préparé contient 30 photos réelles du jeu d’entraînement.
- [x] Installation du vrai lot rejouée localement : empreintes et corrections validées.
- [x] Exclusion des photos de validation/test et des doublons exacts couverte par les tests.
- [x] Entraînement GPU réellement terminé, 15 époques.
- [x] 30 exemples de l’app réellement utilisés, attestés par le rapport d’entraînement.
- [x] Checkpoint enregistré ; son SHA-256 correspond à la preuve d’entraînement.
- [x] Checkpoint et verrou DVC envoyés au stockage distant lors du run.
- [x] Export float16 choisi pour la distribution, avec contrôle de parité réussi.
- [x] L’échec de parité int8 ne concerne pas le format distribué.
- [x] Comparaison sur les mêmes entrées d’évaluation que l’actif.
- [x] Macro-F1 : 0,8168 contre 0,8166 lors de ce run.
- [x] Erreur de comptage : 0,1042 pour les deux modèles.
- [x] Taille combinée : 12 066 256 octets, sous 20 Mo.
- [x] Latence LiteRT runner : environ 126 ms, sous 2 000 ms.
- [x] Candidat 0.3.2 accepté par les cinq contrôles.

## Publication : correction et tests réels sans GPU

- [x] Ancienne image API incompatible remplacée par l’image du commit `a483149`.
- [x] `release_admin` reconnaît `--expected-active` et `--restore`.
- [x] Reprise de publication du candidat 0.3.2 réussie sans réentraînement.
- [x] Téléchargement et inférence du modèle publié vérifiés.
- [x] API publique de simulation : 0.3.2 après cette reprise.
- [x] API normale conservée sur 0.3.1-p4.48567667922.1.
- [x] Publication avec contrôle de fichiers testée dans une racine temporaire isolée.
- [x] Publication avec mauvaise version active refusée dans ce test réel.
- [x] Restauration testée dans cette racine temporaire.
- [x] Restauration avec mauvaise version active refusée.
- [x] Pointeurs réels inchangés par ces tests isolés.
- [x] Contrôle avant GPU réel réussi : référence DVC, droits d’écriture, téléchargement et inférence.

## Affichage dans le même historique

- [x] Historique conservé : 14 entrées de retours et 2 d’activité lors du contrôle.
- [x] Pas de nouvelle base, de remise à zéro ou de nouveaux retours pour tester l’affichage.
- [x] Entraînement confirmé indépendamment d’une publication échouée.
- [x] Décision accepté/refusé affichée séparément de la publication.
- [x] Version observée à la fin de la tentative clairement identifiée.
- [x] Ancien run rouge conservé comme tel ; reprise manuelle non transformée en faux succès Actions.
- [x] Comparaison chiffrée repliée par défaut.
- [x] Liens des étapes en échec et courts extraits accessibles sur demande.
- [x] Vérification de l’identité du run, de sa tentative et de la version signalée.
- [x] Preuve absente, expirée ou invalide : pas de résultat inventé.

## Garde-fous supplémentaires implémentés dans la branche

Ces cases décrivent le code testé. Les changements Actions ne sont actifs qu’après intégration
dans `develop`, ref réellement exécutée par le webhook. Aucune fusion n’a été effectuée.

- [x] Ancienne API détectée avant l’entraînement GPU.
- [x] Mauvaise référence active détectée avant GPU.
- [x] Droits d’écriture et vraie inférence contrôlés avant GPU.
- [x] Mode `preflight_only=true` : préparation complète sans entraînement GPU.
- [x] Ce mode est limité à `target=test` et son titre ne se confond pas avec un vrai entraînement.
- [x] Nouveau lancement refusé depuis le simulateur si une itération est visible en attente/en cours, même planifiée.
- [x] Erreur de création autre que capacité : pas de deuxième création aveugle de GPU.
- [x] VM déjà créée malgré une réponse en erreur : réutilisation de cette VM.
- [x] Manque de capacité confirmé : seule situation autorisant l’autre zone.
- [x] Nettoyage prévu dans les deux zones possibles, y compris après interruption du script.
- [x] Tests de ces trois chemins avec commandes cloud factices : aucune VM créée.
- [x] Fins de ligne LF imposées aux scripts Bash par `.gitattributes`.
- [x] Archive Git produite sous Windows vérifiée et exécutée sur Linux : 39 tests réussis.
- [x] Plafond demandé pour les tests : 30 minutes de VM GPU par défaut, configurable.
- [x] Délai maximal du job de test : 45 minutes.
- [x] Résumé GitHub : entraînement, décision, publication, version servie et comparaison.
- [x] Refus du candidat avec actif conservé : résultat valide, distinct d’une erreur technique.
- [x] Erreur de publication : entraînement et acceptation restent visibles, résultat global non validé.
- [x] Refus d’afficher une acceptation confirmée si la vérification des preuves a échoué.
- [x] Bandeau final distinct dans le simulateur : validé et publié, refus validé, ou erreur.

## Non garantis ou restant à faire avant de consommer le dernier essai

- [ ] Intégrer les nouveaux changements du workflow dans `develop` : ils ne protègent pas encore son code actuel.
- [ ] Exécuter une tentative Actions `preflight_only=true` depuis cette ref, sans GPU.
- [ ] Confirmer le plafond de durée choisi et l’éventuelle variable GitHub qui le remplace.
- [ ] Connaître le montant et la date d’expiration du crédit restant : facturation activée ne suffit pas.
- [ ] Garantir la disponibilité physique d’un L4 Spot : le quota ne réserve pas une carte.
- [ ] Garantir l’absence de préemption Spot : Google peut interrompre la VM.
- [ ] Garantir la disponibilité future du réseau, de GitHub, du stockage et de MLflow.
- [ ] Garantir l’émission et les droits d’un futur jeton OIDC ; le dernier run a réussi cette étape.
- [ ] Garantir la mémoire et les pilotes du prochain GPU sans l’allouer : le dernier entraînement a fonctionné.
- [ ] Garantir que le prochain candidat sera meilleur : un refus valide doit laisser le workflow vert.
- [ ] Garantir un budget global partagé : un autre utilisateur ou le lancement hebdomadaire peut consommer des ressources.
- [ ] Blocage atomique de tous les lanceurs externes : le garde-fou du simulateur n’est pas un plafond financier global.
- [ ] Sauvegarde/reprise automatique à chaque époque après préemption : non implémentée.
- [ ] Reprise Actions automatisée sans réentraînement après export/publication en échec : non implémentée ; les preuves permettent une reprise ciblée.
- [ ] Prouver un apprentissage de nouvelles photos mobiles : le lot actuel sert au test de fonctionnement.

## Lecture du résultat final

Dans GitHub : Actions → le run → résumé **Résultat**. Dans le simulateur : la même entrée
d’historique → **Résultat de cet essai**. « Validé et publié » exige entraînement et preuves
confirmés, candidat accepté, publication réussie et version servie vérifiée. Un candidat
refusé peut donner un essai validé, avec publication non effectuée et actif conservé.

Sources : artefact `model-evidence-49624655205-1`, preuves de reprise dans
`/srv/piaf/runner/recovery/49624655205-1/evidence`, contrôles et sources dans
`/srv/piaf/runner/preflight-final`, tests du dépôt et API/containers réellement déployés.
Les VM Spot peuvent être préemptées : https://docs.cloud.google.com/compute/docs/instances/spot.
