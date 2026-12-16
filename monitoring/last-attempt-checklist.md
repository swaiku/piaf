# Contrôles retenus avant le GPU — 16 décembre 2026

## Périmètre implémenté

- [x] Vérifier que l’API déployée accepte `--expected-active` et `--restore` avant le GPU.
- [x] Vérifier la référence active et les droits d’écriture avant le GPU.
- [x] Télécharger les vrais modèles, vérifier leurs empreintes et exécuter une prédiction avant le GPU.
- [x] Afficher la décision et la publication dans le résumé GitHub.
- [x] Afficher pour chaque critère la condition, la mesure et ✅ ou ❌.
- [x] Montrer précisément les conditions responsables d’un refus.
- [x] Garder un résultat valide si le candidat est refusé et l’actif conservé.
- [x] Garder un résultat non validé pour une erreur technique ou une preuve absente.
- [x] Conserver le même historique et le détail des résultats dans le simulateur.
- [ ] Activer les changements Actions par intégration dans `develop` ; aucune fusion effectuée.

## Conditions d’acceptation

| Critère | Condition |
| --- | --- |
| Macro-F1 | Au moins égal à celui du modèle actif |
| Erreur de comptage | Au plus égale à celle du modèle actif |
| Taille des deux modèles | Au plus 20 000 000 octets |
| Latence LiteRT du runner | Strictement inférieure à 2 000 ms |
| Données d’évaluation | Identiques pour les deux modèles |

Les limites sont enregistrées dans le rapport de comparaison et réutilisées pour
l’affichage. Un ancien rapport sans limite enregistrée est signalé comme tel.

## Autres modifications non retenues

Les durées du GPU, son choix de zone et son nettoyage restent ceux du lanceur
existant. Le dernier entraînement et son nettoyage ont fonctionné. Les changer
maintenant n’est pas nécessaire pour corriger l’ancienne API ou montrer la décision.
Le mode supplémentaire `preflight_only` est retiré ; le contrôle avant GPU reste
intégré automatiquement à la préparation normale.

Le point bloquant pour bénéficier de ces contrôles est la ref : le webhook exécute
`develop`, pas la branche de travail. Le simulateur peut être déployé séparément,
mais cela ne met pas à jour le workflow stocké dans GitHub.
