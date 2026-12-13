#import "template.typ": *

#show outline: set outline(title: [Sommaire])

#show: project.with(
  title: "PIAF - Counting pigeons on a phone",
  course-name: "MA_MachLeData",
  authors: ("Justin Gachet", "Jérémy Prin", "Ismail Mehmeti", "Jean-Nicolas Thurre"),
  class: "MSE",
  years: "2026",
  version: "Version 1.0",
)

#set text(size: 11.5pt, lang: "fr")
#set par(leading: 0.72em)

#let result-table(widths, headers, rows, prose: false) = table(
  columns: widths,
  align: (x, _) => if x == 0 or prose { left } else { center },
  inset: (x: 6pt, y: 5pt),
  fill: (_, y) => if y == 0 { rgb("#e8eef1") } else if calc.odd(y) { rgb("#f5f8f9") },
  stroke: (_, y) => if y == 0 { (bottom: 0.6pt + rgb("#b9c8ce")) } else { none },
  table.header(..headers.map(strong)),
  ..rows.flatten(),
)

#let repo = "https://github.com/swaiku/piaf"
#let confirm(body) = block(
  width: 100%,
  inset: 9pt,
  fill: rgb("#fff1ef"),
  stroke: (left: 1.4pt + rgb("#a31919")),
  text(fill: rgb("#a31919"))[*À confirmer.* #body],
)

= Cas d’usage et données

PIAF (_Pigeon Image Analysis Framework_) est une application de photographie urbaine. L’utilisateur prend une photo ou en choisit une depuis son téléphone. L’application localise les oiseaux, compte les pigeons et indique leur espèce quand la confiance est suffisante. Le traitement se fait sur le téléphone et fonctionne hors ligne. L’utilisateur peut corriger une espèce et autoriser l’envoi de la photo pour l’entraînement.

Les classes sont `feral pigeon`, `wood pigeon`, `collared dove` et `other`. La dernière classe est apprise sur des photos d’autres oiseaux. L’_abstention threshold_ utilise aussi `other` pour une prédiction incertaine. La télémétrie conserve l’_abstention flag_ pour distinguer ces deux cas. Ce choix réduit les réponses hasardeuses et peut aussi réduire le nombre de pigeons affichés.

== Objectifs mesurables

- *Comptage.* Viser une erreur absolue moyenne d’au plus un pigeon par image sur le test RoverPi.
- *Classification compacte.* Sur les 80 % de prédictions les plus confiantes de chaque modèle, conserver au moins 85 % de l’_accuracy_ du _teacher_. Viser également un gain de deux points de macro-F1 face au même _student_ entraîné seul.
- *Mobile.* Livrer deux modèles totalisant au plus 20 Mo, traiter une photo en moins de deux secondes et limiter la baisse d’_accuracy_ du classifieur après export à deux points.
- *Exploitation.* Retracer chaque version jusqu’à ses données et à son entraînement, distribuer le modèle à distance et démontrer la boucle d’une correction jusqu’à la décision de promotion.

== Données et préparation

Le détecteur YOLO26n est affiné à partir de RoverPi. La préparation regroupe les variantes d’une même photo et stratifie les partitions par nombre de pigeons. L’entraînement est complété par des _bounding boxes_ générées par _pseudo-labeling_ sur iNaturalist pour mieux couvrir les tourterelles et les autres oiseaux. Le _frozen test set_ de RoverPi contient 48 images, dont 41 avec un seul pigeon.

Les étiquettes d’espèce viennent d’observations iNaturalist revues et filtrées par licence (CC0 ou CC BY). Le découpage par photographe réduit les fuites entre partitions. YOLO26n fournit les _bounding boxes_ utilisées pour les _crops_ d’entraînement et sur le téléphone. Chaque _crop_ est carré, inclut 15 % de marge de chaque côté et est redimensionné à 224 × 224 pixels. Le test d’espèce contient 160 _crops_. Il mesure la classification sur des oiseaux déjà recadrés. Une mesure sur des photos de groupes prises au téléphone reste nécessaire pour évaluer le comptage affiché de bout en bout.

#pagebreak()

= Sujet avancé - distillation et export

== Logit distillation et feature distillation

La distillation transfère les connaissances d’un modèle _teacher_ vers un modèle _student_ plus léger. Une étiquette d’espèce désigne une seule classe. Le vecteur de probabilités du _teacher_ transmet aussi ses hésitations entre classes proches. Une température $T > 1$ adoucit la distribution obtenue par softmax sur les logits divisés par $T$. Le _student_ apprend à la reproduire tout en restant supervisé par l’étiquette. Dans PIAF, cette méthode s’applique au classifieur d’espèce. Le détecteur est affiné séparément.

Le _teacher_ combine les représentations gelées de DINOv2-base et une régression logistique. Le _student_ est EfficientNet-Lite0 initialisé sur ImageNet. PIAF ajoute une seconde cible de distillation. Les deux modèles voient la même image augmentée et une projection linéaire rapproche les 1 280 composantes du _student_ des 768 composantes centrées de DINOv2. La projection sert uniquement à l’entraînement.

$ L = (1 - alpha) L_"CE" + alpha T^2 D_"KL"(p_t^(T) || p_s^(T)) + lambda (1 - cos(P f_s, f_t)) $

$L_"CE"$ désigne la _cross-entropy_ avec l’étiquette, $p_t^(T)$ et $p_s^(T)$ les probabilités adoucies, et $P$ la projection des _features_ du _student_ $f_s$ vers celles du _teacher_ $f_t$. Le facteur $T^2$ compense la diminution de l’échelle des gradients liée à la température. La recette finale fixe le poids des logits à 0,5, la température à 3 et le poids des _features_ à 4. Les têtes du _teacher_ sont entraînées _out-of-fold_ pour produire les logits des exemples d’entraînement.

== Réduire le poids des modèles LiteRT

Après entraînement, la conversion en float16 réduit la taille des poids tout en gardant des entrées et sorties float32. Nous avons comparé les exports sur les mêmes images que PyTorch. Sur les 160 _crops_ de test, le classifieur float16 reproduit toutes les classes prédites et l’écart de probabilité maximal est de 0,0141. Sur les 130 _crops_ de validation, il reproduit 129 classes. Les `int8 weights` réduisent encore le fichier, avec six classes prédites qui changent sur le test et un écart maximal de probabilité de 0,442. La release retient float16.

#result-table(
  (1.6fr, 1fr, 1.15fr, 1.1fr),
  ([Export du classifieur], [Taille], [Accord sur le test], [Test accuracy]),
  (
    ([Float32], [13,57 Mo], [100,00 %], [81,25 %]),
    ([Float16], [6,94 Mo], [100,00 %], [81,25 %]),
    ([Int8 weights], [3,82 Mo], [96,25 %], [83,13 %]),
  ),
)

#pagebreak()

= Implémentation - de la photo au modèle actif

#let stage(title, body) = block(
  width: 100%, inset: 9pt, fill: rgb("#eef3f6"), radius: 3pt,
  align(center)[*#title* #linebreak() #text(size: 9.5pt, body)],
)

#figure(
  grid(
    columns: (1fr, auto, 1fr, auto, 1fr),
    gutter: 5pt,
    align: horizon,
    stage([Téléphone], [Photo, inférence LiteRT, correction]),
    [→],
    stage([Plateforme], [Télémétrie, revue des données, entraînement]),
    [→],
    stage([Distribution], [Comparaison, manifeste, mise à jour OTA]),
  ),
  caption: [Parcours des données et de la version candidate. Le modèle publié revient au téléphone par l’API.],
)

== Inférence et contrat

L’app Flutter, dans le dépôt `pigeon_finder`, charge deux fichiers LiteRT. Elle redresse la photo, applique un _letterbox_ à l’entrée du détecteur (512 × 512), puis exécute la _non-maximum suppression_ (NMS). Le classifieur traite chaque _crop_. Le package Python `pigeon-predictor` sert de référence pour le prétraitement, les _thresholds_ et les classes. Les schémas de `contracts/` versionnent les messages échangés entre l’application et l’API.

== API et distribution

FastAPI reçoit `/telemetry` et `/feedback` sur une VM Compute Engine, derrière Caddy en HTTPS. SQLite persiste les événements. Les lots sont validés et les identifiants d’événement rendent les réessais idempotents. L’API sert le `manifest.json` via `GET /models/latest` et les fichiers via `/releases/{version}/{filename}`. Le manifeste de _release_ décrit les modèles, leurs _thresholds_, leurs tailles, leurs SHA-256 et la version minimale de l’app.

Une version publiée possède un répertoire immuable et un fichier `lineage.json`. Un pointeur `current.json` sélectionne la version servie. L’app télécharge les fichiers compatibles, vérifie leurs empreintes avant activation et conserve les précédents. Côté serveur, le workflow exécute une prédiction de contrôle après le téléchargement. Le code prévoit d’effectuer un _rollback_ du pointeur si ce contrôle échoue. Les runs cités ici documentent une publication vérifiée et des refus avant publication.

== Entraînement reproductible et promotion gate

DVC enregistre les versions des données et les dépendances de chaque étape, du prétraitement à l’export. MLflow conserve les paramètres et les résultats des essais, avec SQLite pour les métadonnées et Cloud Storage pour les artefacts. Le workflow GitHub Actions documente le commit et le fichier `dvc.lock` du candidat et lance l’entraînement sur une VM L4 Spot temporaire.

Le _challenger_ et le _champion_ sont comparés sur les mêmes entrées d’évaluation. Le candidat doit obtenir un macro-F1 au moins égal ainsi qu’une erreur de comptage et une taille au plus égales à celles de l’actif. Le pire temps sur trois mesures d’inférence doit rester inférieur à deux secondes. La _coverage_ et l’_accuracy_ sous abstention sont mesurées lors de l’évaluation du classifieur.

#pagebreak()

= Monitoring et feedback loop

== Exploiter le feedback

Prometheus collecte les métriques de l’API et Grafana visualise la santé du service, l’utilisation des versions, la latence et les prédictions. Les corrections sont rapprochées de la télémétrie par version et par objet. Sur une fenêtre de sept jours, l’_alerting rule_ se déclenche à partir de 30 objets rapprochés et de 20 % de désaccords. Le rejeu sur la VM a distingué un scénario avec 5 désaccords sur 30 d’un scénario avec 6 sur 30 et a confirmé la déduplication de la demande de _review_.

Le taux de correction sert de signal opérationnel. Il dépend aussi des personnes qui choisissent de corriger et des types de photos qu’elles envoient. Une hausse motive un examen des exemples. La comparaison sur un test fixe reste nécessaire pour estimer la qualité du candidat.

== Préparer de nouvelles données

Le même workflow accepte un déclenchement à la demande et prévoit une exécution hebdomadaire sur `main`. Au 13 décembre, GitHub ne répertorie aucun run planifié. Le parcours cloud récupère les JPEG consentis depuis Supabase. Sur les 15 photos du rapport versionné, le détecteur retrouve le nombre déclaré pour huit photos et produit neuf _crops_ candidats. Le filtre de confiance en retient huit, dont sept pigeons bisets. Le workflow compare les empreintes des données d’entraînement au _lineage_ de la version active avant de relancer l’entraînement.

Sur `develop`, le parcours de test isolé associe des corrections simulées à des JPEG approuvés. Les étiquettes humaines approuvées peuvent être intégrées après rapprochement de la photo, de l’oiseau et du fichier. Le simulateur et ses versions sont dissociés de la version servie à l’app. Le suivi d’un run vérifie les étapes d’entraînement et de comparaison ainsi que les artefacts, car l’état global du job ne suffit pas à établir que ces étapes ont tourné.

== Preuves obtenues

- *10 décembre 2026, essais simulés.* Deux runs de test réalisés avant le nouveau simulateur ont chacun évalué un candidat après 15 époques d’entraînement. Les deux candidats ont été refusés. La version de test 0.2.0 est restée active et les comparaisons ont été archivées. L’apprentissage des corrections du nouveau lot reste à démontrer.
- *10 décembre 2026, lancement manuel cloud avec `force=true`.* Le candidat `0.3.1-p4.48567667922.1` a été entraîné, accepté et publié. Un client a vérifié la version servie par une prédiction. Le lancement forcé contourne la vérification de la présence de nouvelles données.
- *13 décembre 2026, simulateur.* Sur `develop`, une erreur de syntaxe Bash a arrêté la préparation avant l’entraînement. Sur `main`, le journal indique que le conteneur de test était arrêté. Le job est apparu en vert parce que cette erreur était traitée comme un avertissement.

#confirm[Après correction de la préparation, confirmer la branche que doit viser le webhook. Le même identifiant d’essai apparaît dans un run sur `main` et un autre sur `develop`. Pour valider la boucle réelle, suivre une correction associée à une photo consentie jusqu’à la décision de promotion et, en cas d’acceptation, vérifier la version chargée sur le téléphone.]

#pagebreak()

= Résultats par itération

#result-table(
  (1.15fr, 1.85fr, 2.4fr),
  ([Itération], [Critère], [Résultat observé]),
  (
    ([1 - Détection et référence], [Erreur ≤ 1 pigeon/photo sur RoverPi], [0,10 pigeon/photo sur 48 images. La référence « toujours 1 » obtient 0,83.]),
    ([2 - Distillation], [≥ 85 % du _teacher_ sur les 80 % de prédictions les plus confiantes], [89,84 % pour le _student_ distillé et 96,09 % pour le _teacher_, soit 93,5 % du score de référence.]),
    ([2 - Distillation], [≥ 2 points de macro-F1 face au _student_ seul], [+4,9 points en _cross-validation_ appariée. −0,09 point sur le _frozen test set_ (81,11 % et 81,20 %).]),
    ([3 - Mobile et OTA], [≤ 20 Mo, moins de 2 s, perte ≤ 2 points d’_accuracy_], [Version 0.1.0 sur Android, 12,0 Mo et 121 ms de médiane. Accuracy du classifieur inchangée sur le _frozen test set_ après export float16.]),
    ([4 - Boucle], [Du retour utilisateur au modèle servi], [Deux candidats entraînés lors d’essais simulés, puis refusés. Publication cloud vérifiée après lancement manuel forcé. Boucle réelle à valider.]),
  ),
  prose: true,
)

== Lecture des résultats

*Comptage.* Le détecteur fait mieux que la référence simple, mais les photos de groupe pèsent peu dans la moyenne. Sur les deux images à cinq pigeons ou plus, l’erreur moyenne est de 1,0. Un jeu de photos de groupes prises au téléphone permettrait de tester le cas où le comptage apporte le plus.

*Classification.* Sur cinq _folds_ et deux _seeds_, les logits seuls font gagner 2,7 points de macro-F1 et la distillation de logits et de _features_ en gagne 4,9, avec dix comparaisons appariées favorables sur dix. Le résultat du _frozen test set_ reste pratiquement identique entre le _student_ seul et le _student_ distillé. L’_accuracy_ parmi les réponses conservées passe de 87,0 % à 91,7 %, tandis que la _coverage_ passe de 81,9 % à 75,6 %. Pour l’utilisateur, la version distillée donne des réponses plus souvent correctes lorsqu’elle se prononce et s’abstient plus fréquemment.

*Mobile.* La mesure correspond à la release 0.1.0 avec l’app Android 0.6.0, sur deux installations et 15 photos. Détection et classification comprises, le 90e percentile est de 157 ms et le maximum de 215 ms. Ce relevé montre que le prototype tient le budget sur les observations disponibles. La mémoire, la batterie et la classe d’appareil ne sont pas renseignées dans cette mesure.

#pagebreak()

= Qualité du livrable et contributions

== Code, configuration et contrôles

Le livrable technique regroupe dans #link(repo)[le dépôt PIAF] le pipeline et les données déclarées dans DVC, le package d’inférence Python, l’API, l’infrastructure et le _monitoring_. Les fichiers `uv.lock` fixent les dépendances Python. La CI exécute les contrôles pre-commit et les tests par composant. Le workflow API valide également les schémas et construit l’image Docker. Les fichiers Compose et les exemples d’environnement décrivent la configuration d’exécution. Les identifiants nécessaires à l’exploitation restent hors du dépôt.

- *Reproduire et expliquer un entraînement.* Consulter `modelling/dvc.yaml`, `dvc.lock` et `params.yaml`, puis les métriques exportées. L’identifiant MLflow et le _lineage_ relient une version à son entraînement.
- *Vérifier la distribution.* Les tests de l’API exercent le contrat de compatibilité et la gestion des versions. Le contrôle après publication vérifie le chargement et une prédiction. L’artefact du run contient le résultat de comparaison et la décision.
- *Vérifier la revue.* Les tests de _monitoring_ et le simulateur vérifient le _threshold_, la déduplication et la séparation de la version de test. Les contrôles portent sur les étapes réellement exécutées et le modèle effectivement servi.

== Contributions de l’équipe

- *Justin Gachet (P1).* Préparation et versionnage des jeux RoverPi et iNaturalist, séparation des données, entraînement de YOLO26n et mesure des erreurs de comptage.
- *Jérémy Prin (P2).* Comparaison des architectures, distillation, export LiteRT et intégration mobile. Contribution au pipeline de réentraînement sur GPU et à la préparation des photos consenties.
- *Ismail Mehmeti (P3).* API, déploiement cloud, CI/CD, validation et synchronisation des releases OTA, configuration de stockage et accès du réentraînement.
- *Jean-Nicolas Thurre (P4).* Spécification de la télémétrie, _dashboards_, _alerting rules_, simulateur et vérification du déclenchement automatique en environnement de test.

== Bilan

*Objectifs atteints.* Sur le jeu RoverPi, l’erreur moyenne est de 0,10 pigeon par photo, pour un objectif d’au plus un pigeon. Ce jeu contient surtout des photos d’un seul pigeon. Sur Android, les deux modèles totalisent 12 Mo et traitent une photo en 121 ms en médiane, sous les limites de 20 Mo et de 2 s. La mise à jour des modèles par Internet (OTA) a été testée dans l’app.

*Apport de la distillation.* Sur les 80 % de prédictions les plus confiantes, le _student_ distillé conserve 93,5 % de l’_accuracy_ du _teacher_, au-dessus de l’objectif de 85 %. Il gagne 4,9 points de macro-F1 en _cross-validation_ face au même _student_ entraîné seul. Sur le _frozen test set_, l’écart est de −0,09 point. L’objectif de gagner deux points de macro-F1 sur ce test reste donc à atteindre.

*Boucle de réentraînement.* Un lancement manuel forcé a permis d’entraîner, d’évaluer et de publier la version 0.3.1. Il reste à partir d’une vraie correction dans l’app et à vérifier qu’elle déclenche automatiquement un entraînement, puis que le téléphone récupère la nouvelle version si le candidat est accepté.
