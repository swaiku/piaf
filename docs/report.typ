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

#set text(size: 10.5pt, lang: "fr")
#set par(leading: 0.68em, spacing: 0.85em)
#set list(spacing: 0.5em)
#show heading: set block(above: 0.9em, below: 0.45em)
#set page(margin: (left: 2.8cm, top: 2cm, right: 2cm, bottom: 2cm))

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

#let todo(who, body) = block(
  width: 100%,
  inset: 9pt,
  fill: rgb("#fff1ef"),
  stroke: (left: 1.4pt + rgb("#a31919")),
  text(fill: rgb("#a31919"))[*À rédiger par #who.* #body],
)

#let blue = rgb("#2f6f8f")
#let node(title, body) = block(
  width: 100%,
  inset: (x: 4pt, y: 5pt),
  radius: 3pt,
  fill: rgb("#eef3f6"),
  stroke: 0.5pt + rgb("#b9c8ce"),
  align(center, par(justify: false)[#text(size: 9.5pt, weight: "bold", title) #linebreak() #text(size: 8pt, body)]),
)
// Une ligne du schéma : une étiquette, puis des blocs (1fr) et des séparateurs (texte).
#let lane(name, color, ..items) = {
  let items = items.pos()
  grid(
    columns: (2.6cm, ..items.map(i => if type(i) == str { auto } else { 1fr })),
    column-gutter: 4pt,
    align: horizon,
    block(width: 100%, inset: 5pt, radius: 3pt, fill: color, align(center, par(justify: false, text(
      fill: white,
      weight: "bold",
      size: 8pt,
      name,
    )))),
    ..items.map(i => if type(i) == str { align(center, text(size: 11pt, i)) } else { i }),
  )
}
// Flèche entre deux lignes, avec ce qui passe de l'une à l'autre.
#let down(label) = align(center, text(size: 8pt, fill: luma(90))[↓ #label])
#let up(label) = align(center, text(size: 8pt, fill: luma(90))[↑ #label])
#let bars(title, note, max, rows) = block(width: 100%, {
  set align(left)
  text(size: 9pt, weight: "bold", title)
  linebreak()
  text(size: 7.5pt, fill: luma(90), note)
  v(3pt)
  grid(
    columns: (auto, 1fr), column-gutter: 5pt, row-gutter: 4pt, align: left + horizon,
    ..rows
      .map(r => (
        text(size: 8pt, r.at(0)),
        stack(
          dir: ltr,
          spacing: 3pt,
          rect(width: calc.max(r.at(1), 0.01) / max * 2cm, height: 9pt, fill: r.at(3), stroke: none),
          text(size: 8pt, r.at(2)),
        ),
      ))
      .flatten(),
  )
})

= Cas d'usage et données

PIAF (_Pigeon Image Analysis Framework_) est une application de photographie urbaine. L'utilisateur prend une photo ou en choisit une depuis son téléphone. L'application localise les oiseaux, compte les pigeons et indique leur espèce quand la confiance est suffisante. Le traitement se fait sur le téléphone et fonctionne hors ligne. L'utilisateur peut corriger une espèce et autoriser l'envoi de la photo pour l'entraînement.

Les classes sont `feral pigeon`, `wood pigeon`, `collared dove` et `other`. La dernière classe est apprise sur des photos d'autres oiseaux. Le seuil de confiance attribue aussi `other` pour une prédiction incertaine. Un indicateur d'abstention dans la télémétrie distingue ces deux cas. Ce choix réduit les réponses hasardeuses et peut aussi réduire le nombre de pigeons affichés.

#let crop(file, label) = stack(spacing: 2pt, image("images/report/cls_" + file + ".jpg", width: 100%), align(
  center,
  text(size: 7.5pt, label),
))

#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 6pt,
    align: top,
    image("images/report/Columba-livia10_jpg.jpg"),
    image("images/report/IMG_4612_JPG_jpg.jpg"),
    grid(
      columns: 2,
      gutter: 4pt,
      crop("feral_pigeon", [`feral pigeon`]), crop("wood_pigeon", [`wood pigeon`]),
      crop("collared_dove", [`collared dove`]), crop("other", [`other`]),
    ),
  ),
  caption: [Entrée et sortie du modèle. À gauche, deux photos du test RoverPi (domaine public) avec les boîtes du détecteur affiné (seuil 0,55) : 5 pigeons trouvés sur 5, puis 4 sur 4. Ce sont des exemples choisis, la mesure est en section 5. À droite, un exemple par classe du classifieur (iNaturalist, CC0).],
)

== Objectifs mesurables

- *Comptage.* Viser une erreur absolue moyenne d'au plus un pigeon par image sur le test RoverPi.
- *Classification compacte.* Sur les 80 % de prédictions les plus confiantes de chaque modèle, conserver au moins 85 % de l'_accuracy_ du _teacher_. Viser également un gain de deux points de macro-F1 face au même _student_ entraîné seul.
- *Mobile.* Livrer deux modèles totalisant au plus 20 Mo, traiter une photo en moins de deux secondes et limiter la baisse d'_accuracy_ du classifieur après export à deux points.
- *Exploitation.* Retracer chaque version jusqu'à ses données et à son entraînement, distribuer le modèle à distance et démontrer la boucle d'une correction jusqu'à la décision de promotion.

== Données et préparation

Le détecteur YOLO26n est affiné à partir de RoverPi. La préparation garde les variantes d'une même photo dans le même groupe et répartit les images selon le nombre de pigeons. L'entraînement est complété par des _bounding boxes_ générées par _pseudo-labeling_ sur iNaturalist pour mieux couvrir les tourterelles et les autres oiseaux. Le _frozen test set_ de RoverPi contient 48 images, dont 41 avec un seul pigeon.

Les étiquettes d'espèce viennent d'observations iNaturalist revues et filtrées par licence (CC0 ou CC BY). Les photos d'un même photographe restent dans un seul groupe pour limiter les ressemblances entre les données d'entraînement et de test. YOLO26n fournit les _bounding boxes_ utilisées pour les _crops_ d'entraînement et sur le téléphone. Chaque _crop_ est carré, inclut 15 % de marge de chaque côté et est redimensionné à 224 × 224 pixels. Le test d'espèce contient 160 _crops_. Il mesure la classification sur des oiseaux déjà recadrés. Une mesure sur des photos de groupes prises au téléphone reste nécessaire pour évaluer le comptage affiché de bout en bout.


= Sujet avancé : distillation et export

== Logit distillation et feature distillation

La distillation transfère les connaissances d'un modèle _teacher_ vers un modèle _student_ plus léger. Une étiquette d'espèce désigne une seule classe. Le vecteur de probabilités du _teacher_ transmet aussi ses hésitations entre classes proches. Une température $T > 1$ adoucit la distribution obtenue par softmax sur les logits divisés par $T$. Le _student_ apprend à la reproduire tout en restant supervisé par l'étiquette. Dans PIAF, cette méthode s'applique au classifieur d'espèce. Le détecteur est affiné séparément.

Le _teacher_ combine les représentations gelées de DINOv2-base et une régression logistique. Le _student_ est EfficientNet-Lite0 initialisé sur ImageNet. PIAF ajoute une seconde cible de distillation. Les deux modèles voient la même image augmentée et une projection linéaire rapproche les 1 280 composantes du _student_ des 768 composantes centrées de DINOv2. La projection sert uniquement à l'entraînement.

$ L = (1 - alpha) L_"CE" + alpha T^2 D_"KL"(p_t^(T) || p_s^(T)) + lambda (1 - cos(P f_s, f_t)) $

$L_"CE"$ désigne la _cross-entropy_ avec l'étiquette, $p_t^(T)$ et $p_s^(T)$ les probabilités adoucies, et $P$ la projection des _features_ du _student_ $f_s$ vers celles du _teacher_ $f_t$. Le facteur $T^2$ compense la diminution de l'échelle des gradients liée à la température. La recette finale fixe le poids des logits à 0,5, la température à 3 et le poids des _features_ à 4. Les têtes du _teacher_ sont entraînées _out-of-fold_ pour produire les logits des exemples d'entraînement.

== Réduire le poids des modèles LiteRT

Après entraînement, la conversion en float16 réduit la taille des poids tout en gardant des entrées et sorties float32. Nous avons comparé les exports sur les mêmes images que PyTorch. Sur les 160 _crops_ de test, le classifieur float16 reproduit toutes les classes prédites et l'écart de probabilité maximal est de 0,0141. Sur les 130 _crops_ de validation, il reproduit 129 classes. Les `int8 weights` réduisent encore le fichier, avec six classes prédites qui changent sur le test et un écart maximal de probabilité de 0,442. La release retient float16.

#result-table(
  (1.6fr, 1fr, 1.15fr, 1.1fr),
  ([Export du classifieur], [Taille], [Accord sur le test], [Test accuracy]),
  (
    ([Float32], [13,57 Mo], [100,00 %], [81,25 %]),
    ([Float16], [6,94 Mo], [100,00 %], [81,25 %]),
    ([Int8 weights], [3,82 Mo], [96,25 %], [83,13 %]),
  ),
)

Ces mesures viennent de `modelling/metrics/export_student.json`. L'accord compare les classes prédites par LiteRT et PyTorch sur les mêmes images ; une taille plus faible ne suffit pas à choisir un export.


= Implémentation : de la photo au modèle actif

#figure(
  kind: image,
  stack(
    spacing: 4pt,
    lane(
      [1 Données \ _DVC_],
      blue,
      node([Sources], [RoverPi, iNaturalist, photos de l'app]),
      "→",
      node([Préparation], [doublons, split, crops 224 × 224]),
    ),
    down[données versionnées],
    lane(
      [2 Entraînement \ _VM L4, MLflow_],
      blue,
      node([Détecteur], [YOLO26n affiné]),
      "+",
      node([Classifieur], [teacher DINOv2 → student EfficientNet-Lite0]),
      "→",
      node([Export], [LiteRT float16]),
    ),
    down[modèle candidat],
    lane(
      [3 Promotion],
      blue,
      node([Comparaison], [challenger contre champion]),
      "→",
      node([Promotion gate], [macro-F1, comptage, taille, latence]),
      "→",
      node([Release], [`current.json`, rollback]),
    ),
    down[release publiée par l'API],
    lane(
      [4 Téléphone \ _app Flutter_],
      rgb("#3d7a5a"),
      node([Mise à jour OTA], [`GET /models/latest`, SHA-256]),
      "→",
      node([Inférence locale], [détecteur, puis classifieur]),
      "→",
      node([Utilisateur], [correction, consentement]),
    ),
    down[télémétrie et corrections],
    lane(
      [5 Monitoring \ _Prometheus_],
      rgb("#a35a2a"),
      node([Télémétrie], [`/telemetry`, `/feedback`]),
      "→",
      node([Grafana], [santé, versions, latence]),
      "→",
      node([Alerte], [≥ 30 objets, ≥ 20 % de désaccords]),
      "→",
      node([Revue], [lot photo, puis réentraînement]),
    ),
    up[retour à la ligne 1 : nouvelles données, nouveau candidat],
  ),
  caption: [Pipeline complet. Les 18 étapes de `dvc.yaml` couvrent les lignes 1 et 2 et la construction de la release. Sous la ligne 5, la boucle : une alerte et une revue produisent de nouvelles données, donc un nouveau candidat.],
)

== Inférence et contrat

L'app Flutter, dans le dépôt `pigeon_finder`, charge deux fichiers LiteRT. Elle redresse la photo, applique un _letterbox_ à l'entrée du détecteur (512 × 512), puis exécute la _non-maximum suppression_ (NMS). Le classifieur traite chaque _crop_. Le package Python `pigeon-predictor` sert de référence pour le prétraitement, les _thresholds_ et les classes. Les schémas de `contracts/` versionnent les messages échangés entre l'application et l'API.

== API et distribution

FastAPI reçoit `/telemetry` et `/feedback` sur une VM Compute Engine, derrière Caddy en HTTPS. SQLite enregistre les événements. L'API valide les lots et utilise les identifiants pour éviter les doublons lors d'un nouvel envoi. L'API sert le `manifest.json` via `GET /models/latest` et les fichiers via `/releases/{version}/{filename}`. Le manifeste de _release_ décrit les modèles, leurs _thresholds_, leurs tailles, leurs SHA-256 et la version minimale de l'app.

Une version publiée a un répertoire immuable et un fichier `lineage.json`. Un pointeur `current.json` sélectionne la version servie. L'app télécharge les fichiers compatibles, vérifie leurs empreintes avant activation et conserve les précédents. Côté serveur, le workflow exécute une prédiction de contrôle après le téléchargement. Le code prévoit d'effectuer un _rollback_ du pointeur si ce contrôle échoue. Les runs cités ici documentent une publication vérifiée et des refus avant publication.

== Reproduire l'entraînement et comparer les modèles

DVC enregistre les versions des données et les dépendances de chaque étape, du prétraitement à l'export. MLflow conserve les paramètres et les résultats des essais, avec SQLite pour les métadonnées et Cloud Storage pour les artefacts. Le workflow GitHub Actions documente le commit et le fichier `dvc.lock` du candidat et lance l'entraînement sur une VM L4 Spot temporaire.

Le candidat et le modèle actif sont comparés sur les mêmes données. Le candidat doit obtenir un macro-F1 au moins égal et une erreur de comptage au plus égale à ceux de l'actif. Le détecteur et le classifieur doivent totaliser au plus 20 Mo (20 000 000 octets). Sur le runner, le pire de trois mesures, chacune étant la médiane de dix inférences LiteRT sur une photo de contrôle, doit rester inférieur à deux secondes. Ce contrôle ne remplace pas les mesures sur téléphone. La _coverage_ et l'_accuracy_ sous abstention sont mesurées lors de l'évaluation du classifieur.


= Suivi et réentraînement

== Exploiter le feedback

// Coordonnées en pixels dans les captures originales.
#let extrait(file, largeur, x, y, w, h) = layout(size => {
  let px = size.width / w
  let source = "images/report/" + file + ".png"
  let hauteur = measure(image(source, width: largeur * px)).height
  block(width: 100%, height: h * px, clip: true,
    place(top + left, dx: -x * px, dy: -y * px,
      box(width: largeur * px, height: hauteur, image(source, width: 100%))))
})

#grid(
  columns: (1.15fr, 0.85fr),
  gutter: 12pt,
  align: top,
  [
    Grafana affiche les métriques collectées par Prometheus dans cinq tableaux de bord PIAF : _API Health & Ingestion_, _Inference Traffic_, _Mobile Inference Latency_, _Model Quality_ et _Prediction Outputs_.

    Pour chaque version du modèle, l'alerte se déclenche si les utilisateurs ont évalué au moins 30 oiseaux sur les sept derniers jours et corrigé au moins 20 % des prédictions. Le système enregistre une demande d'examen par version du modèle, sans créer de doublon si l'alerte se répète.
  ],
  figure(
    extrait("grafana-latency", 859, 0, 0, 859, 692),
    caption: [Latences simulées dans Grafana : sur 201 mesures, la médiane est de 150 ms et le 95e percentile de 345 ms.],
  ),
)

Le taux de correction peut augmenter si les utilisateurs signalent davantage les erreurs ou envoient des photos plus difficiles à classer. Cette hausse seule ne prouve pas que le modèle se dégrade. Nous comparons donc les deux versions sur les mêmes images de test.

== Préparer de nouvelles données

Le workflow se lance chaque semaine sur `main` ou à la demande. Le workflow récupère depuis Supabase les photos JPEG dont les utilisateurs autorisent l'envoi. Sur les 15 photos du relevé enregistré dans le dépôt, le détecteur retrouve le nombre déclaré pour huit photos et produit neuf _crops_ candidats. Le filtre de confiance en retient huit, dont sept pigeons bisets. Le workflow compare les empreintes des données d'entraînement au _lineage_ de la version active avant de relancer l'entraînement.

Lors du lancement planifié du 14 décembre, le runner n'a pas le droit de lire `current.json`, qui indique la version active. L'entraînement ne démarre pas, malgré le statut vert de GitHub Actions.

Sur `develop`, le simulateur associe les corrections à des photos déjà étiquetées. L'API de test utilise ses propres modèles. Les essais ne modifient donc pas la version que reçoit le téléphone.

== Preuves obtenues

#grid(
  columns: (1.15fr, 0.85fr),
  gutter: 12pt,
  align: top,
  [
    - *Activité simulée.* Le 12 décembre, le simulateur génère 194 photos et Prometheus retrouve les 194 événements.
    - *Alerte déclenchée.* Le 16 décembre, 30 retours dont 6 corrections (20 %) déclenchent l'alerte et créent une demande d'examen unique.
    - *Entraînement automatique.* Le #link(repo + "/actions/runs/49783928350")[run 49783928350] entraîne le candidat 0.3.3 avec 30 exemples d'entraînement réutilisés et six désaccords simulés. Les preuves confirment 30 crops revus intégrés au student. Tous appartiennent à `collared_dove` : cet essai vérifie le parcours serveur, pas un gain sur de nouvelles photos mobiles.
    - *Publication refusée.* Le candidat 0.3.3 est comparé au modèle actif 0.3.2 sur les mêmes données. Son macro-F1 (0,8108) est inférieur au seuil (0,8168) : le workflow GitHub Actions refuse sa publication (voir figure 4) et la version 0.3.2 reste servie.
    - *Publication manuelle vérifiée.* Le lancement forcé du 10 décembre entraîne et publie `0.3.1-p4.48567667922.1`. Une prédiction de contrôle confirme que le client utilise cette version.
    - *Contrôles techniques.* Le test de 48 images donne 0,1042 pigeon d'erreur moyenne par photo. `test_releases.py` vérifie le téléchargement et les empreintes, `test_release_admin.py` le _rollback_ et le maintien du modèle actif si une installation échoue.
  ],
  figure(
    extrait("workflow-decision", 1036, 20, 263, 630, 498),
    caption: [Décision du workflow : le candidat 0.3.3 (macro-F1 0,8108) est refusé face au modèle actif 0.3.2 (0,8168 requis) ; la version 0.3.2 reste servie.],
  ),
)

= Résultats par itération

#let iteration-table(rows) = table(
  columns: (1fr, 2fr),
  align: left,
  inset: (x: 6pt, y: 5pt),
  stroke: none,
  table.header([*Itération*], [*Critère*]),
  ..rows.map(row => (
    table.cell(fill: rgb("#e8eef1"), strong(row.at(0))),
    table.cell(fill: rgb("#e8eef1"), row.at(1)),
    table.cell(colspan: 2, row.at(2)),
  )).flatten(),
)

#iteration-table(
  (
    (
      [1. Détection et référence],
      [Erreur ≤ 1 pigeon/photo sur RoverPi],
      [0,10 pigeon/photo sur 48 images. La référence « toujours 1 » obtient 0,83.],
    ),
    (
      [2. Distillation],
      [≥ 85 % du _teacher_ sur les 80 % de prédictions les plus confiantes],
      [89,84 % pour le _student_ distillé et 96,09 % pour le _teacher_, soit 93,5 % du score de référence.],
    ),
    (
      [2. Distillation],
      [≥ 2 points de macro-F1 face au _student_ seul],
      [+4,9 points en _cross-validation_ appariée. −0,09 point sur le _frozen test set_ (81,11 % et 81,20 %).],
    ),
    (
      [3. Mobile et OTA],
      [≤ 20 Mo, moins de 2 s, perte ≤ 2 points d'_accuracy_],
      [Version 0.1.0 sur Android, 12,0 Mo et 121 ms de médiane. Accuracy du classifieur inchangée sur le _frozen test set_ après export float16.],
    ),
    (
      [4. Boucle],
      [Du retour utilisateur au modèle servi],
      [Simulation du 16 décembre réussie. Le candidat 0.3.3 est refusé et la version 0.3.2 reste active en test. Publication cloud vérifiée après lancement manuel forcé. Boucle mobile à valider.],
    ),
  ),
)

#let light = rgb("#c9d6dc")
#figure(
  kind: image,
  grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 10pt,
    align: top,
    bars([Erreur de comptage], [pigeons par photo, plus bas = mieux], 1.0, (
      ([« Toujours 1 »], 0.83, [0,83], luma(160)),
      ([PIAF], 0.10, [0,10], blue),
      ([Limite], 1.0, [1,0], light),
    )),
    bars([Gain de macro-F1], [points face au _student_ seul], 5.0, (
      ([_Cross-val._], 4.9, [+4,9], blue),
      ([Test gelé], 0, [−0,09], rgb("#a31919")),
      ([Objectif], 2.0, [+2], light),
    )),
    bars([Budget mobile], [part de la limite, plus bas = mieux], 100, (
      ([Taille], 60, [12 Mo sur 20], blue),
      ([Latence], 6.05, [121 ms sur 2 s], blue),
      ([Limite], 100, [100 %], light),
    )),
  ),
  caption: [Résultats mesurés face aux objectifs. Le gain de la distillation est net en _cross-validation_ et nul sur le test gelé.],
)

== Lecture des résultats

*Comptage.* Le détecteur fait mieux que la référence simple, mais les photos de groupe pèsent peu dans la moyenne. Sur les deux images à cinq pigeons ou plus, l'erreur moyenne est de 1,0. Des photos de groupes prises au téléphone permettraient de mieux mesurer les erreurs de comptage.

*Classification.* Sur cinq _folds_ et deux _seeds_, les logits seuls font gagner 2,7 points de macro-F1 et la distillation de logits et de _features_ en gagne 4,9, avec dix comparaisons appariées favorables sur dix. Le résultat du _frozen test set_ reste pratiquement identique entre le _student_ seul et le _student_ distillé. L'_accuracy_ parmi les réponses conservées passe de 87,0 % à 91,7 %, tandis que la _coverage_ passe de 81,9 % à 75,6 %. Pour l'utilisateur, la version distillée donne des réponses plus souvent correctes lorsqu'elle se prononce et s'abstient plus fréquemment.

*Mobile.* La mesure correspond à la release 0.1.0 avec l'app Android 0.6.0, sur deux installations et 15 photos. Détection et classification comprises, le 90e percentile est de 157 ms et le maximum de 215 ms. Sur ces 15 photos, le traitement reste sous la limite de deux secondes. Ce test ne mesure ni la mémoire utilisée ni la consommation de batterie. Il ne précise pas la gamme du téléphone.


= Qualité du livrable et contributions

== Code, configuration et contrôles

Le livrable technique regroupe dans le dépôt PIAF le pipeline et les données déclarées dans DVC, le package d'inférence Python, l'API, l'infrastructure et le _monitoring_. Les fichiers `uv.lock` fixent les dépendances Python. La CI exécute les contrôles pre-commit et les tests par composant. Le workflow API valide également les schémas et construit l'image Docker. Les fichiers Compose et les exemples d'environnement décrivent la configuration d'exécution. Les mots de passe et les jetons d'accès restent hors du dépôt.

- *Reproduire et expliquer un entraînement.* Consulter `modelling/dvc.yaml`, `dvc.lock` et `params.yaml`, puis les métriques exportées. L'identifiant MLflow et le _lineage_ relient une version à son entraînement.
- *Vérifier la distribution.* Les tests de l'API vérifient la compatibilité avec l'application et la gestion des versions. Le contrôle après publication vérifie le chargement et une prédiction. L'archive de l'essai contient la comparaison et la décision de publication.
- *Vérifier les alertes.* Les tests et le simulateur vérifient le seuil de déclenchement, l'absence de demandes en double et l'isolation du modèle de test. Ils contrôlent aussi l'entraînement et la version servie par l'API.

== Contributions de l'équipe

- *Justin Gachet (P1).* Préparation et versionnage des jeux RoverPi et iNaturalist, séparation des données, entraînement de YOLO26n et mesure des erreurs de comptage.
- *Jérémy Prin (P2).* Comparaison des architectures, distillation, export LiteRT et intégration mobile. CI du dépôt, workflow de réentraînement, entraînement sur VM GPU et préparation des photos consenties.
- *Ismail Mehmeti (P3).* API, déploiement cloud, CI de l'API, validation et synchronisation des releases OTA, configuration de stockage et accès du réentraînement.
- *Jean-Nicolas Thurre (P4).* Spécification de la télémétrie, _dashboards_, _alerting rules_, simulateur et vérification du déclenchement automatique en environnement de test.

== Bilan

*Objectifs atteints.* Sur le jeu RoverPi, l'erreur moyenne est de 0,10 pigeon par photo, pour un objectif d'au plus un pigeon. Ce jeu contient surtout des photos d'un seul pigeon. Sur Android, les deux modèles totalisent 12 Mo et traitent une photo en 121 ms en médiane, sous les limites de 20 Mo et de 2 s. La mise à jour des modèles par Internet (OTA) a été testée dans l'app.

*Apport de la distillation.* Sur les 80 % de prédictions les plus confiantes, le _student_ distillé conserve 93,5 % de l'_accuracy_ du _teacher_, au-dessus de l'objectif de 85 %. Il gagne 4,9 points de macro-F1 en _cross-validation_ face au même _student_ entraîné seul. Sur le _frozen test set_, l'écart est de −0,09 point. L'objectif de gagner deux points de macro-F1 sur ce test reste donc à atteindre.

*Boucle de réentraînement.* Une correction seule ne déclenche pas l'alerte. Il faut au moins 30 oiseaux évalués et 20 % de corrections sur sept jours. Le lancement hebdomadaire vérifie la présence de nouvelles données, même sans alerte. Sur téléphone, il reste à suivre une photo consentie et sa correction jusqu'aux données d'entraînement, puis à vérifier le chargement du nouveau modèle si le candidat est accepté.

== Conclusions personnelles

=== Justin Gachet

J'ai aimé pouvoir participer à la réalisation d'un pipeline de machine learning. Pour moi, ce projet est un premier pas dans le métier de data analyst. Il m'a permis de mieux comprendre les étapes entre l'obtention des données et le déploiement d'un modèle. J'ai également découvert certains concepts que je n'avais pas vraiment abordés durant mon bachelor, comme la distillation.

C'était aussi assez sympa de pouvoir tester directement notre modèle sur un téléphone. Ça rend le projet plus concret.

=== Jérémy Prin

Je termine ce projet avec un sentiment de satisfaction. Je suis très content de la pipeline que nous avons réalisée, parce qu'elle est complète : elle va de la photo prise sur le téléphone jusqu'à la publication d'un nouveau modèle. J'ai aussi été étonné de voir les modèles tourner aussi vite sur Android (121 ms en médiane), je ne m'attendais pas à de telles performances. Il reste à faire tourner la boucle avec une vraie correction d'utilisateur.

=== Ismail Mehmeti

Ce projet m'a permis de comprendre le travail nécessaire pour rendre un modèle utilisable au-delà de son entraînement. Pour la partie P3, j'ai mis en place l'API et le déploiement cloud, ainsi que la distribution et la traçabilité des versions des modèles. Les difficultés de configuration et d'accès entre les services m'ont appris à vérifier chaque étape avec des tests concrets. Je retiens surtout qu'un modèle performant doit aussi pouvoir être distribué, mis à jour et retrouvé grâce à sa provenance. Je suis satisfait de voir cette plateforme reliée à l'application sur téléphone.

=== Jean-Nicolas Thurre

Ce projet m'a permis d'expérimenter la mise en place d'une pipeline MLOps avancée, notamment le monitoring avec Grafana, les alertes avec Prometheus et l'automatisation du réentraînement avec GitHub Actions. La création d'un simulateur d'API m'a démontré l'intérêt de développer ses propres outils de test pour les systèmes complexes. Je suis satisfait d'avoir contribué à la boucle de réentraînement et d'avoir participé à ce projet, tant pour son sujet original que pour le travail en équipe.