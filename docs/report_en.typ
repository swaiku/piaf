#import "template.typ": *

#show outline: set outline(title: [Contents])

#show: project.with(
  title: "PIAF - Counting pigeons on a phone",
  course-name: "MA_MachLeData",
  authors: ("Justin Gachet", "Jérémy Prin", "Ismail Mehmeti", "Jean-Nicolas Thurre"),
  class: "MSE",
  years: "2026",
  version: "Version 1.0",
)

#set text(size: 10.5pt, lang: "en")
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
  text(fill: rgb("#a31919"))[*To be confirmed.* #body],
)

#let todo(who, body) = block(
  width: 100%,
  inset: 9pt,
  fill: rgb("#fff1ef"),
  stroke: (left: 1.4pt + rgb("#a31919")),
  text(fill: rgb("#a31919"))[*To be written by #who.* #body],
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
// One diagram row: a label, then blocks (1fr) and separators (text).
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
// Arrow between two rows, with what passes from one to the other.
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

= Use case and data

PIAF (_Pigeon Image Analysis Framework_) is an urban photography app. The user takes a photo or chooses one from their phone. The app locates birds, counts pigeons and identifies their species when confidence is high enough. Processing runs on the phone and works offline. The user can correct a species and agree to send the photo for training.

The classes are `feral pigeon`, `wood pigeon`, `collared dove` and `other`. The last class is learned from photos of other birds. The confidence threshold also assigns `other` to uncertain predictions. An abstention flag in the telemetry distinguishes these two cases. This choice reduces unreliable answers and may also reduce the number of pigeons displayed.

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
  caption: [Model input and output. On the left, two photos from the RoverPi test set (public domain) with boxes from the fine-tuned detector (threshold 0.55): 5 pigeons found out of 5, then 4 out of 4. These are selected examples; the measurements are in section 5. On the right, one example per classifier class (iNaturalist, CC0).],
)

== Measurable objectives

- *Counting.* Aim for a mean absolute error of at most one pigeon per image on the RoverPi test set.
- *Compact classification.* On each model's 80% most confident predictions, retain at least 85% of the _teacher_'s _accuracy_. Also aim for a two-point gain in macro-F1 over the same _student_ trained on its own.
- *Mobile.* Deliver two models totalling at most 20 MB, process a photo in under two seconds and limit the drop in classifier _accuracy_ after export to two points.
- *Operations.* Trace each version back to its data and training, distribute the model remotely and demonstrate the loop from a correction to the promotion decision.

== Data and preparation

The YOLO26n detector is fine-tuned on RoverPi. Data preparation keeps variants of the same photo in the same group and splits the images according to the number of pigeons. Training also uses _bounding boxes_ generated through _pseudo-labeling_ on iNaturalist to better cover doves and other birds. The RoverPi _frozen test set_ contains 48 images, including 41 with a single pigeon.

Species labels come from reviewed iNaturalist observations filtered by licence (CC0 or CC BY). Photos from the same photographer stay in one group to limit similarities between training and test data. YOLO26n provides the _bounding boxes_ used for training _crops_ and on the phone. Each _crop_ is square, includes a 15% margin on each side and is resized to 224 × 224 pixels. The species test set contains 160 _crops_. It measures classification on birds that have already been cropped. Measurements on group photos taken with a phone are still needed to evaluate the displayed count from end to end.


= Advanced topic: distillation and export

== Logit distillation and feature distillation

Distillation transfers knowledge from a _teacher_ model to a smaller _student_ model. A species label identifies just one class. The _teacher_'s probability vector also conveys its uncertainty between similar classes. A temperature $T > 1$ softens the distribution obtained by applying softmax to the logits divided by $T$. The _student_ learns to reproduce it while still being supervised by the label. In PIAF, this method applies to the species classifier. The detector is fine-tuned separately.

The _teacher_ combines frozen DINOv2-base representations with logistic regression. The _student_ is EfficientNet-Lite0 initialised on ImageNet. PIAF adds a second distillation target. Both models see the same augmented image, and a linear projection brings the _student_'s 1,280 components closer to DINOv2's 768 centred components. The projection is only used during training.

$ L = (1 - alpha) L_"CE" + alpha T^2 D_"KL"(p_t^(T) || p_s^(T)) + lambda (1 - cos(P f_s, f_t)) $

$L_"CE"$ is the _cross-entropy_ with the label, $p_t^(T)$ and $p_s^(T)$ are the softened probabilities, and $P$ projects the _student_ _features_ $f_s$ onto the _teacher_ _features_ $f_t$. The $T^2$ factor compensates for the reduction in gradient scale caused by the temperature. The final recipe sets the logit weight to 0.5, the temperature to 3 and the _feature_ weight to 4. The _teacher_ heads are trained _out-of-fold_ to produce logits for the training examples.

== Reducing the size of LiteRT models

After training, float16 conversion reduces the size of the weights while keeping float32 inputs and outputs. We compared the exports with PyTorch on the same images. On the 160 test _crops_, the float16 classifier reproduces every predicted class, with a maximum probability difference of 0.0141. On the 130 validation _crops_, it reproduces 129 classes. The `int8 weights` export reduces the file size further, with six predicted classes changing on the test set and a maximum probability difference of 0.442. The release uses float16.

#result-table(
  (1.6fr, 1fr, 1.15fr, 1.1fr),
  ([Classifier export], [Size], [Test agreement], [Test accuracy]),
  (
    ([Float32], [13.57 MB], [100.00%], [81.25%]),
    ([Float16], [6.94 MB], [100.00%], [81.25%]),
    ([Int8 weights], [3.82 MB], [96.25%], [83.13%]),
  ),
)

These measurements come from `modelling/metrics/export_student.json`. Agreement compares the classes predicted by LiteRT and PyTorch on the same images; a smaller file alone is not enough to choose an export.


= Implementation: from photo to active model

#figure(
  kind: image,
  stack(
    spacing: 4pt,
    lane(
      [1 Data \ _DVC_],
      blue,
      node([Sources], [RoverPi, iNaturalist, app photos]),
      "→",
      node([Preparation], [duplicates, split, 224 × 224 crops]),
    ),
    down[versioned data],
    lane(
      [2 Training \ _L4 VM, MLflow_],
      blue,
      node([Detector], [fine-tuned YOLO26n]),
      "+",
      node([Classifier], [DINOv2 teacher → EfficientNet-Lite0 student]),
      "→",
      node([Export], [LiteRT float16]),
    ),
    down[candidate model],
    lane(
      [3 Promotion],
      blue,
      node([Comparison], [challenger against champion]),
      "→",
      node([Promotion gate], [macro-F1, counting, size, latency]),
      "→",
      node([Release], [`current.json`, rollback]),
    ),
    down[release published through the API],
    lane(
      [4 Phone \ _Flutter app_],
      rgb("#3d7a5a"),
      node([OTA update], [`GET /models/latest`, SHA-256]),
      "→",
      node([Local inference], [detector, then classifier]),
      "→",
      node([User], [correction, consent]),
    ),
    down[telemetry and corrections],
    lane(
      [5 Monitoring \ _Prometheus_],
      rgb("#a35a2a"),
      node([Telemetry], [`/telemetry`, `/feedback`]),
      "→",
      node([Grafana], [health, versions, latency]),
      "→",
      node([Alert], [≥ 30 objects, ≥ 20% disagreements]),
      "→",
      node([Review], [photo batch, then retraining]),
    ),
    up[back to row 1: new data, new candidate],
  ),
  caption: [Complete pipeline. The 18 stages in `dvc.yaml` cover rows 1 and 2 and the release build. Below row 5 is the loop: an alert and a review produce new data, leading to a new candidate.],
)

== Inference and contract

The Flutter app, in the `pigeon_finder` repository, loads two LiteRT files. It corrects the photo's orientation, applies _letterboxing_ to the detector input (512 × 512), then runs _non-maximum suppression_ (NMS). The classifier processes each _crop_. The `pigeon-predictor` Python package serves as the reference for preprocessing, _thresholds_ and classes. The schemas in `contracts/` version the messages exchanged between the app and the API.

== API and distribution

FastAPI receives `/telemetry` and `/feedback` on a Compute Engine VM, behind Caddy over HTTPS. SQLite stores the events. The API validates batches and uses identifiers to avoid duplicates when data is sent again. The API serves `manifest.json` through `GET /models/latest` and files through `/releases/{version}/{filename}`. The _release_ manifest describes the models, their _thresholds_, sizes, SHA-256 hashes and the minimum app version.

A published version has an immutable directory and a `lineage.json` file. A `current.json` pointer selects the version being served. The app downloads compatible files, checks their hashes before activation and keeps the previous files. On the server, the workflow runs a check prediction after downloading. The code provides for a _rollback_ of the pointer if this check fails. The runs cited here document a verified publication and rejections before publication.

== Reproducing training and comparing models

DVC records data versions and the dependencies of each stage, from preprocessing to export. MLflow stores trial parameters and results, with SQLite for metadata and Cloud Storage for artefacts. The GitHub Actions workflow records the candidate's commit and `dvc.lock` file and starts training on a temporary L4 Spot VM.

The candidate and the active model are compared on the same data. The candidate must achieve a macro-F1 at least as high as the active model's and a counting error no higher. The detector and classifier must total at most 20 MB (20,000,000 bytes). On the runner, the worst of three measurements, each the median of ten LiteRT inferences on a check photo, must stay below two seconds. This check does not replace measurements on a phone. _Coverage_ and _accuracy_ with abstention are measured during classifier evaluation.


= Monitoring and retraining

== Using feedback

// Pixel coordinates in the original screenshots.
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
    Grafana displays the metrics collected by Prometheus in five PIAF dashboards: _API Health & Ingestion_, _Inference Traffic_, _Mobile Inference Latency_, _Model Quality_ and _Prediction Outputs_.

    For each model version, the alert fires if users have reviewed at least 30 birds over the past seven days and corrected at least 20% of predictions. The system records one review request per model version, without creating a duplicate if the alert fires again.

    The correction rate can rise if users report more errors or send photos that are harder to classify. This rise alone does not prove that the model is getting worse. We therefore compare both versions on the same test images.
  ],
  figure(
    extrait("grafana-latency", 859, 0, 0, 859, 692),
    caption: [Simulated latencies in Grafana: across 201 measurements, the median is 150 ms and the 95th percentile is 345 ms.],
  ),
)

== Preparing new data

The workflow runs weekly on `main` or on demand. It retrieves JPEG photos from Supabase that users have agreed to send. Of the 15 photos in the snapshot recorded in the repository, the detector matches the reported count for eight photos and produces nine candidate _crops_. The confidence filter keeps eight of them, including seven feral pigeons. The workflow compares the training data hashes with the active version's _lineage_ before starting training again.

During the scheduled run on 14 December, the runner does not have permission to read `current.json`, which identifies the active version. Training does not start, despite the green GitHub Actions status.

On `develop`, the simulator pairs corrections with photos that are already labelled. The test API uses its own models. These trials therefore do not change the version received by the phone.

== Evidence obtained

#grid(
  columns: (1.15fr, 0.85fr),
  gutter: 12pt,
  align: top,
  [
    - *Simulated activity.* On 12 December, the simulator generates 194 photos and Prometheus records all 194 events.
    - *Alert triggered.* On 16 December, 30 feedback entries including 6 corrections (20%) trigger the alert and create a single review request.
    - *Automatic training.* #link(repo + "/actions/runs/49783928350")[Run 49783928350] trains candidate 0.3.3 with 30 reused training examples and six simulated disagreements. The evidence confirms that 30 reviewed crops were included in the student training. All belong to `collared_dove`: this trial checks the server workflow, rather than a gain on new mobile photos.
    - *Publication rejected.* Candidate 0.3.3 is compared with active model 0.3.2 on the same data. Its macro-F1 (0.8108) is below the threshold (0.8168): the GitHub Actions workflow rejects its publication (see figure 4), and version 0.3.2 continues to be served.
  ],
  figure(
    extrait("workflow-decision", 1036, 20, 263, 630, 498),
    caption: [Workflow decision: candidate 0.3.3 (macro-F1 0.8108) is rejected against active model 0.3.2 (0.8168 required); version 0.3.2 continues to be served.],
  ),
)

- *Manual publication verified.* The forced run on 10 December trains and publishes `0.3.1-p4.48567667922.1`. A check prediction confirms that the client uses this version.
- *Technical checks.* The 48-image test gives a mean error of 0.1042 pigeons per photo. `test_releases.py` checks downloads and hashes; `test_release_admin.py` checks _rollback_ and that the active model stays in place if an installation fails.

= Results by iteration

#let iteration-table(rows) = table(
  columns: (1fr, 2fr),
  align: left,
  inset: (x: 6pt, y: 5pt),
  stroke: none,
  table.header([*Iteration*], [*Criterion*]),
  ..rows.map(row => (
    table.cell(fill: rgb("#e8eef1"), strong(row.at(0))),
    table.cell(fill: rgb("#e8eef1"), row.at(1)),
    table.cell(colspan: 2, row.at(2)),
  )).flatten(),
)

#iteration-table(
  (
    (
      [1. Detection and baseline],
      [Error ≤ 1 pigeon/photo on RoverPi],
      [0.10 pigeons/photo on 48 images. The “always 1” baseline scores 0.83.],
    ),
    (
      [2. Distillation],
      [≥ 85% of the _teacher_ on the 80% most confident predictions],
      [89.84% for the distilled _student_ and 96.09% for the _teacher_, or 93.5% of the reference score.],
    ),
    (
      [2. Distillation],
      [≥ 2 macro-F1 points over the _student_ alone],
      [+4.9 points in paired _cross-validation_. −0.09 points on the _frozen test set_ (81.11% and 81.20%).],
    ),
    (
      [3. Mobile and OTA],
      [≤ 20 MB, under 2 s, _accuracy_ loss ≤ 2 points],
      [Version 0.1.0 on Android, 12.0 MB and a median of 121 ms. Classifier accuracy unchanged on the _frozen test set_ after float16 export.],
    ),
    (
      [4. Loop],
      [From user feedback to the served model],
      [Successful simulation on 16 December. Candidate 0.3.3 is rejected and version 0.3.2 stays active in testing. Cloud publication verified after a forced manual run. Mobile loop still to be validated.],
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
    bars([Counting error], [pigeons per photo, lower = better], 1.0, (
      ([“Always 1”], 0.83, [0.83], luma(160)),
      ([PIAF], 0.10, [0.10], blue),
      ([Limit], 1.0, [1.0], light),
    )),
    bars([Macro-F1 gain], [points over the _student_ alone], 5.0, (
      ([_Cross-val._], 4.9, [+4.9], blue),
      ([Frozen test], 0, [−0.09], rgb("#a31919")),
      ([Target], 2.0, [+2], light),
    )),
    bars([Mobile budget], [share of the limit, lower = better], 100, (
      ([Size], 60, [12 MB of 20], blue),
      ([Latency], 6.05, [121 ms of 2 s], blue),
      ([Limit], 100, [100%], light),
    )),
  ),
  caption: [Measured results against the objectives. Distillation gives a clear gain in _cross-validation_ and none on the frozen test set.],
)

== Interpreting the results

*Counting.* The detector does better than the simple baseline, but group photos contribute little to the average. On the two images with five or more pigeons, the mean error is 1.0. Group photos taken with a phone would allow a better assessment of counting errors.

*Classification.* Across five _folds_ and two _seeds_, logits alone give a 2.7-point gain in macro-F1, while logit and _feature_ distillation gives a 4.9-point gain, with all ten paired comparisons showing an improvement. The _frozen test set_ result remains almost identical between the _student_ trained alone and the distilled _student_. _Accuracy_ among retained answers rises from 87.0% to 91.7%, while _coverage_ drops from 81.9% to 75.6%. For the user, the distilled version gives correct answers more often when it makes a prediction, and abstains more frequently.

*Mobile.* The measurement is for release 0.1.0 with Android app 0.6.0, across two installations and 15 photos. Including detection and classification, the 90th percentile is 157 ms and the maximum is 215 ms. On these 15 photos, processing stays below the two-second limit. This test measures neither memory use nor battery consumption. It does not say what class of phone was used.


= Deliverable quality and contributions

== Code, configuration and checks

The technical deliverable brings together the pipeline and data declared in DVC, the Python inference package, the API, the infrastructure and _monitoring_ in the PIAF repository. The `uv.lock` files pin the Python dependencies. CI runs pre-commit checks and tests for each component. The API workflow also validates the schemas and builds the Docker image. The Compose files and environment examples describe the runtime configuration. Passwords and access tokens stay outside the repository.

- *Reproducing and explaining a training run.* Check `modelling/dvc.yaml`, `dvc.lock` and `params.yaml`, then the exported metrics. The MLflow identifier and _lineage_ link a version to its training run.
- *Checking distribution.* The API tests check compatibility with the app and version management. The post-publication check verifies loading and a prediction. The trial archive contains the comparison and publication decision.
- *Checking alerts.* The tests and simulator check the trigger threshold, the absence of duplicate requests and the isolation of the test model. They also check training and the version served by the API.

== Team contributions

- *Justin Gachet (P1).* Preparation and versioning of the RoverPi and iNaturalist datasets, data splitting, YOLO26n training and counting error measurement.
- *Jérémy Prin (P2).* Architecture comparison, distillation, LiteRT export and mobile integration. Repository CI, retraining workflow, training on a GPU VM and preparation of photos shared with user consent.
- *Ismail Mehmeti (P3).* API, cloud deployment, API CI, OTA release validation and synchronisation, storage configuration and access for retraining.
- *Jean-Nicolas Thurre (P4).* Telemetry specification, _dashboards_, _alerting rules_, simulator and verification of automatic triggering in the test environment.

== Review

*Objectives met.* On the RoverPi dataset, the mean error is 0.10 pigeons per photo, against a target of at most one pigeon. This dataset mainly contains photos of a single pigeon. On Android, the two models total 12 MB and process a photo in a median of 121 ms, below the limits of 20 MB and 2 s. Model updates over the Internet (OTA) have been tested in the app.

*Contribution of distillation.* On the 80% most confident predictions, the distilled _student_ retains 93.5% of the _teacher_'s _accuracy_, above the 85% target. It gains 4.9 macro-F1 points in _cross-validation_ over the same _student_ trained alone. On the _frozen test set_, the difference is −0.09 points. The objective of gaining two macro-F1 points on this test therefore remains to be met.

*Retraining loop.* A single correction does not trigger the alert. At least 30 reviewed birds and 20% corrections over seven days are needed. The weekly run checks for new data, even without an alert. On the phone, we still need to follow a photo shared with user consent and its correction through to the training data, then verify that the new model is loaded if the candidate is accepted.

== Personal conclusions

=== Justin Gachet

I enjoyed taking part in building a machine learning pipeline. For me, this project is a first step towards working as a data analyst. It helped me better understand the steps between obtaining data and deploying a model. I also discovered some concepts that I had not really covered during my bachelor's degree, such as distillation.

It was also quite nice to be able to test our model directly on a phone. It makes the project feel more concrete.

=== Jérémy Prin

I am finishing this project with a sense of satisfaction. I am very happy with the pipeline we built because it is complete: it goes from a photo taken on the phone all the way to publishing a new model. I was also surprised to see the models run so quickly on Android (a median of 121 ms); I was not expecting that level of performance. We still need to run the loop with a real user correction.

=== Ismail Mehmeti

This project helped me understand the work needed to make a model usable beyond training. For P3, I set up the API and cloud deployment, along with model version distribution and traceability. The configuration and access difficulties between services taught me to check each step with concrete tests. My main takeaway is that a model that performs well also needs to be distributed, updated and traced back to its origins. I am pleased to see this platform connected to the phone app.

=== Jean-Nicolas Thurre

This project gave me the chance to try setting up an advanced MLOps pipeline, particularly monitoring with Grafana, alerts with Prometheus and automated retraining with GitHub Actions. Building an API simulator showed me the value of developing your own testing tools for complex systems. I am happy to have contributed to the retraining loop and to have taken part in this project, both for its original topic and for the teamwork.
