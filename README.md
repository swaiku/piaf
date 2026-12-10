<a id="readme-top"></a>

<!-- PROJECT SHIELDS -->
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]

<!-- PROJECT LOGO -->
<br />
<div align="center">
  <a href="https://github.com/swaiku/piaf">
    <img src="docs/images/logo.webp" alt="PIAF logo" width="280">
  </a>

<h3 align="center">PIAF</h3>

  <p align="center">
    Pigeon Image Analysis Framework: count the pigeons in a photo and name the species of each one.
    <br />
    <a href="#about-the-project"><strong>Explore the docs »</strong></a>
    <br />
    <br />
    <a href="docs/mobile-app.md">Mobile app spec</a>
    &middot;
    <a href="https://github.com/swaiku/piaf/issues/new">Report Bug</a>
    &middot;
    <a href="https://github.com/swaiku/piaf/issues/new">Request Feature</a>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#use-case">Use case</a></li>
        <li><a href="#advanced-topic-and-course-techniques">Advanced topic and course techniques</a></li>
        <li><a href="#models">Models</a></li>
        <li><a href="#architecture">Architecture</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#target-mlops-level">Target MLOps level</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li>
      <a href="#contributing">Contributing</a>
      <ul>
        <li><a href="#git-workflow-gitops">Git workflow (GitOps)</a></li>
        <li><a href="#conventions">Conventions</a></li>
      </ul>
    </li>
    <li><a href="#license">License</a></li>
    <li><a href="#team">Team</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

<!-- ABOUT THE PROJECT -->
## About The Project

Count the pigeons in a photo and name the species of each one. The models are small enough to run on a phone, they update over the air (OTA), and they improve every week from the corrections users make.

This is a project for the MachLeData (MLOps) course. The repository has no implementation yet. Each folder has a README that lists what to build, as checklists. The mobile app lives in a separate repository (see [docs/mobile-app.md](docs/mobile-app.md)). The two repositories share only the contracts in [contracts/](contracts/).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Use case

- Input: a photo, at most one every 10 seconds, taken by a user with their phone.
- Output: the number of pigeons, and for each one a species from four classes: `feral pigeon`, `wood pigeon`, `collared dove` and `other`.
- When confidence is low, the model answers `other` instead of guessing.
- Out of scope: plumage morphs, age, sex, rings and injuries. No dataset exists for them. They could come later.

### Advanced topic and course techniques

The main topic is model distillation (the "optimization of ML models" item in the course), applied to the species classifier: a large teacher trains a small student. The detector is not distilled. It comes with quantization, continual learning and a human in the loop.

| Technique | Where |
|---|---|
| Distillation | large teacher, lightweight student (`modelling/`) |
| Quantization | post-training quantization, then ONNX and LiteRT export (`modelling/`) |
| Continual learning | weekly retraining on corrected photos (`infra/`, `.github/`) |
| Human in the loop | user corrections, active selection of photos to relabel (`pigeon-api/`, `monitoring/`) |
| Monitoring and drift | phone telemetry, embedding drift (`monitoring/`) |
| Champion/challenger and rollback | promotion gate, one current release pointer, rollback to the previous release (`pigeon-api/`, `infra/`) |

### Models

These names are starting points, not decisions. We choose the final models by comparing candidates during iterations 1 and 2.

| Role | Proposal | Status |
|---|---|---|
| Detector (counting) | YOLO26n, fine-tuned, shipped as LiteRT float16 (5.1 MB) | decided (`modelling/README.md`) |
| Teacher (species) | DINOv2-base with a classification head | to be defined |
| Student (species) | EfficientNet-Lite0, distilled, shipped as LiteRT float16 (6.9 MB) | decided (`modelling/README.md`) |
| Experiment tracking | MLflow with a SQLite backend | decided |

### Architecture

```
                         ┌────────────────────────── cloud ──────────────────────────┐
 phone (app repository)  │                                                            │
 ┌──────────────────┐    │  pigeon-api  ──►  Cloud Storage (photos, releases)         │
 │ detector         │───►│  /telemetry /feedback /upload-url /models/latest           │
 │ classifier       │◄───│       │                                                    │
 │ telemetry        │    │       ▼                                                    │
 └──────────────────┘    │  SQLite (events)    ──► monitoring (Prometheus,            │
        ▲  OTA           │                          Grafana, Evidently)               │
        │                │       │ alert / signal                                     │
        │                │       ▼                                                    │
        └────────────────│  retraining (GitHub Actions + DVC)                         │
                         │   → challenger → promotion gate → release → current pointer│
                         └────────────────────────────────────────────────────────────┘
```

| Folder | Content | Owner |
|---|---|---|
| [modelling/](modelling/) | data, detector, teacher, student, distillation, quantization, evaluation | P1 and P2 |
| [pigeon-predictor/](pigeon-predictor/) | Python package that loads the models and predicts | P2 |
| [pigeon-api/](pigeon-api/) | cloud API (OTA models, telemetry, feedback) | P3 |
| [infra/](infra/) and [.github/](.github/) | Docker, cloud, CI/CD, retraining pipeline | P3 |
| [monitoring/](monitoring/) | metrics, drift, alerts, retraining triggers | P4 |
| [contracts/](contracts/) | model manifest, telemetry and feedback events | P3 and P4, reviewed by P2 |
| [reports/](reports/) | report (8 pages max) and slides | everyone |
| [docs/](docs/) | architecture notes, mobile app spec | P4 |

### Built With

[![Python][Python-shield]][Python-url]
[![uv][uv-shield]][uv-url]
[![PyTorch][PyTorch-shield]][PyTorch-url]
[![ONNX][ONNX-shield]][ONNX-url]
[![MLflow][MLflow-shield]][MLflow-url]
[![DVC][DVC-shield]][DVC-url]
[![Docker][Docker-shield]][Docker-url]
[![GitHub Actions][Actions-shield]][Actions-url]
[![Grafana][Grafana-shield]][Grafana-url]

The stack follows the proposals in [Models](#models). Some of it is still to be confirmed during the first iterations.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- GETTING STARTED -->
## Getting Started

The pipeline is not implemented yet, but the exploration notebooks are in [modelling/](modelling/). This section describes how to prepare your machine for development, and [modelling/README.md](modelling/README.md#setup-and-run) explains how to install and run the notebooks.

### Prerequisites

* Python 3.12
* [uv](https://docs.astral.sh/uv/)
  ```sh
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
* [pre-commit](https://pre-commit.com/)
  ```sh
  uv tool install pre-commit
  ```

### Installation

1. Clone the repo
   ```sh
   git clone git@github.com:swaiku/piaf.git
   cd piaf
   ```
2. Install the Git hooks (`ruff` and basic file checks run before every commit)
   ```sh
   pre-commit install
   ```
3. Branch from `develop` (see [Git workflow](#git-workflow-gitops))
   ```sh
   git switch develop
   git switch -c feat/<topic>
   ```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- USAGE -->
## Usage

Each folder has its own README with the checklist of what to build and how to use it:

* [modelling/](modelling/README.md): data, detector, teacher, student, distillation, quantization
* [pigeon-predictor/](pigeon-predictor/README.md): load the models and predict
* [pigeon-api/](pigeon-api/README.md): OTA models, telemetry, feedback
* [infra/](infra/README.md): Docker, cloud, CI/CD, retraining
* [monitoring/](monitoring/README.md): metrics, drift, alerts, privacy
* [contracts/](contracts/README.md): model manifest, telemetry and feedback events
* [docs/mobile-app.md](docs/mobile-app.md): mobile app spec

Usage examples will be added here once the first iteration lands.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- TARGET MLOPS LEVEL -->
## Target MLOps level

The course uses Microsoft's five-level scale.

- **Level 3, which we must reach:** reproducible training, central tracking, champion/challenger comparison, numbered releases with rollback, and traceability from a prediction to its model, commit and data.
- **Level 4, which we demonstrate once:** a closed loop. A user correction triggers retraining, the challenger passes the promotion gate, the release reaches a phone over the air, and live metrics either confirm it or trigger a rollback.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ROADMAP -->
## Roadmap

Every target is a proposal. The numbers are to be set once we have measurements.

- [x] **Iteration 1**: fine-tuned detector and a standalone classifier
    - Counting: mean error at most 1 pigeon per image on the RoverPi test set. Measured: **0.10** on the 48 test photos (`modelling/metrics/eval_detector.json`)
    - Species: the student alone reaches 81.2% macro-F1 on the frozen test set (`modelling/metrics/eval_classifier.json`)
- [x] **Iteration 2**: distillation (validated by P2, release 0.3.0)
    - Metric: accuracy on the 80% of photos where the model is most confident (top probability), computed for the teacher and the student on the same frozen test set
    - The distilled student reaches at least 85% of the teacher's value on this metric (90% as a stretch goal), and beats the same student trained alone by at least 2 points of macro-F1
    - Frozen test set (one run): **93.5% of the teacher** (stretch goal reached). Macro-F1 equal to the student alone (−0.1 point): this criterion is not met on the single test run
    - Cross-validation (5 folds × 2 seeds, paired): logits and feature distillation beat the student alone by **+4.9 points of macro-F1** (10/10 runs) and +5.8 of top-80% accuracy. One test run on 160 crops is about 3 points of noise (see `modelling/README.md`)
- [x] **Iteration 3**: quantization, release, OTA
    - Models at most 20 MB in total, at most 2 s per photo on a phone, at most 2 points of accuracy lost
    - float16 release of **12.0 MB**, median **121 ms** per photo on an Android phone (app 0.6.0), the same class as PyTorch on every crop (see `modelling/README.md`). The app downloads it over the air from pigeon-api
- [ ] **Iteration 4**: monitoring and closed loop
    - A user correction triggers retraining, the challenger passes the promotion gate and becomes the current release, end to end
    - The loop runs (alert, GPU retraining, gate, publication, also every week), but no real candidate has passed the gate yet: it needs more data, starting with annotated phone photos

### Open decisions

- [x] GPU for training: a temporary Compute Engine L4 Spot VM per run (`infra/cloud/train-on-gpu.sh`).
- [x] Google Cloud service for the API: the Compute Engine VM `piaf-platform` with a persistent disk, behind Caddy in HTTPS on its IP (no domain name).
- [x] Who writes the distillation loop: P2, in PyTorch, for the species classifier only (`modelling/src/scripts/train_student.py`). The detector is not distilled, so Ultralytics having no soft-label distillation does not matter. The phone and the training crops use the same fine-tuned YOLO26n (see `contracts/README.md`); the generic COCO detector only makes pseudo-labels for its training.
- [ ] Where corrections come from during development, since we will have few or no real users (see the traffic simulator in `monitoring/`).

See the [open issues](https://github.com/swaiku/piaf/issues) for a full list of proposed features (and known issues).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTRIBUTING -->
## Contributing

Contributions are what make a team project work. Any contribution you make is **greatly appreciated**.

1. Branch from `develop` (`git switch -c feat/<topic>`)
2. Commit your changes (`git commit -m '✨ Add detector'`)
3. Push to the branch (`git push origin feat/<topic>`)
4. Open a Pull Request against `develop`

### Git workflow (GitOps)

Git is the source of truth: everything changes through a pull request, and CI/CD deploys from the branches.

- `main`: production, always stable. Each merge is a release, tagged `vX.Y.Z`.
- `develop`: integration, always green in CI.
- `feat/<topic>`, `fix/<topic>`, `chore/<topic>`, `docs/<topic>`: branch from `develop`, merge back into `develop` (squash).
- `hotfix/<topic>`: branch from `main`, merge into `main` and then `develop`.

`main` and `develop` are protected: no direct push, no force push, a pull request with one approval and a green CI. Commit messages use [gitmoji](https://gitmoji.dev/) (for example `✨ Add detector`, `🐛 Fix crop size`).

### Conventions

- One monorepo, one folder per component, one README per folder.
- `uv` and Python 3.12. `ruff` and `pytest` run in CI.
- `pre-commit` runs `ruff` and basic file checks before every commit (config in `.pre-commit-config.yaml`). CI runs the same hooks.
- Data and models go in DVC, never in Git.
- Notebooks are numbered in order and turned into scripts before they enter the pipeline, as in the course example.
- No secrets in the repository. Configuration comes from environment variables.
- User photos are stored only with explicit consent (see [monitoring/README.md](monitoring/README.md#privacy)).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- LICENSE -->
## License

No license has been chosen yet. This is a course project.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- TEAM -->
## Team

Each person owns one block end to end, which also shows each member's contribution (a grading criterion for the report). We should rebalance after the first two weeks, based on the real workload.

| | Member | Role | Main deliverables |
|---|---|---|---|
| P1 | [OyoHush](https://github.com/OyoHush) | Data and detection (counting) | versioned datasets (DVC), fine-tuned detector, counting evaluation, frozen test set |
| P2 | [Swaiku](https://github.com/Swaiku) | Classification, distillation, release | teacher, student, distillation, quantization, ONNX/LiteRT export, `pigeon-predictor`, release builds |
| P3 | [ismaboyyy](https://github.com/ismaboyyy) | Platform: API, cloud, CI/CD, OTA | `pigeon-api`, Docker, cloud deployment, release registry and current release pointer, automated retraining pipeline |
| P4 | [SantaHey](https://github.com/SantaHey) | Monitoring, feedback loop, app | telemetry, Grafana, drift, alerts, active selection, mobile app spec and follow-up |

Interfaces to write down before anyone codes:

- P2 and P3: the release format and the manifest (`contracts/`).
- P3 and P4: the telemetry and feedback events (`contracts/`).
- P1 and P2: the crop format and the classifier training sets.
- P4 and P1: how user corrections become new versioned data.

Project link: [https://github.com/swaiku/piaf](https://github.com/swaiku/piaf)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

* MachLeData (MLOps) course, MSE TSM
* [Best-README-Template](https://github.com/othneildrew/Best-README-Template)
* [Ultralytics YOLO](https://docs.ultralytics.com/)
* [DINOv2](https://github.com/facebookresearch/dinov2)
* [gitmoji](https://gitmoji.dev/)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
[contributors-shield]: https://img.shields.io/github/contributors/swaiku/piaf.svg?style=for-the-badge
[contributors-url]: https://github.com/swaiku/piaf/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/swaiku/piaf.svg?style=for-the-badge
[forks-url]: https://github.com/swaiku/piaf/network/members
[stars-shield]: https://img.shields.io/github/stars/swaiku/piaf.svg?style=for-the-badge
[stars-url]: https://github.com/swaiku/piaf/stargazers
[issues-shield]: https://img.shields.io/github/issues/swaiku/piaf.svg?style=for-the-badge
[issues-url]: https://github.com/swaiku/piaf/issues
[Python-shield]: https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white
[Python-url]: https://www.python.org/
[uv-shield]: https://img.shields.io/badge/uv-DE5FE9?style=for-the-badge&logo=uv&logoColor=white
[uv-url]: https://docs.astral.sh/uv/
[PyTorch-shield]: https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white
[PyTorch-url]: https://pytorch.org/
[ONNX-shield]: https://img.shields.io/badge/ONNX-005CED?style=for-the-badge&logo=onnx&logoColor=white
[ONNX-url]: https://onnx.ai/
[MLflow-shield]: https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white
[MLflow-url]: https://mlflow.org/
[DVC-shield]: https://img.shields.io/badge/DVC-945DD6?style=for-the-badge&logo=dvc&logoColor=white
[DVC-url]: https://dvc.org/
[Docker-shield]: https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white
[Docker-url]: https://www.docker.com/
[Actions-shield]: https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white
[Actions-url]: https://github.com/features/actions
[Grafana-shield]: https://img.shields.io/badge/Grafana-F46800?style=for-the-badge&logo=grafana&logoColor=white
[Grafana-url]: https://grafana.com/
