# Piaf

Count the pigeons in a photo and name the species of each one. The models are small enough to run on a phone, they update over the air (OTA), and they improve every week from the corrections users make.

This is a project for the MachLeData (MLOps) course. The repository has no implementation yet. Each folder has a README that lists what to build, as checklists. The mobile app lives in a separate repository (see [docs/mobile-app.md](docs/mobile-app.md)). The two repositories share only the contracts in [contracts/](contracts/).

## Use case

- Input: a photo, at most one every 10 seconds, probably from a fixed camera.
- Output: the number of pigeons, and for each one a species from four classes: `feral pigeon`, `wood pigeon`, `collared dove` and `other`.
- When confidence is low, the model answers `other` instead of guessing.
- Out of scope: plumage morphs, age, sex, rings and injuries. No dataset exists for them. They could come later.

## Advanced topic and course techniques

The main topic is model distillation (the "optimization of ML models" item in the course). It comes with quantization, continual learning and a human in the loop.

| Technique | Where |
|---|---|
| Distillation | large teacher, lightweight student (`modelling/`) |
| Quantization | post-training quantization, then ONNX and TFLite export (`modelling/`) |
| Continual learning | weekly retraining on corrected photos (`infra/`, `.github/`) |
| Human in the loop | user corrections, active selection of photos to relabel (`pigeon-api/`, `monitoring/`) |
| Monitoring and drift | phone telemetry, embedding drift (`monitoring/`) |
| Canary and A/B | `stable` and `canary` channels, champion/challenger gate (`pigeon-api/`, `infra/`) |

## Models (proposed, to be defined)

These names are starting points, not decisions. We choose the final models by comparing candidates during iterations 1 and 2.

| Role | Proposal | Status |
|---|---|---|
| Detector (counting) | YOLO26n | to be defined |
| Teacher (species) | DINOv2-base with a classification head | to be defined |
| Student (species) | EfficientNet-Lite0 or MobileNetV3-Large | to be defined |
| Experiment tracking | MLflow with a SQLite backend | decided |

## Architecture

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
                         │   → challenger → promotion gate → release → canary         │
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

## Team split

Names go in the blanks. Each person owns one block end to end, which also shows each member's contribution (a grading criterion for the report). We should rebalance after the first two weeks, based on the real workload.

| | Role | Main deliverables |
|---|---|---|
| P1: ........ | Data and detection (counting) | versioned datasets (DVC), fine-tuned detector, counting evaluation, frozen test set |
| P2: ........ | Classification, distillation, release | teacher, student, distillation, quantization, ONNX/TFLite export, `pigeon-predictor`, release builds |
| P3: ........ | Platform: API, cloud, CI/CD, OTA | `pigeon-api`, Docker, cloud deployment, release registry and channels, automated retraining pipeline |
| P4: ........ | Monitoring, feedback loop, app | telemetry, Grafana, drift, alerts, active selection, mobile app spec and follow-up |

Interfaces to write down before anyone codes:

- P2 and P3: the release format and the manifest (`contracts/`).
- P3 and P4: the telemetry and feedback events (`contracts/`).
- P1 and P2: the crop format and the classifier training sets.
- P4 and P1: how user corrections become new versioned data.

## Git workflow (GitOps)

Git is the single source of truth. Code, configuration, pipelines and infrastructure all change through a pull request, and CI/CD deploys from the branches, never by hand.

| Branch | Role | Deploys to |
|---|---|---|
| `main` | Production. Always stable and releasable. Each merge is a release, tagged `vX.Y.Z`. | production (`stable` channel) |
| `develop` | Integration. Collects finished features and is always green in CI. | staging (`canary` channel) |
| `feat/<topic>` | New feature. Branches from `develop`, merges back into `develop`. | none |
| `fix/<topic>` | Bug fix. Branches from `develop`, merges back into `develop`. | none |
| `hotfix/<topic>` | Urgent production fix. Branches from `main`, merges into `main` and then into `develop`. | production |
| `release/vX.Y.Z` | Optional stabilization before a release. Branches from `develop`, merges into `main` and `develop`. | staging |
| `chore/`, `docs/`, `exp/` | Maintenance, documentation, experiments. Branch from `develop`. | none |

```
main     ●───────────────●──────────────●   (tags v1.0.0, v1.1.0, ...)
          \             / \            /
develop    ●──●────●──●────●──●──●────●
              \  /     \  /
feat/x         ●●       ●●  feat/y
```

Rules:

- No direct push to `main` or `develop`. Everything goes through a pull request.
- A pull request needs one review from another team member and a green CI (`ruff`, `pytest`, `pre-commit`).
- Merge `feat/*` and `fix/*` into `develop` with a squash merge, to keep the history linear. Merge `develop` and `release/*` into `main` with a merge commit, so the release stays traceable.
- Delete a branch once it is merged.
- Branch names are lowercase with hyphens, for example `feat/detector-finetune`.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`.
- Data and model versions are tracked with DVC. The `.dvc` pointer files travel with the code in the same pull request, so a commit always matches its data and models.
- Retraining runs open a pull request against `develop`. A promotion to production goes through `develop` then `main` like any other change.

Branch protection must be enabled on GitHub (Settings, Branches) for `main` and `develop`: require a pull request, one approval, passing status checks, and block force pushes.

## Target MLOps level

The course uses Microsoft's five-level scale.

- Level 3, which we must reach: reproducible training, central tracking, champion/challenger comparison, canary releases, and traceability from a prediction to its model, commit and data.
- Level 4, which we demonstrate once: a closed loop. A user correction triggers retraining, the challenger passes the promotion gate, the release reaches a phone over the air, and live metrics either confirm it or trigger a rollback.

## Iterations and SMART goals (proposals to validate)

| Iteration | Content | Measurable goal |
|---|---|---|
| 1 | fine-tuned detector and a standalone classifier | counting: mean error at most 1 pigeon per image on the RoverPi test set; species: to be measured |
| 2 | distillation | the student reaches at least 90% of the teacher's score, answering on at least 80% of photos |
| 3 | quantization, release, OTA | models at most 20 MB in total, at most 2 s per photo on a phone, at most 2 points of accuracy lost |
| 4 | monitoring and closed loop | a user correction triggers retraining and a canary release, end to end and automatically |

Every target is a proposal. The numbers are to be set once we have measurements.

## Conventions

- One monorepo, one folder per component, one README per folder.
- `uv` and Python 3.12. `ruff` and `pytest` run in CI.
- `pre-commit` runs `ruff` and basic file checks before every commit (config in `.pre-commit-config.yaml`). Install it once with `pre-commit install`. CI runs the same hooks.
- Data and models go in DVC, never in Git.
- Notebooks are numbered in order and turned into scripts before they enter the pipeline, as in the course example.
- Branches and pull requests follow the GitOps workflow below.
- No secrets in the repository. Configuration comes from environment variables.
- User photos are stored only with explicit consent (see [monitoring/README.md](monitoring/README.md#privacy)).

## Open decisions

- [ ] GPU for training: on Google Cloud (Vertex AI or a Compute Engine GPU VM). Check GPU quota and credits first.
- [ ] Google Cloud service for the API: a Compute Engine VM with a persistent disk, or Cloud Run (see the SQLite note in `infra/README.md`).
- [ ] Who writes the distillation loop. As far as we know, Ultralytics has no soft-label distillation.
- [ ] Where corrections come from during development, since we will have few or no real users (see the traffic simulator in `monitoring/`).
