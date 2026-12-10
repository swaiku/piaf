# infra/

Docker, cloud, CI/CD and automatic retraining. Owner: P3, with P4 for the monitoring part.

MLflow is running on a Compute Engine VM with persistent SQLite metadata and GCS
artifacts. Its Dockerfile and Compose configuration are in `docker/`; deployment,
SSH access, storage checks and VM stop/start commands are in
[cloud/README.md](cloud/README.md). The API, CI/CD, backups and retraining remain
to implement. Compose currently starts MLflow only.

```
infra/
├─ docker/   local development docker-compose: API with SQLite, MLflow, Prometheus, Grafana, a local storage emulator
└─ cloud/    description of the deployment (resources, variables, secrets)
.github/workflows/   CI/CD pipelines (see below)
```

## Course requirements covered here

- Cloud deployment: the API in a container, a Cloud Storage bucket, a SQLite database and the retraining job.
- Automated training and fine-tuning: a workflow that runs `dvc repro` when needed.
- Monitoring: a Prometheus and Grafana stack deployed with the API.

## To do

### Local environment
- [ ] A `docker-compose` that starts everything with one command: API with SQLite, MLflow, Prometheus, Grafana and a local storage emulator (MinIO or the GCS emulator).
- [x] A `.env.example` with every variable and no secrets (`infra/docker/`, `pigeon-api/`, `modelling/`, `infra/cloud/release-sync.env.example`).

### Cloud
- [x] Host on Google Cloud: decided, a Compute Engine VM with a persistent disk (`cloud/README.md`). SQLite is a file, and the container filesystem on Cloud Run is ephemeral, so either run the API on a Compute Engine VM with a persistent disk, or keep Cloud Run and replicate the database to Cloud Storage (Litestream). Decide which.
- [x] Create the MLflow artifact bucket and Docker image repository.
- [ ] Create storage for versioned data, releases and consented uploads.
- [x] Deploy the API and its SQLite file, with HTTPS. No domain name, by decision: the API answers on the VM's IP.
- [x] Deploy MLflow with persistent SQLite and GCS artifacts; access through SSH tunnels.
- ~~Implement and verify SQLite backups and restoration.~~ Dropped: not needed for this project.
- [x] Training runs on a Google Cloud GPU: a temporary L4 Spot VM per run (`cloud/train-on-gpu.sh`). (Vertex AI custom jobs, or a Compute Engine GPU VM). New projects often have no GPU quota, so request it early, and check the credits.
- [x] Manage secrets (Cloud Storage credentials, MLflow credentials, API keys) through the repository's secrets, not in code.

### GitHub Actions workflows (`.github/workflows/`)
- [x] `ci.yml`: the pre-commit hooks on the files a PR changes. pytest runs per component (`api.yml`, `predictor.yml`, `modelling.yml`, `monitoring.yml`); `api.yml` also validates the `contracts/` schemas and builds the Docker image.
- [x] `data-checks.yml`: data quality checks on the species data (corrupt images, duplicates, leaks between splits, class imbalance), on the self-hosted runner that has the DVC data. The detection checks stay local: their DINOv2 near-copy search is too slow on that CPU runner.
- [x] Retraining, in `model-iteration.yml`: every Monday (cron) and on a signal (`workflow_dispatch`, called by an alert from `monitoring/`). On cloud it first fetches the new consented app photos and labels them (`download_app_photos`, `label_app_photos`, secrets `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` of the `cloud` environment); the lock it used, which differs from the commit only in these two stages, goes to the GPU VM and into the evidence. It distills on the GPU VM and exports with `dvc repro`, only when the classifier's training data (`split.csv`, crops, the teacher-labelled app crops) differs from the active release's `lineage.json`; otherwise it stops before `dvc pull` (`force` overrides). The run always ends green: a refused or failed candidate is an outcome, written to the run summary and to `outcome.txt` in the evidence, with a warning when a step failed.
- [x] The promotion gate, described below, in the same workflow (`monitoring/alerts/model_iteration.py`).
- [x] Publication, in the same workflow: models and manifest to the bucket, then the current release pointer, with a check that the API serves it.
- [ ] `rollback.yml`: restores the current release pointer to a previous version.

### Promotion gate (champion/challenger)
A new model ships only if it beats the current model on the frozen test set.
- [x] Define the rules (`comparison_checks` in `monitoring/alerts/model_iteration.py`): the same evaluation inputs, macro-F1 not lower, counting error not higher, size not larger, and under 2 s per photo (worst of three runs). Precision when it answers and coverage are not checked.
- [x] Output: publish or reject, with `comparison.json` (both models' metrics and each check) in the run's evidence artifact.

### Release lifecycle
1. Evaluate the candidate against the current model on the frozen test set.
2. After validation, publish an immutable numbered release and update one current
   release pointer. There are no stable/canary channels.
3. Monitor by model version; roll back the pointer if needed. A newly trained model
   does not automatically become the current release.

### Traceability
- [x] Each release references the commit, the DVC data revision and the MLflow run (`lineage.json` next to the manifest, written by `build_release`).
- [x] Check that we can go from a prediction on a phone (which reports its `model_version`) back to the data that trained that model.
