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
- [ ] A `.env.example` with every variable and no secrets.

### Cloud
- [ ] Host on Google Cloud. SQLite is a file, and the container filesystem on Cloud Run is ephemeral, so either run the API on a Compute Engine VM with a persistent disk, or keep Cloud Run and replicate the database to Cloud Storage (Litestream). Decide which.
- [x] Create the MLflow artifact bucket and Docker image repository.
- [ ] Create storage for versioned data, releases and consented uploads.
- [ ] Deploy the API and its SQLite file, with a domain and HTTPS.
- [x] Deploy MLflow with persistent SQLite and GCS artifacts; access through SSH tunnels.
- [ ] Implement and verify SQLite backups and restoration.
- [ ] Training runs on a Google Cloud GPU (Vertex AI custom jobs, or a Compute Engine GPU VM). New projects often have no GPU quota, so request it early, and check the credits.
- [ ] Manage secrets (Cloud Storage credentials, MLflow credentials, API keys) through the repository's secrets, not in code.

### GitHub Actions workflows (`.github/workflows/`)
- [ ] `ci.yml`: the pre-commit hooks (ruff and file checks), pytest, validation of the `contracts/` schemas, Docker image build.
- [ ] `data-checks.yml`: data quality checks (corrupt images, class imbalance).
- [ ] `retrain.yml`: runs every week (cron) and on a signal (`workflow_dispatch`, called by an alert from `monitoring/`). It runs `dvc repro`.
- [ ] `promote.yml`: the promotion gate, described below.
- [ ] `release.yml`: publishes models and manifest and updates the current release pointer.
- [ ] `rollback.yml`: restores the current release pointer to a previous version.

### Promotion gate (champion/challenger)
A new model ships only if it beats the current model on the frozen test set.
- [ ] Define the rules: the challenger must not be worse on counting, species accuracy or precision when it answers, and coverage must not drop.
- [ ] Output: publish or reject, with a readable report (a champion and challenger table).

### Release lifecycle
1. Evaluate the candidate against the current model on the frozen test set.
2. After validation, publish an immutable numbered release and update one current
   release pointer. There are no stable/canary channels.
3. Monitor by model version; roll back the pointer if needed. A newly trained model
   does not automatically become the current release.

### Traceability
- [ ] Each release references the commit, the DVC data revision and the MLflow run (the manifest's `lineage` field).
- [ ] Check that we can go from a prediction on a phone (which reports its `model_version`) back to the data that trained that model.
