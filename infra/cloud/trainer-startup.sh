#!/usr/bin/env bash
# Startup script of the GPU VM created by train-on-gpu.sh: train distill_student, push it, stop.
set -uo pipefail
prefix=$(curl -fsS -H Metadata-Flavor:Google \
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/piaf-run-prefix)
log=/var/log/piaf-train.log
finish() {
  set +e # always reach the shutdown, even if the log upload fails
  gcloud storage cp "$log" "$prefix/train.log"
  shutdown -h now
}
trap finish EXIT
exec >"$log" 2>&1
set -ex

export HOME=/root UV_NO_SYNC=1 MLFLOW_TRACKING_URI=http://10.172.0.2:5001
# uv.lock pins the PyPI torch; let MLflow record the CUDA torch actually installed here instead.
export MLFLOW_UV_AUTO_DETECT=false
# export_student recomputes probs.npz on CPU within 1e-3; the L4's default TF32 convolutions exceed it.
export NVIDIA_TF32_OVERRIDE=0
nvidia-smi
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
mkdir -p /opt/piaf
gcloud storage cat "$prefix/code.tar" | tar -x -C /opt/piaf
cd /opt/piaf/modelling
gcloud storage cp "$prefix/input.lock" dvc.lock
uv sync --frozen --extra cu128
uv pip install pip # mlflow.pytorch.log_model calls pip to check the requirements
uv run python -c 'import torch; assert torch.cuda.is_available(), "No CUDA device"'
uv run dvc config --local core.no_scm true
uv run dvc pull data/interim/inat_crops data/processed/species/split.csv outputs/teacher data/interim/app_crops
uv run dvc repro --force --single-item distill_student
# Preserve the paid result before DVC publication, which can fail independently.
tar -cf /tmp/piaf-checkpoint.tar -C outputs distill
gcloud storage cp /tmp/piaf-checkpoint.tar "$prefix/checkpoint.tar"
gcloud storage cp dvc.lock "$prefix/dvc.lock"
gcloud storage cp metrics/train_student_distill.json "$prefix/train_student_distill.json"
echo ok | gcloud storage cp - "$prefix/checkpoint-ready"
uv run dvc push distill_student
echo ok | gcloud storage cp - "$prefix/done"
