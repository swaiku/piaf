#!/usr/bin/env bash
# Run the distill_student DVC stage on a temporary L4 Spot VM, then bring its outputs back here.
set -euo pipefail
: "${PIAF_LAUNCHER_CREDENTIALS:?}" "${GITHUB_RUN_ID:?}" "${GITHUB_RUN_ATTEMPT:?}" "${PIAF_GPU_BUDGET_FILE:?}"
[[ "${PIAF_CHECK_ONLY:-true}" == false ]] || { echo 'GPU training requires check_only=false'; exit 1; }

project=piaf-hesso-machledata
name="piaf-trainer-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
# piaf-trainer may only create objects under releases/ and runs/ in this bucket.
prefix="gs://$project-releases/runs/p4/$name"
root=$(git rev-parse --show-toplevel)

# The launcher identity only creates and deletes the VM; storage uses this host's own account.
launcher() {
  CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE="$PIAF_LAUNCHER_CREDENTIALS" \
    gcloud --quiet --project="$project" "$@"
}

git -C "$root" archive --format=tar HEAD | gcloud storage cp - "$prefix/code.tar"
# the lock this run trains on: the commit's, with the app photos the workflow just refreshed
gcloud storage cp "$root/modelling/dvc.lock" "$prefix/input.lock"
# This persistent fuse permits one new training, across targets, alerts and workflow retries.
# A failure never resets it: recover the checkpoint instead of spending another run.
(cd "$root/modelling" && uv run --no-sync python ../monitoring/alerts/model_iteration.py reserve-gpu "$PIAF_GPU_BUDGET_FILE")

zone=
for candidate in europe-west6-b europe-west6-c; do
  if launcher compute instances create "$name" --zone="$candidate" \
    --machine-type=g2-standard-4 --accelerator=type=nvidia-l4,count=1 \
    --provisioning-model=SPOT --instance-termination-action=DELETE --max-run-duration=3h \
    --image-project=deeplearning-platform-release --image-family=common-cu129-ubuntu-2204-nvidia-580 \
    --boot-disk-size=100GB --boot-disk-type=pd-balanced \
    --service-account="piaf-trainer@$project.iam.gserviceaccount.com" --scopes=cloud-platform \
    --metadata="piaf-run-prefix=$prefix" \
    --metadata-from-file="startup-script=$root/infra/cloud/trainer-startup.sh"; then
    zone=$candidate
    break
  fi
done
if [[ -z "$zone" ]]; then
  echo "::error::No L4 Spot capacity in europe-west6-b or europe-west6-c. The GPU slot stays consumed; inspect the launch before any retry."
  exit 1
fi
trap 'launcher compute instances delete "$name" --zone="$zone" >/dev/null 2>&1 || true' EXIT
echo "trainer=$name zone=$zone"

# Spot preemption or the 3 h limit deletes the VM; a failed script stops it without the marker.
until gcloud storage ls "$prefix/done" >/dev/null 2>&1; do
  status=$(launcher compute instances describe "$name" --zone="$zone" --format='value(status)' 2>/dev/null || echo DELETED)
  if [[ "$status" != PROVISIONING && "$status" != STAGING && "$status" != RUNNING ]]; then
    gcloud storage ls "$prefix/done" >/dev/null 2>&1 && break
    if gcloud storage ls "$prefix/checkpoint-ready" >/dev/null 2>&1; then
      echo '::warning::Training completed, but DVC upload failed. Recovering the paid checkpoint.'
      checkpoint=$(mktemp -d)
      gcloud storage cp "$prefix/checkpoint.tar" "$checkpoint/checkpoint.tar"
      tar -xf "$checkpoint/checkpoint.tar" -C "$checkpoint"
      # Replace the directory, never overwrite DVC cache-linked files in place.
      rm -rf "$root/modelling/outputs/distill"
      mv "$checkpoint/distill" "$root/modelling/outputs/distill"
      break
    fi
    gcloud storage cat "$prefix/train.log" 2>/dev/null | tail -n 100 || true
    echo "::error::Trainer VM $name ended ($status) before finishing. Do not retrain: inspect $prefix for recoverable outputs."
    exit 1
  fi
  sleep 30
done
# the VM uploads its log only when it shuts down, after the marker
gcloud storage cat "$prefix/train.log" 2>/dev/null | tail -n 30 || true

gcloud storage cp "$prefix/dvc.lock" "$root/modelling/dvc.lock"
gcloud storage cp "$prefix/train_student_distill.json" "$root/modelling/metrics/train_student_distill.json"
if [[ -n "${checkpoint:-}" ]]; then
  # Rebuild the local cache from the rescued weights so resume_run can retrieve it later.
  (cd "$root/modelling" && uv run --no-sync dvc commit --force distill_student)
  (cd "$root/modelling" && uv run --no-sync dvc push distill_student) || echo '::warning::DVC upload still unavailable; the workflow evidence retains the complete checkpoint.'
else
  (cd "$root/modelling" && uv run --no-sync dvc pull distill_student)
fi
