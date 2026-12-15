#!/usr/bin/env bash
# Run the distill_student DVC stage on a temporary L4 Spot VM, then bring its outputs back here.
set -euo pipefail
: "${PIAF_LAUNCHER_CREDENTIALS:?}" "${GITHUB_RUN_ID:?}" "${GITHUB_RUN_ATTEMPT:?}"

project=piaf-hesso-machledata
name="piaf-trainer-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
max_duration=${PIAF_TRAINER_MAX_DURATION:-3h}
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

zone=
create_error=$(mktemp)
trainer_zones=(europe-west6-b europe-west6-c)
cleanup() {
  # A timed-out create can still have created the VM: clean both possible zones.
  for cleanup_zone in "${trainer_zones[@]}"; do
    launcher compute instances delete "$name" --zone="$cleanup_zone" >/dev/null 2>&1 || true
  done
  rm -f -- "$create_error"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for candidate in "${trainer_zones[@]}"; do
  if launcher compute instances create "$name" --zone="$candidate" \
    --machine-type=g2-standard-4 --accelerator=type=nvidia-l4,count=1 \
    --provisioning-model=SPOT --instance-termination-action=DELETE --max-run-duration="$max_duration" \
    --image-project=deeplearning-platform-release --image-family=common-cu129-ubuntu-2204-nvidia-580 \
    --boot-disk-size=100GB --boot-disk-type=pd-balanced \
    --service-account="piaf-trainer@$project.iam.gserviceaccount.com" --scopes=cloud-platform \
    --metadata="piaf-run-prefix=$prefix" \
    --metadata-from-file="startup-script=$root/infra/cloud/trainer-startup.sh" 2>"$create_error"; then
    cat "$create_error" >&2
    zone=$candidate
    break
  fi
  cat "$create_error" >&2
  status=$(launcher compute instances describe "$name" --zone="$candidate" --format='value(status)' 2>/dev/null || true)
  if [[ "$status" == PROVISIONING || "$status" == STAGING || "$status" == RUNNING ]]; then
    zone=$candidate
    break
  fi
  if ! grep -q 'RESOURCE_POOL_EXHAUSTED' "$create_error"; then
    echo "::error::VM creation failed for a reason other than capacity; no second GPU launch attempted."
    exit 1
  fi
done
if [[ -z "$zone" ]]; then
  echo "::error::No L4 Spot capacity in europe-west6-b or europe-west6-c; rerun later."
  exit 1
fi
echo "trainer=$name zone=$zone"

# Preemption or the configured duration deletes the VM; a failed script stops it without the marker.
until gcloud storage ls "$prefix/done" >/dev/null 2>&1; do
  status=$(launcher compute instances describe "$name" --zone="$zone" --format='value(status)' 2>/dev/null || echo DELETED)
  if [[ "$status" != PROVISIONING && "$status" != STAGING && "$status" != RUNNING ]]; then
    gcloud storage ls "$prefix/done" >/dev/null 2>&1 && break
    gcloud storage cat "$prefix/train.log" 2>/dev/null | tail -n 100 || true
    echo "::error::Trainer VM $name ended ($status) before finishing; rerun the workflow."
    exit 1
  fi
  sleep 30
done
# the VM uploads its log only when it shuts down, after the marker
gcloud storage cat "$prefix/train.log" 2>/dev/null | tail -n 30 || true

gcloud storage cp "$prefix/dvc.lock" "$root/modelling/dvc.lock"
gcloud storage cp "$prefix/train_student_distill.json" "$root/modelling/metrics/train_student_distill.json"
(cd "$root/modelling" && uv run --no-sync dvc pull distill_student)
