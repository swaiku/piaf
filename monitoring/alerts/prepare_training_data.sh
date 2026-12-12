#!/usr/bin/env bash
# Run from modelling/ after syncing its environment and selecting the active release.
set -euo pipefail

if [[ "$OBSERVED_VERSION" == 0.0.0-sim* ]]; then
  [[ "$PIAF_TARGET" == test ]] || { echo "Simulator lots require target=test"; exit 1; }
fi

if [[ "$OBSERVED_VERSION" == 0.0.0-sim-auto-* ]]; then
  uv run --no-sync dvc pull data/interim/inat_crops data/processed/species/split.csv
  valid_fold=$(uv run --no-sync python -c 'import yaml; print(yaml.safe_load(open("params.yaml"))["classifier"]["valid_fold"])')
  uv sync --project ../monitoring/simulator --frozen --python 3.12
  uv run --project ../monitoring/simulator --no-sync python ../monitoring/simulator/automatic_training.py prepare \
    --version "$OBSERVED_VERSION" --output "$PIAF_OUTPUT" --modelling . --valid-fold "$valid_fold" \
    > "$PIAF_OUTPUT/automatic-input.json"
  export PIAF_IMAGE="$PIAF_OUTPUT/automatic-source/0.jpg"
  export PIAF_SIMULATOR_LOTS="$PIAF_OUTPUT"
  echo "PIAF_IMAGE=$PIAF_IMAGE" >> "$GITHUB_ENV"
  echo "PIAF_SIMULATOR_LOTS=$PIAF_OUTPUT" >> "$GITHUB_ENV"
fi
test -f "$PIAF_IMAGE"
uv run --no-sync dvc pull data/raw/app outputs/detector/best.pt outputs/detector/model.json outputs/teacher
if [[ -n "${SUPABASE_URL:-}" && "$OBSERVED_VERSION" != 0.0.0-sim-training-* && "$OBSERVED_VERSION" != 0.0.0-sim-auto-* ]]; then
  uv run --no-sync dvc repro --force --single-item download_app_photos
  uv run --no-sync dvc push download_app_photos
fi
if [[ "$OBSERVED_VERSION" == 0.0.0-sim-training-* || "$OBSERVED_VERSION" == 0.0.0-sim-auto-* ]]; then
  [[ "$PIAF_TARGET" == test ]] || { echo "Simulator lots require target=test"; exit 1; }
  [[ "$OBSERVED_VERSION" =~ ^0\.0\.0-sim-(training|auto)-[A-Za-z0-9-]+$ ]] || exit 1
  : "${PIAF_SIMULATOR_LOTS:?Set the shared lot directory for reviewed-photo runs}"
  uv run --no-sync python ../monitoring/simulator/training_lot.py install \
    "$PIAF_SIMULATOR_LOTS/$OBSERVED_VERSION" "$PIAF_OUTPUT/app-input" \
    --version "$OBSERVED_VERSION" --target test
  uv run --no-sync python - "$PIAF_OUTPUT/app-input" <<'PY'
import shutil, sys
# Replace the restored dataset: stale real photos/reports are not part of this lot.
shutil.rmtree("data/raw/app")
shutil.copytree(sys.argv[1], "data/raw/app")
PY
  # Record the imported snapshot before a later dvc pull; this does not force training.
  uv run --no-sync dvc commit --force download_app_photos
  uv run --no-sync dvc push download_app_photos
  cp "$PIAF_SIMULATOR_LOTS/$OBSERVED_VERSION/lot.json" "$PIAF_OUTPUT/simulator-lot.json"
fi
# A committed species review can change the crops even without a Supabase refresh.
uv run --no-sync dvc repro --single-item label_app_photos
uv run --no-sync dvc push label_app_photos
cp dvc.lock "$PIAF_OUTPUT/input.lock"
cp metrics/label_app_photos.json "$PIAF_OUTPUT/app-data.json"
