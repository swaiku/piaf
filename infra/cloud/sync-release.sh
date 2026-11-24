#!/usr/bin/env bash
set -euo pipefail

: "${PIAF_RELEASE_BUCKET:?Set the gs:// release bucket without a trailing slash}"
: "${PIAF_PUBLIC_API_URL:?Set the HTTPS public API base URL}"
[[ "$PIAF_RELEASE_BUCKET" == gs://* && "$PIAF_RELEASE_BUCKET" != */ ]]
mountpoint -q /srv/piaf
test -d /srv/piaf/api/releases
exec 9>/srv/piaf/api/.release-sync.lock
flock -n 9 || exit 0

staging=$(mktemp -d /srv/piaf/api/.sync-release.XXXXXX)
trap 'rm -rf -- "$staging"' EXIT
gcloud storage cp "$PIAF_RELEASE_BUCKET/current.json" "$staging/pointer.json"
version=$(python3 - "$staging/pointer.json" <<'PY'
import json
import re
import sys

document = json.load(open(sys.argv[1]))
version = document["version"]
if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+-]{0,127}", version):
    raise ValueError("Unsafe version in remote pointer")
print(version)
PY
)
gcloud storage cp --recursive "$PIAF_RELEASE_BUCKET/releases/$version" "$staging/"
test -d "$staging/$version"
# Re-read the approved pointer so a slow download cannot knowingly apply an older selection.
gcloud storage cp "$PIAF_RELEASE_BUCKET/current.json" "$staging/pointer-latest.json"
cmp --silent "$staging/pointer.json" "$staging/pointer-latest.json"
chown -R 10001:10001 "$staging"
chmod 0750 "$staging"
docker exec piaf-api /app/pigeon-api/.venv/bin/python -m pigeon_api.release_admin \
  --root /app/data/releases \
  --source "/app/data/$(basename "$staging")/$version" \
  --version "$version" --base-url "$PIAF_PUBLIC_API_URL"
