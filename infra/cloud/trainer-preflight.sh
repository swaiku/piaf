#!/usr/bin/env bash
set -euo pipefail
trap 'echo PIAF_PREFLIGHT_FAILED' ERR

if ! command -v python3 >/dev/null; then
  apt-get update -qq
  apt-get install -y -qq python3
fi

python3 - <<'PY'
import json
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen


def metadata(path):
    request = Request(
        "http://metadata.google.internal/computeMetadata/v1/" + path,
        headers={"Metadata-Flavor": "Google"},
    )
    with urlopen(request, timeout=10) as response:
        return response.read().decode()


mode = metadata("instance/attributes/piaf-preflight-mode")
assert mode in {"allowed", "blocked"}, mode
mlflow = "http://10.172.0.2:5001/health"
if mode == "blocked":
    try:
        with urlopen(mlflow, timeout=10) as response:
            raise AssertionError("MLflow reachable from the unauthorized test VM")
    except HTTPError as error:
        raise AssertionError("MLflow returned HTTP: network access was not blocked") from error
    except (URLError, TimeoutError):
        print("OK — MLflow network access blocked for the unauthorized test VM")
else:
    email = metadata("instance/service-accounts/default/email").strip()
    assert email == "piaf-trainer@piaf-hesso-machledata.iam.gserviceaccount.com", email
    with urlopen(mlflow, timeout=10) as response:
        assert response.status == 200
        assert response.read().strip() == b"OK"
    print("OK — MLflow reachable from piaf-trainer")

    token = json.loads(metadata("instance/service-accounts/default/token"))["access_token"]
    run_id = metadata("instance/attributes/piaf-preflight-run").strip()
    assert re.fullmatch(r"[0-9]{14}", run_id), "Invalid preflight run ID"

    def storage(bucket, name, data=None, generation=None):
        headers = {"Authorization": "Bearer " + token}
        if data is None:
            url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{quote(name, safe='')}?alt=media"
        else:
            parameters = {"uploadType": "media", "name": name, "ifGenerationMatch": generation}
            url = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?{urlencode(parameters)}"
            headers["Content-Type"] = "text/plain"
        with urlopen(Request(url, data=data, headers=headers), timeout=30) as response:
            return response.read()

    releases = "piaf-hesso-machledata-releases"
    pointer = json.loads(storage(releases, "current.json"))
    assert isinstance(pointer["version"], str)
    manifest = json.loads(storage(releases, "releases/0.1.0/manifest.json"))
    assert manifest["version"] == "0.1.0"
    print("OK — approved pointer and release manifest readable")

    dvc = "piaf-hesso-machledata-dvc"
    index = json.loads(storage(dvc, "files/md5/dd/4f2ff8cdd2641fa1b5dab28397cc25.dir"))
    assert any(entry["relpath"] == "0.1.0/detector.tflite" for entry in index)
    print("OK — DVC release index readable")

    name = f"runs/preflight/{run_id}.txt"
    content = b"PIAF trainer permission check; no model or pointer modified.\n"
    for bucket in (dvc, releases):
        storage(bucket, name, data=content, generation=0)
        assert storage(bucket, name) == content
        # Matching the generation isolates the overwrite permission check from preconditions.
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{quote(name, safe='')}"
        with urlopen(Request(url, headers={"Authorization": "Bearer " + token}), timeout=30) as response:
            generation = json.load(response)["generation"]
        try:
            storage(bucket, name, data=content, generation=generation)
        except HTTPError as error:
            assert error.code == 403, error.code
        else:
            raise AssertionError("Trainer unexpectedly has overwrite permission")
        print(f"OK — gs://{bucket}/{name}: create/read allowed, overwrite denied")
PY

echo PIAF_PREFLIGHT_SUCCESS
