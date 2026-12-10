"""Generate deliberately invalid inference files for distribution testing only."""

import argparse
import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

from pigeon_api.releases import Releases

VERSION = "0.0.0-test.1"


def check_test_version(version):
    if not re.fullmatch(r"0\.0\.0-test\.[1-9][0-9]*", version):
        raise ValueError("Only 0.0.0-test.N fixture versions are allowed")


def select(root, version):
    """Validate a complete fixture before atomically changing the current pointer."""
    check_test_version(version)
    root = Path(root)
    schemas = Path(__file__).parent / "contracts"
    if not schemas.exists():
        schemas = Path(__file__).resolve().parents[3] / "contracts"
    schema = json.loads((schemas / "model-manifest.schema.json").read_text())
    Releases(root, schema, allow_test=True).select(version)


def generate(root, base_url, version=VERSION, *, activate=True):
    check_test_version(version)
    parsed = urlparse(base_url)
    if parsed.scheme != "https" or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("Use an absolute HTTPS API base URL without query or fragment")
    root = Path(root)
    folder = root / version
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "TEST_ONLY").write_text("NOT A REAL MODEL. NEVER USE FOR INFERENCE.\n")
    files = []
    for role in ("detector", "classifier"):
        name = f"{role}.tflite"
        content = f"PIAF TEST ONLY: {version} {role}. Not a valid TFLite model.\n".encode()
        (folder / name).write_bytes(content)
        files.append(
            {
                "name": name,
                "role": role,
                "format": "litert",
                "url": f"{base_url.rstrip('/')}/releases/{version}/{name}",
                "sha256": hashlib.sha256(content).hexdigest(),
                "size_bytes": len(content),
            }
        )
    manifest = {
        "schema_version": "1.0.0",
        "version": version,
        "created_at": datetime.now(UTC).isoformat(),
        "min_app_version": "0.3.0",
        "files": files,
        "classes": ["feral pigeon", "wood pigeon", "collared dove", "other"],
        "input": {
            role: {
                "width_px": size,
                "height_px": size,
                "color_space": "RGB",
                "normalization": {"scale": 1 / 255, "mean": [0, 0, 0], "std": [1, 1, 1]},
            }
            for role, size in (("detector", 512), ("classifier", 224))
        },
        "thresholds": {"detection": 0.5, "abstention": 0.6},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if activate:
        select(root, version)
    return manifest


def publish_and_verify(root, version):
    """Switch the test API to a fixture and verify its manifest and downloads."""
    import fcntl

    if (
        os.environ.get("PIAF_API_KEY") != "piaf-review-test"
        or os.environ.get("PIAF_ALLOW_TEST_RELEASES") != "1"
    ):
        raise ValueError("This command requires the isolated PIAF review API")
    check_test_version(version)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _publish_and_verify(root, version)


def _publish_and_verify(root, version):
    pointer = root / "current.json"
    previous = pointer.read_bytes() if pointer.exists() else None
    if not (root / version).exists():
        generate(root, "https://piaf-review.invalid", version, activate=False)
    select(root, version)
    try:
        api = "http://127.0.0.1:8000"
        with urlopen(f"{api}/models/latest?app_version=0.3.0", timeout=10) as response:
            manifest = json.load(response)
        if manifest["version"] != version:
            raise ValueError("API returned a different version")
        for artifact in manifest["files"]:
            path = urlparse(artifact["url"]).path
            with urlopen(api + path, timeout=10) as response:
                content = response.read()
            if (
                len(content) != artifact["size_bytes"]
                or hashlib.sha256(content).hexdigest() != artifact["sha256"]
            ):
                raise ValueError(f"Download verification failed for {artifact['name']}")
    except Exception:
        if previous is None:
            pointer.unlink()
        else:
            restored = root / ".previous-current.json"
            restored.write_bytes(previous)
            restored.replace(pointer)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url")
    parser.add_argument("--version", default=VERSION)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--publish-and-verify", action="store_true")
    operation.add_argument(
        "--select-existing",
        action="store_true",
        help="Select a validated existing fixture without modifying its files",
    )
    args = parser.parse_args()
    if args.publish_and_verify:
        publish_and_verify(args.output, args.version)
    elif args.select_existing:
        select(args.output, args.version)
    else:
        if not args.base_url:
            parser.error("--base-url is required when creating a fixture")
        generate(args.output, args.base_url, args.version)
    print(f"Current release: {args.version}. TEST ONLY, files cannot run inference.")
