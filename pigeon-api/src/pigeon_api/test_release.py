"""Generate deliberately invalid inference files for distribution testing only."""

import argparse
import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse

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
    Releases(root, schema, allow_test=True).load(version)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=root, prefix=".current-", delete=False) as file:
            temporary = Path(file.name)
            json.dump({"version": version}, file)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, root / "current.json")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def generate(root, base_url, version=VERSION):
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
    select(root, version)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url")
    parser.add_argument("--version", default=VERSION)
    parser.add_argument(
        "--select-existing",
        action="store_true",
        help="Select a validated existing fixture without modifying its files",
    )
    args = parser.parse_args()
    if args.select_existing:
        select(args.output, args.version)
    else:
        if not args.base_url:
            parser.error("--base-url is required when creating a fixture")
        generate(args.output, args.base_url, args.version)
    print(f"Current release: {args.version}. TEST ONLY, files cannot run inference.")
