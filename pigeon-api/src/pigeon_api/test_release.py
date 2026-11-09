"""Generate deliberately invalid inference files for distribution testing only."""

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

VERSION = "0.0.0-test.1"


def generate(root, base_url):
    parsed = urlparse(base_url)
    if parsed.scheme != "https" or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("Use an absolute HTTPS API base URL without query or fragment")
    root = Path(root)
    folder = root / VERSION
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "TEST_ONLY").write_text("NOT A REAL MODEL. NEVER USE FOR INFERENCE.\n")
    files = []
    for role in ("detector", "classifier"):
        name = f"{role}.tflite"
        content = f"PIAF TEST ONLY: {role}. Not a valid TFLite model.\n".encode()
        (folder / name).write_bytes(content)
        files.append(
            {
                "name": name,
                "role": role,
                "format": "litert",
                "url": f"{base_url.rstrip('/')}/releases/{VERSION}/{name}",
                "sha256": hashlib.sha256(content).hexdigest(),
                "size_bytes": len(content),
            }
        )
    manifest = {
        "schema_version": "1.0.0",
        "version": VERSION,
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
    # Publish only after the directory is complete; replace the pointer atomically.
    temporary = root / ".current-test.tmp"
    temporary.write_text(json.dumps({"version": VERSION}) + "\n")
    os.replace(temporary, root / "current.json")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    args = parser.parse_args()
    generate(args.output, args.base_url)
    print(f"Created {VERSION}: TEST ONLY, files cannot run inference.")
