"""Local release storage; test fixtures require an explicit opt-in."""

import hashlib
import json
from pathlib import Path

from fastapi import HTTPException
from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import ValidationError


def version_key(value, schema):
    Draft202012Validator(schema["$defs"]["semver"]).validate(value)
    core, _, prerelease = value.split("+")[0].partition("-")
    suffix = (
        (1,)
        if not prerelease
        else (0, tuple((0, int(p)) if p.isdigit() else (1, p) for p in prerelease.split(".")))
    )
    return (*map(int, core.split(".")), suffix)


class Releases:
    def __init__(self, root, schema, allow_test=False):
        self.root = Path(root)
        self.schema = schema
        self.allow_test = allow_test

    def load(self, version=None):
        try:
            if version is None:
                version = json.loads((self.root / "current.json").read_text())["version"]
            version_key(version, self.schema)
            folder = self.root / version
            if folder.is_symlink():
                raise ValueError("Symlink release directory")
            if (
                (folder / "TEST_ONLY").exists() or version.startswith("0.0.0-test.")
            ) and not self.allow_test:
                raise ValueError("Test release disabled")
            manifest = json.loads((folder / "manifest.json").read_text())
            Draft202012Validator(self.schema, format_checker=FormatChecker()).validate(manifest)
            json.dumps(manifest, allow_nan=False)
            if manifest["version"] != version:
                raise ValueError("Version mismatch")
            names, pairs = set(), set()
            for artifact in manifest["files"]:
                pair = (artifact["role"], artifact["format"])
                if artifact["name"] in names or pair in pairs:
                    raise ValueError("Duplicate artifact")
                names.add(artifact["name"])
                pairs.add(pair)
                path = folder / artifact["name"]
                if path.is_symlink():
                    raise ValueError("Symlink artifact")
                content = path.read_bytes()
                if hashlib.sha256(content).hexdigest() != artifact["sha256"].lower():
                    raise ValueError("Checksum mismatch")
                if "size_bytes" in artifact and len(content) != artifact["size_bytes"]:
                    raise ValueError("Size mismatch")
            for runtime in {f["format"] for f in manifest["files"]}:
                if not {("detector", runtime), ("classifier", runtime)} <= pairs:
                    raise ValueError("Incomplete model pair")
            return manifest, folder
        except (OSError, ValueError, KeyError, TypeError, ValidationError) as error:
            raise HTTPException(503, "Release unavailable or invalid") from error
