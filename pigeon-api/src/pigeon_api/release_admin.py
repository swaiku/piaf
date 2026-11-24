"""Install a complete approved release from staging, then switch the local pointer."""

import argparse
import fcntl
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

from pigeon_api.releases import Releases, version_key


def install_and_select(root, source, version, base_url):
    schemas = Path(__file__).parent / "contracts"
    if not schemas.exists():
        schemas = Path(__file__).resolve().parents[3] / "contracts"
    schema = json.loads((schemas / "model-manifest.schema.json").read_text())
    version_key(version, schema)
    parsed = urlparse(base_url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Use an absolute HTTPS public API URL without credentials/query/fragment")
    root, source = Path(root), Path(source)
    if source.is_symlink() or not source.is_dir():
        raise ValueError("Source must be a real staging directory")
    if any(path.is_symlink() or not path.is_file() for path in source.iterdir()):
        raise ValueError("Release must contain regular files only")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with TemporaryDirectory(dir=root, prefix=".incoming-") as temporary:
            candidate = Path(temporary) / version
            shutil.copytree(source, candidate, symlinks=True)
            if any(path.is_symlink() or not path.is_file() for path in candidate.iterdir()):
                raise ValueError("Release must contain regular files only")
            manifest, _ = Releases(candidate.parent, schema).load(version)
            for artifact in manifest["files"]:
                expected = f"{base_url.rstrip('/')}/releases/{version}/{artifact['name']}"
                if artifact["url"] != expected:
                    raise ValueError("Manifest URL does not match the configured public API")
            lineage = json.loads((candidate / "lineage.json").read_text())
            if (
                lineage.get("version") != version
                or lineage.get("git_dirty") is not False
                or not re.fullmatch(r"[0-9a-f]{40}", lineage.get("git_commit", ""))
            ):
                raise ValueError("Release needs matching lineage from a clean Git commit")
            destination = root / version
            if destination.is_symlink():
                raise ValueError("Existing release is a symlink")
            if destination.exists():
                Releases(root, schema).load(version)
                names = {path.name for path in candidate.iterdir()}
                if names != {path.name for path in destination.iterdir()} or any(
                    not (destination / name).is_file()
                    or (destination / name).is_symlink()
                    or (candidate / name).read_bytes() != (destination / name).read_bytes()
                    for name in names
                ):
                    raise ValueError("Existing release differs; publish a new version instead")
            else:
                candidate.rename(destination)
            Releases(root, schema).select(version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--base-url", required=True)
    args = parser.parse_args()
    install_and_select(args.root, args.source, args.version, args.base_url)
    print(f"Release {args.version} installed, validated and selected.")
