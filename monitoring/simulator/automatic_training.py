"""Prepare a test-only retraining scenario from existing labelled training crops."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

VERSION = re.compile(r"0\.0\.0-sim-auto-([1-9][0-9]?|100)-([0-9]{1,3})-[a-f0-9]{32}")


def scenario(version):
    # Alert-driven feedback has no uploaded photos. Reuse a labelled training
    # cohort to exercise retraining, keeping the alert version for correlation.
    if re.fullmatch(r"0\.0\.0-review-[A-Za-z0-9-]+", version):
        return 30, 6
    match = VERSION.fullmatch(version)
    if match is None:
        raise ValueError("Invalid automatic simulation version")
    objects, corrections = map(int, match.groups())
    if corrections > objects:
        raise ValueError("Corrections exceed bird count")
    return objects, corrections


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def configure(version, output, *, check_only=False):
    """Use the existing VM API and initialize its simulation baseline if absent."""
    scenario(version)
    container = "piaf-api"
    root = "/app/data/releases"
    active = json.loads(docker("exec", container, "cat", f"{root}/current.json"))["version"]
    manifest = json.loads(docker("exec", container, "cat", f"{root}/{active}/manifest.json"))
    base = manifest["files"][0]["url"].split("/releases/", 1)[0].rstrip("/")
    if not base.startswith("https://") or "\n" in base or "\r" in base:
        raise ValueError("The existing API manifest must use an HTTPS public URL")
    api = base + "/simulation"
    # The self-hosted runner reaches the API through the VM's loopback port mapping.
    runner_api = "http://127.0.0.1:8000/simulation"
    simulation = "/app/data/simulation/releases"
    exists = subprocess.run(
        ["docker", "exec", container, "test", "-f", f"{simulation}/current.json"], check=False
    )
    if exists.returncode != 0:
        if check_only:
            raise ValueError("Check-only mode requires an existing simulation baseline")
        # Install through the same checksum/lineage validation as candidate publication.
        with TemporaryDirectory() as temporary:
            staging = Path(temporary) / active
            docker("cp", f"{container}:{root}/{active}", str(staging))
            for artifact in manifest["files"]:
                artifact["url"] = f"{api}/releases/{active}/{artifact['name']}"
            (staging / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            remote = docker("exec", container, "mktemp", "-d", "/tmp/piaf-baseline.XXXXXXXX")
            try:
                docker("cp", str(staging), f"{container}:{remote}/{active}")
                docker(
                    "exec",
                    container,
                    "/app/pigeon-api/.venv/bin/python",
                    "-m",
                    "pigeon_api.release_admin",
                    "--root",
                    simulation,
                    "--source",
                    f"{remote}/{active}",
                    "--version",
                    active,
                    "--base-url",
                    api,
                )
            finally:
                # docker cp preserves root ownership; the API normally runs as UID 10001.
                docker("exec", "--user", "0", container, "rm", "-rf", remote)
    # Read model files through Docker; the runner need not own the API's private data directory.
    selected = json.loads(docker("exec", container, "cat", f"{simulation}/current.json"))["version"]
    releases = Path(output) / "active-releases"
    releases.mkdir(parents=True)
    docker("cp", f"{container}:{simulation}/{selected}", str(releases / selected))
    config = {
        "PIAF_API": api,
        "PIAF_VERIFY_API": runner_api,
        "PIAF_CONTAINER": container,
        "PIAF_RELEASES": str(releases),
        "PIAF_STATE": "/srv/piaf/runner/simulation-iterations",
        "PIAF_TORCH_EXTRA": "cpu",
        "PIAF_FORCE": "false",
        "PIAF_IMAGE": str(Path(output) / "automatic-source/0.jpg"),
    }
    Path(output, "vm-config.env").write_text(
        "".join(f"{key}={value}\n" for key, value in config.items()), encoding="utf-8"
    )
    return config


def prepare(modelling, output, version, valid_fold):
    """Reuse training crops and their species, keeping validation/test images out."""
    from PIL import Image

    from training_lot import build_lot, digest, read_csv, write_csv

    count, corrections = scenario(version)
    modelling, output = Path(modelling), Path(output)
    fold = valid_fold
    crops = modelling / "data/interim/inat_crops"
    split = read_csv(modelling / "data/processed/species/split.csv")
    metadata = {row["file"]: row for row in read_csv(crops / "metadata.csv")}
    held_out = {
        digest(crops / metadata[row["file"]]["crop"])
        for row in split
        if (row["split"] == "test" or int(row["fold"]) == fold)
        and row["file"] in metadata
        and metadata[row["file"]]["crop"]
    }
    eligible = []
    seen = set(held_out)
    for row in sorted(split, key=lambda row: row["file"]):
        crop = metadata.get(row["file"], {}).get("crop")
        if row["split"] != "train" or int(row["fold"]) == fold or not crop:
            continue
        checksum = digest(crops / crop)
        if checksum not in seen:
            eligible.append((row, crop, checksum))
            seen.add(checksum)
    if len(eligible) < count:
        raise ValueError(f"Need {count} distinct training crops; found {len(eligible)}")
    source = output / "automatic-source"
    source.mkdir(parents=True)
    annotations, provenance = [], []
    for index, (row, crop, checksum) in enumerate(eligible[:count]):
        filename = f"{index}.jpg"
        with Image.open(crops / crop) as image:
            image.convert("RGB").save(source / filename, format="JPEG", quality=95)
        annotations.append(
            {"file": filename, "xmin": 0, "ymin": 0, "xmax": 1, "ymax": 1, "label": row["label"]}
        )
        provenance.append(
            {"file": row["file"], "crop": crop, "sha256": checksum, "label": row["label"]}
        )
    review = output / "automatic-review.csv"
    write_csv(review, ["file", "xmin", "ymin", "xmax", "ymax", "label"], annotations)
    lot = output / version
    build_lot(lot, version=version, source=source, review=review, disagreements=corrections)
    (output / "simulation-source.json").write_text(
        json.dumps(
            {
                "source": "existing iNaturalist training crops",
                "new_mobile_corrections": False,
                "valid_fold_excluded": fold,
                "photos": provenance,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return lot, source / "0.jpg"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["configure", "prepare"])
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modelling", type=Path, default=Path("modelling"))
    parser.add_argument("--valid-fold", type=int)
    args = parser.parse_args()
    if args.command == "configure":
        import os

        values = configure(args.version, args.output, check_only=args.check_only)
        with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as stream:
            for key, value in values.items():
                print(f"{key}={value}", file=stream)
    else:
        if args.valid_fold is None:
            parser.error("prepare requires --valid-fold from modelling/params.yaml")
        lot, photo = prepare(args.modelling, args.output, args.version, args.valid_fold)
        print(json.dumps({"lot": str(lot), "smoke_image": str(photo)}))


if __name__ == "__main__":
    main()
