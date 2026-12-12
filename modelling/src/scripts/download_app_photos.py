"""Download the photos that app users gave for training (stage `download_app_photos`).

The app (pigeon-finder) copies each photo of a consenting user, without EXIF, into the private
Supabase bucket `dataset` and records it in `training_samples`: no user id, no location. This
mirrors those samples into data/raw/app/: `<sample id>.jpg` and metadata.csv. A sample deleted
in Supabase (consent withdrawn) is deleted here too. Photos already here are not downloaded again.

`pigeon_count` is the user's count; a post hidden by moderation has 0 and `label_source`
`moderation`. Needs SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in modelling/.env (see .env.example).

Run: uv run dvc repro --force download_app_photos
"""

import csv
import hashlib
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "raw" / "app"
COLUMNS = [
    "file",
    "pigeon_count",
    "label_source",
    "created_at",
    "install_id",
    "image_id",
    "image_sha256",
]
PAGE = 1000  # PostgREST's default row limit


def samples(session, url):
    """Every copied training sample, oldest first."""
    rows = []
    selection = "id,pigeon_count,label_source,dataset_path,created_at"
    linked = True
    while True:
        r = session.get(
            f"{url}/rest/v1/training_samples",
            params={
                "select": selection + (",install_id,image_id,image_sha256" if linked else ""),
                "copied_at": "not.is.null",
                "order": "created_at,id",
                "limit": PAGE,
                "offset": len(rows),
            },
            timeout=30,
        )
        # Old app databases remain readable before the additive migration is deployed.
        if r.status_code == 400 and linked and r.json().get("code") == "42703":
            linked = False
            continue
        r.raise_for_status()
        page = r.json()
        rows += page
        if len(page) < PAGE:
            return rows


def sync(session, url, out_dir):
    """Mirror the samples into out_dir. Returns (downloaded, deleted) counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = samples(session, url)
    wanted = {f"{row['id']}.jpg": row for row in rows}
    for name, row in wanted.items():
        if Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("Invalid training sample filename")
    deleted = 0
    for path in out_dir.glob("*.jpg"):
        if path.name not in wanted:  # consent withdrawn or sample deleted
            path.unlink()
            deleted += 1
    downloaded = 0
    for name, row in wanted.items():
        path = out_dir / name
        if path.exists():
            if (
                row.get("image_sha256")
                and hashlib.sha256(path.read_bytes()).hexdigest() != row["image_sha256"]
            ):
                raise ValueError(f"Stored photo checksum mismatch: {name}")
            continue
        r = session.get(f"{url}/storage/v1/object/dataset/{row['dataset_path']}", timeout=60)
        r.raise_for_status()
        if row.get("image_sha256") and hashlib.sha256(r.content).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Downloaded photo checksum mismatch: {name}")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.rename(path)  # no half-written photo if the run stops
        downloaded += 1
    with (out_dir / "metadata.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        for name, row in wanted.items():
            writer.writerow({"file": name, **{c: row.get(c, "") for c in COLUMNS[1:]}})
    return downloaded, deleted


def main():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    url = os.environ.get("SUPABASE_URL", "").rstrip("/")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        sys.exit("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set: see .env.example")
    with requests.Session() as session:
        session.headers.update({"apikey": key, "Authorization": f"Bearer {key}"})
        downloaded, deleted = sync(session, url, OUT_DIR)
    n = len(list(OUT_DIR.glob("*.jpg")))
    print(f"{n} app photos in {OUT_DIR} ({downloaded} downloaded, {deleted} deleted)")


if __name__ == "__main__":
    main()
