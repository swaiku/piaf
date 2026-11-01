"""Download the iNaturalist photos for the species classifier (stage `download_inat`).

Settings in params.yaml. Same settings, same photos. The reviewed photos are fetched again by id, then each species is filled with the newest observations up to `snapshot_date`. Writes data/raw/inat/.

Run: uv run dvc repro download_inat
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "inat"
REVIEW_CSV = ROOT / "data" / "curation" / "inat_review.csv"
API = "https://api.inaturalist.org/v1/observations"
COLUMNS = ["label", "taxon", "obs_id", "observer", "license", "attribution", "url", "file"]


def get(session, params):
    """One API page, retried on rate limits and server errors."""
    for attempt in range(5):
        r = session.get(API, params=params, timeout=30)
        time.sleep(1.1)  # stay under the 60 requests/minute limit
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()["results"]
    r.raise_for_status()
    return []


def to_row(obs, label, name, allowed):
    """Metadata row for the first photo with an accepted license, or None."""
    # the API filter matches an observation if any of its photos qualifies,
    # so take the first photo whose own license is accepted
    photo = next((p for p in obs["photos"] if p["license_code"] in allowed), None)
    if photo is None:
        return None
    return {
        "label": label,
        "taxon": name,
        "obs_id": obs["id"],
        "observer": obs["user"]["login"],
        "license": photo["license_code"],
        "attribution": photo["attribution"],
        "url": photo["url"].replace("square", "medium"),
        "file": f"{label}/{obs['id']}.jpg",
    }


def fetch_reviewed(session, taxa, allowed):
    """Fetch the reviewed observations again, by id. Returns (rows, dropped obs ids)."""
    if not REVIEW_CSV.exists():
        return [], []
    files = pd.read_csv(REVIEW_CSV)["file"]
    wanted = {int(Path(f).stem): f.split("/")[0] for f in files}
    ids = sorted(wanted)
    rows, found = [], set()
    for i in range(0, len(ids), 100):
        chunk = ids[i : i + 100]
        params = {"id": ",".join(map(str, chunk)), "per_page": 100}
        for obs in get(session, params):
            label = wanted[obs["id"]]
            ancestors = set((obs.get("taxon") or {}).get("ancestor_ids") or [])
            name = next((n for t, n in taxa[label].items() if t in ancestors), None)
            row = to_row(obs, label, name, allowed)
            # dropped if the observation changed taxon, lost research grade or its license
            if name and obs["quality_grade"] == "research" and row:
                rows.append(row)
                found.add(obs["id"])
    return rows, sorted(set(ids) - found)


def top_up(session, taxon_id, name, label, n, have, cfg, allowed):
    """Newest observations up to the snapshot date, until the taxon has n images."""
    seen_obs = set(have["obs_id"])
    seen_users = set(have["observer"])
    rows, id_below = [], None
    while len(have) + len(rows) < n:
        params = {
            "taxon_id": taxon_id,
            "quality_grade": "research",
            "photo_license": ",".join(cfg["licenses"]),
            "photos": "true",
            "created_d2": cfg["snapshot_date"],
            "order_by": "id",
            "order": "desc",
            "per_page": 200,
            **cfg["bbox"],
        }
        if id_below:
            params["id_below"] = id_below
        results = get(session, params)
        if not results:
            break
        for obs in results:
            row = to_row(obs, label, name, allowed)
            if row is None or obs["id"] in seen_obs or row["observer"] in seen_users:
                continue
            seen_users.add(row["observer"])
            rows.append(row)
            if len(have) + len(rows) >= n:
                break
        id_below = results[-1]["id"]
    return rows


def download(row):
    path = RAW_DIR / row["file"]
    if path.exists():
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = requests.get(row["url"], timeout=30)
        resp.raise_for_status()
        path.write_bytes(resp.content)
        return True
    except requests.RequestException:
        return False


def main():
    cfg = yaml.safe_load((ROOT / "params.yaml").read_text())["download_inat"]
    allowed = set(cfg["licenses"])
    session = requests.Session()

    rows, dropped = fetch_reviewed(session, cfg["taxa"], allowed)
    print(f"{len(rows)} reviewed observations fetched again, {len(dropped)} no longer valid")
    if dropped:
        print(f"  dropped: {dropped}")

    meta = pd.DataFrame(rows, columns=COLUMNS)
    for label, taxa in cfg["taxa"].items():
        n = cfg["per_other_taxon"] if label == "other" else cfg["per_taxon"]
        for taxon_id, name in taxa.items():
            have = meta[meta["taxon"] == name]
            new = top_up(session, taxon_id, name, label, n, have, cfg, allowed)
            meta = pd.concat([meta, pd.DataFrame(new, columns=COLUMNS)], ignore_index=True)
            print(f"{label:>14} {name:<24} {len(have)} reviewed + {len(new)} new")

    # remove images that are not in the dataset any more (old samples, dropped licenses)
    keep = set(meta["file"])
    for p in RAW_DIR.glob("*/*.jpg"):
        if f"{p.parent.name}/{p.name}" not in keep:
            p.unlink()

    with ThreadPoolExecutor(max_workers=8) as pool:
        ok = list(pool.map(download, meta.to_dict("records")))
    failed = meta.loc[[not o for o in ok], "file"].tolist()
    meta = meta[ok].sort_values("file").reset_index(drop=True)
    meta.to_csv(RAW_DIR / "metadata.csv", index=False)
    print(f"{len(meta)} images on disk in {RAW_DIR}, {len(failed)} downloads failed")
    if failed:
        print(f"  failed (run again to retry): {failed}")


if __name__ == "__main__":
    main()
