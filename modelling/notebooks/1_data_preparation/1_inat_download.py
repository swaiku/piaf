import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > **⚠️ This notebook is not used any more. It is kept as documentation only.**
    >
    > It was the first, experimental version of the download. It asked iNaturalist for a *random* sample, so every run downloaded different photos, and the manual review (`data/curation/inat_review.csv`) stopped matching them.
    >
    > **Use instead:**
    >
    > | | |
    > |---|---|
    > | Code | `src/scripts/download_inat.py` |
    > | Settings | `params.yaml`, section `download_inat`: the same species, licenses, region and numbers as below, plus a fixed `snapshot_date` |
    > | Run | `uv run dvc repro download_inat` (stage `download_inat` in `dvc.yaml`) |
    >
    > The script gives the same photos on every machine. It fetches the photos already reviewed again by their id, then fills each species up to its target with the newest observations created up to `snapshot_date`. Changing this notebook has no effect on the pipeline.
    """)


@app.cell
def _():
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    import requests

    return Path, ThreadPoolExecutor, mo, pd, requests, time


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # iNaturalist download for the species classifier

    Downloads research-grade, openly licensed observations for the three pigeon species and for the `other` class. Writes `data/raw/inat/metadata.csv` (one row per image, with the observer, so we can split by photographer) and the images under `data/raw/inat/<class>/`.

    `data/raw/` is ignored by Git. The download is **incremental**: images already in `metadata.csv` are kept (so the manual review in `3_review_images.py` stays valid), images whose license is no longer accepted are deleted, and only the missing images are fetched.
    """)


@app.cell
def _(Path):
    # --- Parameters ---------------------------------------------------------
    RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "inat"
    PER_TAXON = 200  # images per taxon (target classes)
    PER_OTHER_TAXON = 40  # images per taxon in the `other` class
    # No share-alike (cc-by-sa) and no non-commercial: CC0 needs no credit, CC-BY needs
    # the credit listed in data/ATTRIBUTIONS.md (see 4_attributions.py).
    LICENSES = "cc0,cc-by"
    # Rough Europe box, to match where the phone photos will be taken.
    BBOX = {"swlat": 36, "swlng": -10, "nelat": 60, "nelng": 30}
    API = "https://api.inaturalist.org/v1/observations"

    # class -> [(taxon_id, name)]
    TAXA = {
        "feral_pigeon": [(3017, "Columba livia")],
        "wood_pigeon": [(3048, "Columba palumbus")],
        "collared_dove": [(2969, "Streptopelia decaocto")],
        "other": [
            (3033, "Columba oenas"),  # stock dove: the hard look-alike
            (13858, "Passer domesticus"),
            (144757, "Corvus cornix"),
            (336399, "Coloeus monedula"),
            (6930, "Anas platyrhynchos"),
            (12716, "Turdus merula"),
            (14850, "Sturnus vulgaris"),
        ],
    }
    return API, BBOX, LICENSES, PER_OTHER_TAXON, PER_TAXON, RAW_DIR, TAXA


@app.cell
def _(
    API,
    BBOX,
    LICENSES,
    PER_OTHER_TAXON,
    PER_TAXON,
    RAW_DIR,
    TAXA,
    pd,
    requests,
    time,
):
    ALLOWED = set(LICENSES.split(","))
    meta_path = RAW_DIR / "metadata.csv"
    if meta_path.exists():
        old = pd.read_csv(meta_path)
        dropped = old[~old["license"].isin(ALLOWED)]
        for _f in dropped["file"]:
            (RAW_DIR / _f).unlink(missing_ok=True)
        old = old[old["license"].isin(ALLOWED)]
        print(f"kept {len(old)} images, removed {len(dropped)} with a license not in {ALLOWED}")
    else:
        old = pd.DataFrame()

    def fetch_taxon(taxon_id, name, label, n):
        """Return the metadata rows missing to reach n for this taxon.

        One photo per observation and one per observer, counting the images already kept.
        """
        have = old[old["taxon"] == name] if len(old) else old
        seen_users = set(have["observer"]) if len(have) else set()
        rows, page = [], 1
        while len(have) + len(rows) < n and page <= 10:
            r = requests.get(
                API,
                params={
                    "taxon_id": taxon_id,
                    "quality_grade": "research",
                    "photo_license": LICENSES,
                    "photos": "true",
                    "per_page": 100,
                    "page": page,
                    "order_by": "random",
                    **BBOX,
                },
                timeout=30,
            )
            r.raise_for_status()
            results = r.json()["results"]
            if not results:
                break
            for obs in results:
                user = obs["user"]["login"]
                # one image per photographer for the first pass: avoids leakage
                # and near-duplicates (same bird, same session)
                # the API filter matches an observation if any of its photos qualifies,
                # so take the first photo whose own license is accepted
                photo = next((p for p in obs["photos"] if p["license_code"] in ALLOWED), None)
                if user in seen_users or photo is None:
                    continue
                seen_users.add(user)
                rows.append(
                    {
                        "label": label,
                        "taxon": name,
                        "obs_id": obs["id"],
                        "observer": user,
                        "license": photo["license_code"],
                        "attribution": photo["attribution"],
                        "url": photo["url"].replace("square", "medium"),
                    }
                )
                if len(have) + len(rows) >= n:
                    break
            page += 1
            time.sleep(1.1)  # stay under the 60 requests/minute limit
        return rows

    all_rows = []
    for label, taxa in TAXA.items():
        n = PER_OTHER_TAXON if label == "other" else PER_TAXON
        for taxon_id, name in taxa:
            all_rows += fetch_taxon(taxon_id, name, label, n)

    new = pd.DataFrame(all_rows)
    if len(new):
        new["file"] = new.apply(lambda r: f"{r.label}/{r.obs_id}.jpg", axis=1)
    meta = pd.concat([old, new], ignore_index=True)
    meta = meta.drop(columns=["downloaded"], errors="ignore")
    print(f"{len(new)} new images to download")
    meta.groupby(["label", "taxon"]).size()
    return (meta,)


@app.cell
def _(RAW_DIR, ThreadPoolExecutor, meta, requests):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # remove images that are not in the dataset any more (old samples, dropped licenses)
    _keep = set(meta["file"])
    for _p in RAW_DIR.glob("*/*.jpg"):
        if f"{_p.parent.name}/{_p.name}" not in _keep:
            _p.unlink()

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

    with ThreadPoolExecutor(max_workers=8) as pool:
        ok = list(pool.map(download, meta.to_dict("records")))

    meta["downloaded"] = ok
    meta[meta["downloaded"]].to_csv(RAW_DIR / "metadata.csv", index=False)
    print(f"{sum(ok)}/{len(ok)} images on disk in {RAW_DIR}")


if __name__ == "__main__":
    app.run()
