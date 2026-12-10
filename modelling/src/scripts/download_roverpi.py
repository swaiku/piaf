"""Download the RoverPi detection dataset from Roboflow (stage `download_roverpi`).

Settings in params.yaml: one fixed version of the dataset. Needs a Roboflow API key in ROBOFLOW_API_KEY, in modelling/.env (see .env.example). Writes the COCO export as delivered into data/raw/roverpi/.

Run: uv run dvc repro download_roverpi
"""

import io
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "roverpi"
API = "https://api.roboflow.com"


def export_link(cfg, key, wait=10, tries=30):
    """URL of the COCO zip. Roboflow may need a few seconds to build the export."""
    url = f"{API}/{cfg['workspace']}/{cfg['project']}/{cfg['version']}/coco"
    for _ in range(tries):
        r = requests.get(url, params={"api_key": key}, timeout=60)
        if r.status_code in (401, 403):
            sys.exit(f"Roboflow refused the key (HTTP {r.status_code}): check ROBOFLOW_API_KEY")
        r.raise_for_status()
        export = r.json().get("export")
        if export:
            return export["link"]
        print(f"Roboflow is preparing the export, waiting {wait} s")
        time.sleep(wait)
    sys.exit("the Roboflow export was not ready in time, run again later")


def main():
    load_dotenv(ROOT / ".env")
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("ROBOFLOW_API_KEY is not set: copy .env.example to .env and fill it in")
    cfg = yaml.safe_load((ROOT / "params.yaml").read_text())["download_roverpi"]

    link = export_link(cfg, key)
    resp = requests.get(link, timeout=600)
    resp.raise_for_status()

    # replace the whole folder: the export is one fixed version, never merged
    shutil.rmtree(RAW_DIR, ignore_errors=True)
    RAW_DIR.mkdir(parents=True)
    zipfile.ZipFile(io.BytesIO(resp.content)).extractall(RAW_DIR)
    for split in ("train", "valid", "test"):
        n = len(list((RAW_DIR / split).glob("*.jpg")))
        print(f"{split:>5}: {n} images")
    name = f"{cfg['workspace']}/{cfg['project']}/{cfg['version']}"
    print(f"{name} in {RAW_DIR} ({len(resp.content) // 1024} KB)")


if __name__ == "__main__":
    main()
