"""pigeon-predictor photo.jpg [photo2.jpg ...] --release DIR [--json]: one line per bird."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from pigeon_predictor import Predictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--release", type=Path, required=True, help="folder with manifest.json")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args()
    predictor = Predictor(args.release)
    results = {str(p): predictor.predict(p) for p in args.photos}
    if args.json:
        print(json.dumps({p: asdict(r) | {"count": r.count} for p, r in results.items()}, indent=1))
        return
    for photo, r in results.items():
        print(f"{photo}: {r.count} bird(s), release {r.model_version}")
        for b in r.birds:
            box = [round(v) for v in b.box]
            label = f"{b.species} {b.confidence:.2f}" + (" (abstained)" if b.abstained else "")
            print(f"  box {box} detector {b.score:.2f}  {label}")


if __name__ == "__main__":
    main()
