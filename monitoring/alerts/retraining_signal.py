"""Evaluate the P4 quality signal from Prometheus metrics."""

import argparse
import json
from time import monotonic, sleep
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

def evaluate(url, version, simulation):
    labels = {
        "job": "piaf-simulator" if simulation else "piaf-feedback",
        "model_version": version,
    }
    if simulation:
        labels["instance"] = simulation
    selector = ",".join(f"{key}={json.dumps(value)}" for key, value in labels.items())
    query = ' or '.join(f'{metric}{{{selector}}}' for metric in (
        'piaf:feedback_objects_7d', 'piaf:feedback_review_volume_ready', 'piaf:feedback_review_decision',
    ))
    if not simulation:
        query = (
            f'(({query}) and on (job, instance) (up{{job="piaf-feedback"}} == 1)) '
            'or up{job="piaf-feedback"}'
        )
    endpoint = f"{url.rstrip('/')}/api/v1/query?{urlencode({'query': query})}"
    deadline = monotonic() + 12
    while True:
        with urlopen(endpoint, timeout=10) as response:
            rows = json.load(response)["data"]["result"]
        if not simulation or any(row["metric"].get("outcome") == "review" for row in rows):
            break
        if monotonic() >= deadline:
            raise ValueError(f"No rule result for simulation {simulation!r} and version {version!r}")
        sleep(1)
    if not simulation and not any(
        "outcome" not in row["metric"] and row["value"][1] == "1" for row in rows
    ):
        raise ValueError("Prometheus has no healthy piaf-feedback exporter")
    instances = {row["metric"].get("instance") for row in rows if "outcome" in row["metric"]}
    if len(instances) > 1:
        raise ValueError(f"Several exporters report version {version!r}: {sorted(instances)}")
    counts = {
        row["metric"]["outcome"]: int(row["value"][1])
        for row in rows if "outcome" in row["metric"]
    }
    disagreements = counts.get("disagree", 0)
    total = counts.get("agree", 0) + disagreements
    return {
        "model_version": version,
        "simulation": simulation,
        "window_days": 7,
        "matched_objects": total,
        "disagreements": disagreements,
        "disagreement_rate": disagreements / total if total else None,
        "volume_ready": counts.get("volume_ready") == 1,
        "request_review": counts.get("review") == 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_version")
    parser.add_argument("--prometheus-url", default="http://127.0.0.1:9090")
    parser.add_argument("--simulation", help="Instance printed by the simulator")
    parser.add_argument("--json", action="store_true", help="Print machine-readable output")
    args = parser.parse_args()
    try:
        result = evaluate(args.prometheus_url, args.model_version, args.simulation)
    except (URLError, TimeoutError, KeyError, ValueError) as error:
        parser.exit(1, f"Cannot evaluate the quality signal: {error}\n")
    if args.json:
        print(json.dumps(result, indent=2))
        return

    total = result["matched_objects"]
    rate = result["disagreement_rate"]
    source = f"simulation {args.simulation}" if args.simulation else "live feedback"
    print(f"Model {args.model_version} | last {result['window_days']} days | {source}")
    print(f"Matched objects: {total}")
    rate_text = f"{rate:.1%}" if rate is not None else "no rate available"
    print(f"Disagreements: {result['disagreements']}/{total} ({rate_text})")
    if not result["volume_ready"]:
        print("Decision: insufficient feedback")
    elif result["request_review"]:
        print("Decision: review recommended")
    else:
        print("Decision: no review needed")


if __name__ == "__main__":
    main()
