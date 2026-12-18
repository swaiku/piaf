"""Show the existing iteration evidence directly on the GitHub run summary."""

import hashlib
import json
import os
import sys
from html import escape
from pathlib import Path


def build_report(folder, stages):
    def read(name):
        path = folder / name
        return json.loads(path.read_text()) if path.exists() else {}

    run, training, comparison = (
        read("run.json"),
        read("distillation.json"),
        read("comparison.json"),
    )
    checkpoint = folder / "model.pt"
    trained = False
    if training and checkpoint.exists():
        with checkpoint.open("rb") as stream:
            trained = (
                hashlib.file_digest(stream, "sha256").hexdigest()
                == training["checkpoint_sha256"]
            )
    verified = stages.get("VALIDATE") == "success"
    decision = comparison.get("passed") if verified else None
    decision_text = (
        "APPROVED"
        if decision is True
        else "REJECTED"
        if decision is False
        else "NOT CONFIRMED"
    )
    publication = stages.get("PUBLISH", "unknown")
    publication_labels = {
        "success": "PUBLISHED",
        "failure": "FAILED",
        "skipped": "NOT ATTEMPTED",
    }
    after, before = read("api-after.json"), read("api-before.json")
    published = (
        verified
        and decision is True
        and publication == "success"
        and after == read(f"{run.get('candidate')}/manifest.json")
        and bool(after)
    )
    refused = (
        verified
        and decision is False
        and publication == "skipped"
        and after == before
        and bool(after)
    )
    complete = (
        trained
        and stages.get("PREPARE") == "success"
        and stages.get("RECORD") == "success"
        and (run.get("piaf_target") != "test" or stages.get("ISOLATION") == "success")
    )
    checked = (
        run.get("check_only") is True
        and stages.get("PREPARE") == "success"
        and stages.get("PREFLIGHT") == "success"
        and stages.get("RECORD") == "success"
        and after == before
        and bool(after)
        and read("preflight/check.json").get("passed") is True
        and (run.get("piaf_target") != "test" or stages.get("ISOLATION") == "success")
    )
    result = (
        "PREFLIGHT PASSED — NO GPU TRAINING OR PUBLICATION"
        if checked
        else "VALIDATED AND PUBLISHED"
        if published and complete
        else "VALIDATED — CANDIDATE REJECTED, ACTIVE MODEL RETAINED"
        if refused and complete
        else "NOT VALIDATED"
    )
    result += " ✅" if checked or (complete and (published or refused)) else " ❌"
    decision_icon = "✅" if decision is True else "🟠" if decision is False else "⬜"
    publication_icon = (
        "✅" if published or refused else "❌" if publication == "failure" else "⬜"
    )
    rows = [
        (
            "Training",
            "✅ Confirmed — checkpoint verified" if trained else "⬜ Not confirmed",
        ),
        ("Candidate decision", f"{decision_icon} {decision_text}"),
        (
            "Publication",
            f"{publication_icon} {publication_labels.get(publication, 'NOT CONFIRMED')}{' — active model retained' if refused else ''}",
        ),
        (
            "Served version at the end of the workflow",
            f"{'✅' if after and stages.get('RECORD') == 'success' else '⬜'} {after.get('version', 'not verified')}",
        ),
    ]
    checks = []
    if comparison:
        limits = comparison.get("limits", {})
        for key, label, divisor, digits in (
            ("macro_f1", "Macro-F1", 1, 4),
            ("count_mae", "Count MAE", 1, 4),
            ("size_bytes", "Size (MB)", 1e6, 2),
            ("latency_ms", "Runner latency (ms)", 1, 1),
        ):
            if key in ("macro_f1", "count_mae"):
                condition = f"{'≥' if key == 'macro_f1' else '≤'} {comparison['active'][key]:.{digits}f}"
            elif key in limits:
                condition = f"{'≤' if key == 'size_bytes' else '<'} {limits[key] / divisor:.{digits}f}"
            else:
                condition = "Limit not recorded in this older report"
            checks.append(
                (
                    label,
                    condition,
                    f"{comparison['active'][key] / divisor:.{digits}f}",
                    f"{comparison['candidate'][key] / divisor:.{digits}f}",
                    "✅ Met" if comparison["checks"][key] else "❌ Not met",
                )
            )
        same = comparison["checks"].get("same_evaluation_inputs")
        checks.append(
            (
                "Evaluation inputs",
                "Identical for both models",
                "—",
                "—",
                "✅ Met" if same else "❌ Not met",
            )
        )
    outcome = folder / "outcome.txt"
    run_id = run.get("github_run_id", os.environ.get("GITHUB_RUN_ID", "?"))
    attempt = run.get("github_run_attempt", os.environ.get("GITHUB_RUN_ATTEMPT", "?"))
    repository = run.get("github_repository", os.environ.get("GITHUB_REPOSITORY"))
    return {
        "result": result,
        "candidate": run.get("candidate", "not created"),
        "active": before.get("version", "not verified"),
        "stages": rows,
        "checks": checks,
        "refusal": [
            f"{row[0]}: {row[3]} (required: {row[1]})."
            for row in checks
            if decision is False and row[-1].startswith("❌")
        ],
        "outcome": outcome.read_text().strip() if outcome.exists() else "",
        "evidence": f"model-evidence-{run_id}-{attempt}",
        "run_url": f"https://github.com/{repository}/actions/runs/{run_id}/attempts/{attempt}"
        if repository
        else "",
    }


def report_tables(report):
    return (
        ("Stages", ("Stage", "Result"), report["stages"]),
        (
            "Comparison",
            ("Criterion", "Condition", "Active", "Candidate", "Result"),
            report["checks"],
        ),
    )


def summary(report):
    lines = [
        f"# Result: {report['result']}",
        "",
        f"**Candidate:** {report['candidate']} — **Baseline:** {report['active']}",
        "",
    ]
    if report["refusal"]:
        lines += ["## Why the candidate was rejected", ""]
        lines += [f"- {reason}" for reason in report["refusal"]] + [""]
    for heading, headers, rows in report_tables(report):
        if rows:
            lines += [f"## {heading}", "", "| " + " | ".join(headers) + " |"]
            lines += ["| " + " | ".join("---" for _ in headers) + " |"]
            lines += ["| " + " | ".join(row) + " |" for row in rows] + [""]
    if report["outcome"]:
        lines += ["**Execution detail:** " + report["outcome"], ""]
    lines += [
        f"**Evidence:** this run's Artifacts section, archive `{report['evidence']}`.",
    ]
    return "\n".join(lines) + "\n"


def html_report(report):
    title = "Result: " + report["result"]
    lines = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{escape(title)}</title></head><body><main>",
        f"<h1>{escape(title)}</h1><p>Candidate: <strong>{escape(report['candidate'])}</strong></p>",
        f"<p>Baseline: {escape(report['active'])}</p>",
    ]
    if report["refusal"]:
        lines += ["<h2>Why the candidate was rejected</h2><ul>"]
        lines += [f"<li>{escape(reason)}</li>" for reason in report["refusal"]] + [
            "</ul>"
        ]
    for heading, headers, rows in report_tables(report):
        if rows:
            lines += [f"<h2>{heading}</h2><table><thead><tr>"]
            lines += [f'<th scope="col">{escape(header)}</th>' for header in headers]
            lines += ["</tr></thead><tbody>"]
            lines += [
                "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>"
                for row in rows
            ]
            lines += ["</tbody></table>"]
    if report["outcome"]:
        lines += [f"<p>Execution detail: {escape(report['outcome'])}</p>"]
    lines += [f"<p>Full evidence: <code>{escape(report['evidence'])}</code>.</p>"]
    if report["run_url"]:
        lines += [
            f'<p><a href="{escape(report["run_url"], quote=True)}">GitHub workflow</a></p>'
        ]
    return "\n".join(lines + ["</main></body></html>"]) + "\n"


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    stages = {
        key: os.environ.get(key, "unknown")
        for key in (
            "PREPARE",
            "PREFLIGHT",
            "VALIDATE",
            "PUBLISH",
            "RECORD",
            "ISOLATION",
        )
    }
    (folder / "steps.json").write_text(json.dumps(stages, indent=2) + "\n")
    report = build_report(folder, stages)
    text = summary(report)
    (folder / "summary.md").write_text(text, encoding="utf-8")
    (folder / "decision.html").write_text(html_report(report), encoding="utf-8")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
        output.write(text)
    print(text)
