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
        "ACCEPTÉ"
        if decision is True
        else "REFUSÉ"
        if decision is False
        else "NON CONFIRMÉ"
    )
    publication = stages.get("PUBLISH", "unknown")
    publication_labels = {
        "success": "PUBLIÉE",
        "failure": "ÉCHEC",
        "skipped": "NON EFFECTUÉE",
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
    result = (
        "VALIDÉ ET PUBLIÉ"
        if published and complete
        else "VALIDÉ — CANDIDAT REFUSÉ, ACTIF CONSERVÉ"
        if refused and complete
        else "NON VALIDÉ"
    )
    result += " ✅" if complete and (published or refused) else " ❌"
    decision_icon = "✅" if decision is True else "🟠" if decision is False else "⬜"
    publication_icon = (
        "✅" if published or refused else "❌" if publication == "failure" else "⬜"
    )
    rows = [
        (
            "Entraînement",
            "✅ Confirmé — checkpoint vérifié" if trained else "⬜ Non confirmé",
        ),
        ("Décision du candidat", f"{decision_icon} {decision_text}"),
        (
            "Publication",
            f"{publication_icon} {publication_labels.get(publication, 'NON CONFIRMÉE')}{' — actif conservé' if refused else ''}",
        ),
        (
            "Version servie à la fin du workflow",
            f"{'✅' if after and stages.get('RECORD') == 'success' else '⬜'} {after.get('version', 'non vérifiée')}",
        ),
    ]
    checks = []
    if comparison:
        limits = comparison.get("limits", {})
        for key, label, divisor, digits in (
            ("macro_f1", "Macro-F1", 1, 4),
            ("count_mae", "Erreur de comptage", 1, 4),
            ("size_bytes", "Taille (Mo)", 1e6, 2),
            ("latency_ms", "Latence runner (ms)", 1, 1),
        ):
            if key in ("macro_f1", "count_mae"):
                condition = f"{'≥' if key == 'macro_f1' else '≤'} {comparison['active'][key]:.{digits}f}"
            elif key in limits:
                condition = f"{'≤' if key == 'size_bytes' else '<'} {limits[key] / divisor:.{digits}f}"
            else:
                condition = "Limite non enregistrée dans cet ancien rapport"
            checks.append(
                (
                    label,
                    condition,
                    f"{comparison['active'][key] / divisor:.{digits}f}",
                    f"{comparison['candidate'][key] / divisor:.{digits}f}",
                    "✅ Respectée" if comparison["checks"][key] else "❌ Non respectée",
                )
            )
        same = comparison["checks"].get("same_evaluation_inputs")
        checks.append(
            (
                "Données d’évaluation",
                "Identiques pour les deux modèles",
                "—",
                "—",
                "✅ Respectée" if same else "❌ Non respectée",
            )
        )
    outcome = folder / "outcome.txt"
    run_id = run.get("github_run_id", os.environ.get("GITHUB_RUN_ID", "?"))
    attempt = run.get("github_run_attempt", os.environ.get("GITHUB_RUN_ATTEMPT", "?"))
    repository = run.get("github_repository", os.environ.get("GITHUB_REPOSITORY"))
    return {
        "result": result,
        "candidate": run.get("candidate", "non créé"),
        "active": before.get("version", "non vérifiée"),
        "stages": rows,
        "checks": checks,
        "refusal": [
            f"{row[0]} : {row[3]} (condition : {row[1]})."
            for row in checks
            if decision is False and row[-1].startswith("❌")
        ],
        "outcome": outcome.read_text().strip() if outcome.exists() else "",
        "evidence": f"model-evidence-{run_id}-{attempt}",
        "run_url": f"https://github.com/{repository}/actions/runs/{run_id}/attempts/{attempt}"
        if repository
        else "",
    }


def summary(report):
    lines = [
        f"# Résultat : {report['result']}",
        "",
        f"**Candidat :** {report['candidate']} — **Référence :** {report['active']}",
        "",
    ]
    if report["refusal"]:
        lines += ["## Pourquoi le candidat est refusé", ""]
        lines += [f"- {reason}" for reason in report["refusal"]] + [""]
    for heading, headers, rows in (
        ("Étapes", ("Étape", "Résultat"), report["stages"]),
        (
            "Comparaison",
            ("Critère", "Condition", "Actif", "Candidat", "Résultat"),
            report["checks"],
        ),
    ):
        if rows:
            lines += [f"## {heading}", "", "| " + " | ".join(headers) + " |"]
            lines += ["| " + " | ".join("---" for _ in headers) + " |"]
            lines += ["| " + " | ".join(row) + " |" for row in rows] + [""]
    if report["outcome"]:
        lines += ["**Détail d’exécution :** " + report["outcome"], ""]
    lines += [
        f"**Preuves :** section Artifacts de ce run, archive `{report['evidence']}`.",
    ]
    return "\n".join(lines) + "\n"


def html_report(report):
    title = "Résultat : " + report["result"]
    lines = [
        '<!doctype html><html lang="fr"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{escape(title)}</title></head><body><main>",
        f"<h1>{escape(title)}</h1><p>Candidat : <strong>{escape(report['candidate'])}</strong></p>",
        f"<p>Référence : {escape(report['active'])}</p>",
    ]
    if report["refusal"]:
        lines += ["<h2>Pourquoi le candidat est refusé</h2><ul>"]
        lines += [f"<li>{escape(reason)}</li>" for reason in report["refusal"]] + [
            "</ul>"
        ]
    for heading, headers, rows in (
        ("Étapes", ("Étape", "Résultat"), report["stages"]),
        (
            "Comparaison",
            ("Critère", "Condition", "Actif", "Candidat", "Résultat"),
            report["checks"],
        ),
    ):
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
        lines += [f"<p>Détail d’exécution : {escape(report['outcome'])}</p>"]
    lines += [f"<p>Preuves complètes : <code>{escape(report['evidence'])}</code>.</p>"]
    if report["run_url"]:
        lines += [
            f'<p><a href="{escape(report["run_url"], quote=True)}">Workflow GitHub</a></p>'
        ]
    return "\n".join(lines + ["</main></body></html>"]) + "\n"


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    stages = {
        key: os.environ.get(key, "unknown")
        for key in ("PREPARE", "VALIDATE", "PUBLISH", "RECORD", "ISOLATION")
    }
    (folder / "steps.json").write_text(json.dumps(stages, indent=2) + "\n")
    report = build_report(folder, stages)
    text = summary(report)
    (folder / "summary.md").write_text(text, encoding="utf-8")
    (folder / "decision.html").write_text(html_report(report), encoding="utf-8")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
        output.write(text)
    print(text)
