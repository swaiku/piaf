"""Show the existing iteration evidence directly on the GitHub run summary."""

import hashlib
import json
import os
import sys
from pathlib import Path


def summary(folder, stages):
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
    lines = [
        f"# Résultat : {result}",
        "",
        f"**Candidat :** {run.get('candidate', 'non créé')}",
        "",
        "| Étape | Résultat |",
        "| --- | --- |",
        f"| Entraînement | {'✅ Confirmé — checkpoint vérifié' if trained else '⬜ Non confirmé'} |",
        f"| Décision du candidat | {decision_icon} **{decision_text}** |",
        f"| Publication | {publication_icon} {publication_labels.get(publication, 'NON CONFIRMÉE')}{' — actif conservé' if refused else ''} |",
        f"| Version servie à la fin du workflow | {'✅' if after and stages.get('RECORD') == 'success' else '⬜'} {after.get('version', 'non vérifiée')} |",
        "",
    ]
    if comparison:
        limits = comparison.get("limits", {})
        lines += [
            "## Comparaison",
            "",
            "| Critère | Condition | Actif | Candidat | Résultat |",
            "| --- | --- | ---: | ---: | --- |",
        ]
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
            lines.append(
                f"| {label} | {condition} | {comparison['active'][key] / divisor:.{digits}f} | {comparison['candidate'][key] / divisor:.{digits}f} | {'✅ Respectée' if comparison['checks'][key] else '❌ Non respectée'} |"
            )
        same = comparison["checks"].get("same_evaluation_inputs")
        lines.append(
            f"| Données d’évaluation | Identiques pour les deux modèles | — | — | {'✅ Respectée' if same else '❌ Non respectée'} |"
        )
        if verified:
            failed = [key for key, passed in comparison["checks"].items() if not passed]
            lines += [
                "",
                "**Toutes les conditions sont respectées : candidat accepté.**"
                if not failed
                else "**Candidat refusé : les conditions marquées ❌ ne sont pas respectées.**",
            ]
    outcome = folder / "outcome.txt"
    if outcome.exists():
        lines += ["", "**Détail d’exécution :** " + outcome.read_text().strip()]
    lines += [
        "",
        f"**Preuves :** section Artifacts de ce run, archive `model-evidence-{run.get('github_run_id', os.environ.get('GITHUB_RUN_ID', '?'))}-{run.get('github_run_attempt', os.environ.get('GITHUB_RUN_ATTEMPT', '?'))}`.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    stages = {
        key: os.environ.get(key, "unknown")
        for key in ("PREPARE", "VALIDATE", "PUBLISH", "RECORD", "ISOLATION")
    }
    (folder / "steps.json").write_text(json.dumps(stages, indent=2) + "\n")
    text = summary(folder, stages)
    (folder / "summary.md").write_text(text)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
        output.write(text)
