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
    if run.get("preflight_only") and stages.get("PREPARE") == "success":
        result = "CONTRÔLES AVANT GPU VALIDÉS — AUCUN ENTRAÎNEMENT"
    lines = [
        f"# Résultat : {result}",
        "",
        f"**Candidat :** {run.get('candidate', 'non créé')}",
        "",
        "| Étape | Résultat |",
        "| --- | --- |",
        f"| Entraînement | {'Confirmé — checkpoint vérifié' if trained else 'Non confirmé'} |",
        f"| Décision du candidat | **{decision_text}** |",
        f"| Publication | {publication_labels.get(publication, 'NON CONFIRMÉE')} |",
        f"| Version servie à la fin du workflow | {after.get('version', 'non vérifiée')} |",
        "",
    ]
    if comparison:
        lines += [
            "## Comparaison",
            "",
            "| Critère | Actif | Candidat | Contrôle |",
            "| --- | ---: | ---: | --- |",
        ]
        for key, label, divisor, digits in (
            ("macro_f1", "Macro-F1", 1, 4),
            ("count_mae", "Erreur de comptage", 1, 4),
            ("size_bytes", "Taille (Mo)", 1e6, 2),
            ("latency_ms", "Latence runner (ms)", 1, 1),
        ):
            lines.append(
                f"| {label} | {comparison['active'][key] / divisor:.{digits}f} | {comparison['candidate'][key] / divisor:.{digits}f} | {'OK' if comparison['checks'][key] else 'REFUS'} |"
            )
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
