"""Render saved simulation runs and their verification evidence."""

import json
import re
from datetime import datetime
from os import environ
from urllib.parse import urlencode

import streamlit as st

import review_runs
from run_history import activities, replays, save_verification


def verification_row(label, value, icon="⬜"):
    st.markdown(f"{icon} **{label}** — {value}")


def show_activities(database, grafana_dashboard):
    st.markdown("**Historique de l’activité**")
    records = activities(database)
    if not records:
        st.caption("Aucune simulation enregistrée.")
    limit = st.session_state.get("activity_history_limit", 3)
    for record in records[:limit]:
        history = json.loads(record["simulation"]) if record["simulation"] else None
        proof = json.loads(record["verification"]) if record["verification"] else None
        count = f"{history['photos']} photos" if history else "Activité"
        running = record["status"] == "running"
        state = (
            "⏳ En cours"
            if running
            else "❌ Interrompue"
            if record["status"] == "interrupted"
            else "✅ Vérifié"
            if proof and not record["error"]
            else "⚠️ Non vérifié"
            if history
            else "❌ Échec"
        )
        with st.expander(
            f"{record['finished_at']} UTC · {count} · {state}",
            expanded=running
            or st.session_state.get("focused_simulation") == ("activity", record["id"]),
        ):
            if running:
                st.progress(record["progress"] / 100, text=record["stage"])
            if history:
                verification_row("Photos simulées", f"{history['photos']} photos", "✅")
                verification_row(
                    "Métriques dans Prometheus",
                    f"{proof['observed_photos']}/{history['photos']} photos retrouvées"
                    if proof
                    else record["error"] or "À vérifier",
                    "✅" if proof else "⚠️",
                )
                query = urlencode(
                    {
                        "from": int(datetime.fromisoformat(history["start"]).timestamp() * 1000),
                        "to": int(datetime.fromisoformat(history["end"]).timestamp() * 1000),
                        "var-job": "piaf-simulator",
                        "var-simulation": history["instance"],
                    }
                )
                st.link_button(
                    f"Voir cette simulation dans Grafana · #{record['id']}",
                    f"{grafana_dashboard}?{query}",
                )
            elif running:
                verification_row("Photos simulées", "En cours", "⏳")
                verification_row("Métriques dans Prometheus", "En attente de relecture")
            else:
                verification_row("Simulation", record["error"] or "Échec", "❌")
                verification_row("Métriques dans Prometheus", "Non vérifié")
            st.markdown("**Preuves enregistrées**")
            st.json(
                {
                    "simulation": history,
                    "paramètres": json.loads(record["settings"]),
                    "vérification_Prometheus": proof,
                    "erreur": record["error"],
                    "exécution": {key: record[key] for key in ("status", "stage", "progress")},
                },
                expanded=1,
            )
    if len(records) > limit and st.button("Charger +", key="load-more-activity"):
        st.session_state.activity_history_limit = limit + 3
        st.rerun()
    if not records:
        st.link_button("Ouvrir Grafana", grafana_dashboard)


def show_replays(database, repository, token_file):
    st.markdown("**Historique des retours**")
    records = replays(database)
    if not records:
        st.caption("Aucune simulation enregistrée.")
        return
    runs_cache = None
    limit = st.session_state.get("feedback_history_limit", 3)
    for record in records[:limit]:
        passed, output = record["passed"], record["output"]
        results = re.findall(r"^simulation_result=(.+)$", output, re.MULTILINE)
        try:
            result = json.loads(results[-1]) if results else None
        except json.JSONDecodeError:
            result = None
        checked = json.loads(record["verification"]) if record["verification"] else None
        running = record["status"] == "running"
        state = (
            "❌ Échec"
            if not passed
            else "⚠️ Ancien format"
            if not result
            else "✅ Vérifié"
            if checked or not result["alert"]
            else "⏳ À vérifier"
        )
        if (
            passed
            and result
            and result["alert"]
            and (
                not result["training_ready"]
                or (
                    not checked
                    and (
                        not repository
                        or not (token_file or environ.get("PIAF_REVIEW_GITHUB_TOKEN"))
                    )
                )
            )
        ):
            state = "⚠️ Bloqué"
        if running:
            state = "⏳ En cours"
        elif record["status"] == "interrupted":
            state = "❌ Interrompus"
        parameters = json.loads(record["parameters"]) if record["parameters"] else None
        counts = result or parameters
        summary = (
            f"{counts['objects']} retours · {counts['corrections']} corrections"
            if counts
            else "Retours"
        )
        with st.expander(
            f"{record['finished_at']} UTC · {summary} · {state}",
            expanded=running
            or st.session_state.get("focused_simulation") == ("feedback", record["id"]),
        ):
            if running:
                st.progress(record["progress"] / 100, text=record["stage"])
                accepted = re.findall(r"^feedback: (\d+) accepted$", output, re.MULTILINE)
                verification_row(
                    "Retours reçus",
                    f"{accepted[-1]}/{counts['objects']}" if accepted else "Envoi en cours",
                    "✅" if accepted else "⏳",
                )
                verification_row(
                    "Alerte",
                    "Vérification en cours" if record["progress"] >= 70 else "En attente",
                    "⏳" if record["progress"] >= 70 else "⬜",
                )
                for label in ("Workflow", "Réentraînement", "Publication", "Version servie"):
                    verification_row(label, "En attente")
            elif not passed or not result:
                verification_row(
                    "Retours reçus",
                    "Échec ou résultat incomplet"
                    if not passed
                    else "Ancien format : voir les preuves",
                    "❌" if not passed else "⚠️",
                )
                for label in (
                    "Alerte",
                    "Workflow",
                    "Réentraînement",
                    "Publication",
                    "Version servie",
                ):
                    verification_row(label, "Non vérifié")
            else:
                count = result["objects"]
                verification_row("Retours reçus", f"{count}/{count}", "✅")
                firing = result["alert"]
                verification_row(
                    "Alerte",
                    "Déclenchée comme attendu" if firing else "Inactive comme attendu",
                    "✅",
                )
                if not firing:
                    for label in ("Workflow", "Réentraînement", "Publication", "Version servie"):
                        verification_row(label, "Non attendu pour ce scénario", "➖")
                else:
                    workflow, training, publication, served = (
                        "En attente",
                        "En attente",
                        "En attente",
                        "À vérifier",
                    )
                    icon, run, proof = "⏳", None, None
                    if not result["training_ready"]:
                        training = "Bloqué : lot photo revu manquant"
                    if checked:
                        run = checked["run"]
                    elif not repository:
                        workflow, icon = "Bloqué : GitHub non connecté", "⚠️"
                    elif not (token_file or environ.get("PIAF_REVIEW_GITHUB_TOKEN")):
                        workflow, icon = "Bloqué : accès GitHub manquant", "⚠️"
                    else:
                        try:
                            if runs_cache is None:
                                runs_cache = review_runs.test_runs(repository, token_file)
                            matches = runs_cache.get(f"P4 · test · {result['version']}", [])
                            if len(matches) > 1:
                                workflow, icon = "Échec : plusieurs workflows déclenchés", "❌"
                            elif not matches:
                                connected = review_runs.alertmanager_connected(
                                    environ.get("PIAF_REVIEW_PROMETHEUS_URL")
                                    or environ["PIAF_PROMETHEUS_URL"]
                                )
                                if not connected:
                                    workflow, icon = "Bloqué : Alertmanager absent", "⚠️"
                            else:
                                run = matches[0]
                                workflow = "En cours" if run["status"] != "completed" else "Terminé"
                                if run["status"] == "completed":
                                    checked = review_runs.validate_workflow(
                                        repository, run, token_file, details=True
                                    )
                                    save_verification(database, record["id"], checked)
                        except (OSError, ValueError, KeyError) as error:
                            workflow, icon = f"Non validé : {error}", "❌"
                    if checked:
                        proof = checked["proof"]
                        workflow, icon = "Vérifié : 1 workflow", "✅"
                        training = "Exécuté et vérifié" if result["training_ready"] else training
                        publication = (
                            "Publiée en test"
                            if checked["publication"] == "success"
                            else "Refusée : modèle actif conservé"
                        )
                        served = "Contrôlée par le workflow"
                    verification_row("Workflow", workflow, icon)
                    verification_row(
                        "Réentraînement",
                        training,
                        "✅"
                        if proof and result["training_ready"]
                        else "⚠️"
                        if not result["training_ready"]
                        else "⏳",
                    )
                    verification_row("Publication", publication, "✅" if proof else "⬜")
                    verification_row("Version servie", served, "✅" if proof else "⬜")
                    if run:
                        st.link_button(f"Voir le workflow · #{record['id']}", run["html_url"])
                    if proof:
                        st.link_button(f"Voir la preuve · #{record['id']}", proof)
            st.markdown("**Preuves enregistrées**")
            st.json({"résultat_envoi": result, "vérification_workflow": checked}, expanded=1)
            if output:
                st.code(output, language="text")
    if len(records) > limit and st.button("Charger +", key="load-more-feedback"):
        st.session_state.feedback_history_limit = limit + 3
        st.rerun()
