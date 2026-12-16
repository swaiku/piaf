"""Generate simulated PIAF traffic for Grafana dashboards."""

import csv
import json
import re
from dataclasses import replace
from datetime import datetime
from os import environ
from pathlib import Path
from tempfile import gettempdir
from urllib.parse import urlencode

import streamlit as st

from history import MAX_HISTORY_HOURS, MAX_USERS, HistorySettings
from review_runs import (
    alertmanager_connected,
    dispatch_training,
    require_idle_training,
    test_runs,
    validate_workflow,
    workflow_evidence,
    workflow_failure,
)
from run_history import (
    SimulationBusyError,
    activities,
    replays,
    save_verification,
)
from simulation_jobs import active, start_activity, start_feedback

GRAFANA_DASHBOARD = (
    environ.get("PIAF_GRAFANA_URL", "http://127.0.0.1:3000").rstrip("/") + "/d/piaf-model-usage"
)
GITHUB_REPOSITORY = environ.get("PIAF_REVIEW_GITHUB_REPOSITORY")
GITHUB_TOKEN_FILE = environ.get("PIAF_REVIEW_GITHUB_TOKEN_FILE")
DATABASE = environ.get("PIAF_REVIEW_HISTORY_DB", str(Path(gettempdir()) / "piaf-review-history.db"))


def training_options(objects=30):
    """The photo lot is configured once by the operator, not assembled in the UI."""
    values = [
        environ.get(key)
        for key in (
            "PIAF_SIMULATOR_LOTS",
            "PIAF_SIMULATOR_PHOTOS",
            "PIAF_SIMULATOR_REVIEW_CSV",
        )
    ]
    if not all(values):
        return None
    root, photos, review = map(Path, values)
    try:
        with review.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != objects or not photos.is_dir():
            return None
    except OSError:
        return None
    return root, photos, review


def verification_row(label, value, icon="⬜"):
    st.markdown(f"{icon} **{label}** — {value}")


def show_model_evidence(evidence, *, verified=False):
    if evidence.get("preflight"):
        st.success("Précontrôles réussis — aucun GPU lancé")
        verification_row("Réentraînement", "Non effectué : dernier run préservé", "➖")
        verification_row("Publication", "Non effectuée", "➖")
        verification_row("Version servie", f"{evidence['served']} · conservée", "✅")
        return
    candidate = evidence["candidate"]
    training = f"Confirmé — candidat {candidate}"
    if evidence["n_train_app"] is not None:
        training += f" · {evidence['n_train_app']} exemples de l’app utilisés"
    verification_row(
        "Réentraînement",
        training if evidence["trained"] else "Preuve absente",
        "✅" if evidence["trained"] else "⬜",
    )
    comparison = evidence["comparison"]
    decision = (
        comparison["passed"] if comparison and evidence.get("decision_confirmed", True) else None
    )
    verification_row(
        "Décision de publication",
        f"Candidat {candidate} {'accepté' if decision else 'refusé'}"
        if decision is not None
        else "Non évaluée",
        "✅" if decision else "🟠" if decision is False else "⬜",
    )
    publication = evidence["publication"]
    if verified and evidence["trained"] and publication == "success" and decision is True:
        st.success(f"Résultat de cet essai : VALIDÉ ET PUBLIÉ — {candidate}")
    elif (
        verified
        and evidence["trained"]
        and publication == "skipped"
        and decision is False
        and evidence["retained"]
    ):
        st.success("Résultat de cet essai : VALIDÉ — candidat refusé, modèle actif conservé")
    elif publication in {"failure", "inconsistent"}:
        st.error("Résultat de cet essai : ÉCHEC DE PUBLICATION")
        if evidence["trained"]:
            st.caption(
                "Le modèle entraîné reste dans les preuves pour reprendre la publication sans réentraînement."
            )
    else:
        st.warning("Résultat de cet essai : validation complète non confirmée")
    labels = {
        "success": ("Publiée en test", "✅"),
        "failure": ("Échec — modèle actif conservé" if evidence["retained"] else "Échec", "❌"),
        "skipped": (
            "Non effectuée : candidat refusé" if decision is False else "Non effectuée",
            "➖",
        ),
        "inconsistent": ("Non confirmée : la version servie ne correspond pas au candidat", "❌"),
    }
    if publication == "skipped" and decision is False and evidence["retained"] and verified:
        labels["skipped"] = ("Non effectuée : candidat refusé — actif conservé", "✅")
    text, icon = labels.get(publication, ("Non vérifiée", "⬜"))
    verification_row("Publication", text, icon)
    version = evidence["served"]
    verification_row(
        "Version servie en fin de workflow",
        f"{version}{' · conservée' if evidence['retained'] else ''}" if version else "Non vérifiée",
        "✅" if version else "⬜",
    )
    if comparison:
        with st.expander("Comparaison du candidat", expanded=False):
            rows = []
            limits = comparison.get("limits", {})
            for key, label, divisor, digits in (
                ("macro_f1", "Macro-F1", 1, 4),
                ("count_mae", "Erreur de comptage", 1, 4),
                ("size_bytes", "Taille (Mo)", 1e6, 2),
                ("latency_ms", "Latence sur le runner (ms)", 1, 1),
            ):
                if key in ("macro_f1", "count_mae"):
                    condition = f"{'≥' if key == 'macro_f1' else '≤'} {comparison['active'][key]:.{digits}f}"
                elif key in limits:
                    condition = (
                        f"{'≤' if key == 'size_bytes' else '<'} {limits[key] / divisor:.{digits}f}"
                    )
                else:
                    condition = "Limite non enregistrée dans cet ancien rapport"
                rows.append(
                    {
                        "Critère": label,
                        "Condition": condition,
                        "Actif": f"{comparison['active'][key] / divisor:.{digits}f}",
                        "Candidat": f"{comparison['candidate'][key] / divisor:.{digits}f}",
                        "Résultat": "✅ Respectée"
                        if comparison["checks"][key]
                        else "❌ Non respectée",
                    }
                )
            if "same_evaluation_inputs" in comparison["checks"]:
                rows.append(
                    {
                        "Critère": "Données d’évaluation",
                        "Condition": "Identiques pour les deux modèles",
                        "Actif": "—",
                        "Candidat": "—",
                        "Résultat": "✅ Respectée"
                        if comparison["checks"]["same_evaluation_inputs"]
                        else "❌ Non respectée",
                    }
                )
            st.table(rows)


def show_activities(database):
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
                    f"{GRAFANA_DASHBOARD}?{query}",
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
        st.link_button("Ouvrir Grafana", GRAFANA_DASHBOARD)


@st.fragment(run_every=10 if GITHUB_REPOSITORY else None)
def show_replays(database):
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
            and not checked
            and (
                not GITHUB_REPOSITORY
                or not (GITHUB_TOKEN_FILE or environ.get("PIAF_REVIEW_GITHUB_TOKEN"))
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
                        training = "Préparation automatique des photos par le workflow"
                    if checked:
                        run = checked["run"]
                    elif not GITHUB_REPOSITORY:
                        workflow, icon = "Bloqué : GitHub non connecté", "⚠️"
                    elif not (GITHUB_TOKEN_FILE or environ.get("PIAF_REVIEW_GITHUB_TOKEN")):
                        workflow, icon = "Bloqué : accès GitHub manquant", "⚠️"
                    else:
                        try:
                            if runs_cache is None:
                                runs_cache = test_runs(GITHUB_REPOSITORY, GITHUB_TOKEN_FILE)
                            matches = runs_cache.get(f"test · {result['version']}", [])
                            if not matches:
                                connected = alertmanager_connected(
                                    environ.get("PIAF_REVIEW_PROMETHEUS_URL")
                                    or environ["PIAF_PROMETHEUS_URL"]
                                )
                                if not connected:
                                    workflow, icon = "Bloqué : Alertmanager absent", "⚠️"
                            else:
                                # A preflight can be followed by a manual training/recovery
                                # for the same feedback. Follow the latest explicit attempt.
                                run = max(matches, key=lambda item: item["id"])
                                workflow = "En cours" if run["status"] != "completed" else "Terminé"
                                if run["status"] == "completed":
                                    checked = validate_workflow(
                                        GITHUB_REPOSITORY, run, GITHUB_TOKEN_FILE, details=True
                                    )
                                    save_verification(database, record["id"], checked)
                        except (OSError, ValueError, KeyError) as error:
                            workflow, icon = f"Non validé : {error}", "❌"
                    if checked:
                        proof = checked["proof"]
                        workflow, icon = "Workflow vérifié", "✅"
                        training = "Exécuté et vérifié"
                        publication = (
                            "Publiée en test"
                            if checked["publication"] == "success"
                            else "Refusée : modèle actif conservé"
                        )
                        served = "Contrôlée par le workflow"
                    elif run and run["status"] == "completed":
                        training = (
                            "Non vérifié : le workflow a échoué"
                            if run["conclusion"] != "success"
                            else "Non vérifié : consulter le workflow"
                        )
                        publication = "Non vérifiée : consulter le workflow"
                    verification_row("Workflow", workflow, icon)
                    evidence = None
                    if run and run["status"] == "completed":
                        try:
                            evidence = workflow_evidence(
                                GITHUB_REPOSITORY, run["id"], run["run_attempt"], GITHUB_TOKEN_FILE
                            )
                            if evidence and evidence["observed_version"] != result["version"]:
                                raise ValueError("Les preuves correspondent à un autre rejeu.")
                        except (OSError, ValueError, KeyError) as error:
                            evidence = None
                            st.caption(f"Résultats détaillés indisponibles : {error}")
                    if evidence:
                        show_model_evidence(evidence, verified=bool(checked))
                    else:
                        verification_row(
                            "Réentraînement",
                            training,
                            "✅" if proof else "❌" if training.startswith("Non vérifié") else "⏳",
                        )
                        verification_row(
                            "Décision de publication",
                            "Preuve indisponible"
                            if run and run["status"] == "completed"
                            else "En attente",
                        )
                        verification_row("Publication", publication, "✅" if proof else "⬜")
                        verification_row("Version servie", served, "✅" if proof else "⬜")
                    if run:
                        st.link_button(f"Voir le workflow · #{record['id']}", run["html_url"])
                        if run["status"] == "completed" and not checked:
                            with st.expander("Détails de l’échec", expanded=False):
                                details_key = f"failure-details-{run['id']}-{run['run_attempt']}"
                                if st.button(
                                    "Charger les détails GitHub", key=f"failure-{record['id']}"
                                ):
                                    try:
                                        st.session_state[details_key] = workflow_failure(
                                            GITHUB_REPOSITORY, run, GITHUB_TOKEN_FILE
                                        )
                                    except (OSError, ValueError, KeyError) as error:
                                        st.caption(f"Détails GitHub indisponibles : {error}")
                                if failure := st.session_state.get(details_key):
                                    for step in failure["steps"]:
                                        st.markdown(f"**Étape en échec : {step['name']}**")
                                        st.link_button(
                                            f"Ouvrir le journal · {step['name']} · #{record['id']}",
                                            step["url"],
                                        )
                                        if step["excerpt"]:
                                            st.code(step["excerpt"], language="text")
                                    if failure["warning"]:
                                        st.caption(failure["warning"])
                    if proof:
                        st.link_button(f"Voir la preuve · #{record['id']}", proof)
                    elif evidence:
                        st.link_button(f"Voir les preuves · #{record['id']}", evidence["proof"])
            st.markdown("**Preuves enregistrées**")
            st.json({"résultat_envoi": result, "vérification_workflow": checked}, expanded=1)
            if output:
                st.code(output, language="text")
    if len(records) > limit and st.button("Charger +", key="load-more-feedback"):
        st.session_state.feedback_history_limit = limit + 3
        st.rerun()


st.set_page_config(page_title="Simulateur PIAF")
st.markdown("<style>.block-container { padding-top: 2rem; }</style>", unsafe_allow_html=True)
st.title("Simulateur PIAF")


def job_signature(job):
    return tuple(job[key] for key in ("kind", "id", "stage", "progress")) if job else None


running_job = active(DATABASE)
busy = running_job is not None
if running_job:
    st.session_state.focused_simulation = (running_job["kind"], running_job["id"])
st.session_state["job_signature"] = job_signature(running_job)

defaults = HistorySettings()
st.subheader("Simuler l’activité de l’application")
with st.form("simulation"):
    users_col, hours_col, gap_col = st.columns(3)
    users = users_col.number_input("Utilisateurs", 1, MAX_USERS, defaults.users, key="users")
    hours = hours_col.number_input("Période (h)", 1, MAX_HISTORY_HOURS, defaults.hours, key="hours")
    gap = gap_col.number_input(
        "Intervalle moyen (min)",
        15,
        2880,
        defaults.average_gap_minutes,
        key="gap",
        help="Délai entre deux photos d’un même utilisateur.",
    )

    with st.expander("Paramètres avancés"):
        gap_variation = st.number_input(
            "Variation de l’intervalle (%)",
            0,
            40,
            round(defaults.gap_variation * 100),
            key="gap_variation",
        )
        values_col, variation_col = st.columns(2)
        latency = values_col.number_input(
            "Latence moyenne (ms)",
            20,
            2000,
            int(defaults.model.average_latency_ms),
            key="latency",
        )
        latency_variation = variation_col.number_input(
            "Variation de la latence (%)",
            0,
            100,
            round(defaults.model.latency_variation * 100),
            key="latency_variation",
        )
        threshold = values_col.number_input(
            "Seuil d’abstention moyen (%)",
            0,
            100,
            round(defaults.model.average_abstention_threshold * 100),
            key="threshold",
            help="Le modèle s’abstient si sa confiance passe sous ce seuil.",
        )
        threshold_variation = variation_col.number_input(
            "Variation du seuil (%)",
            0,
            100,
            round(defaults.model.abstention_variation * 100),
            key="threshold_variation",
        )
        birds = values_col.number_input(
            "Oiseaux par photo (moy.)",
            0.0,
            3.0,
            defaults.model.average_birds,
            step=0.1,
            key="birds",
        )
        birds_variation = variation_col.number_input(
            "Variation des oiseaux (%)",
            0,
            100,
            round(defaults.model.bird_count_variation * 100),
            key="birds_variation",
        )

    submitted = st.form_submit_button("Simuler l’activité", type="primary", disabled=busy)

if submitted:
    settings = HistorySettings(
        users=users,
        hours=hours,
        average_gap_minutes=gap,
        gap_variation=gap_variation / 100,
        model=replace(
            defaults.model,
            average_latency_ms=latency,
            latency_variation=latency_variation / 100,
            average_abstention_threshold=threshold / 100,
            abstention_variation=threshold_variation / 100,
            average_birds=birds,
            bird_count_variation=birds_variation / 100,
        ),
    )
    try:
        run_id, _ = start_activity(DATABASE, settings)
    except SimulationBusyError as error:
        st.warning(str(error))
    else:
        st.session_state.focused_simulation = ("activity", run_id)
        st.rerun()

show_activities(DATABASE)

review_api = environ.get("PIAF_REVIEW_API_URL")
if review_api:
    st.subheader("Simuler les retours de l’application")
    with st.form("app-feedback"):
        left, right = st.columns(2)
        objects = left.number_input("Oiseaux évalués", 1, 100, 30, key="feedback-objects")
        corrections = right.number_input("Espèces corrigées", 0, 100, 6, key="feedback-corrections")
        replay = st.form_submit_button("Simuler les retours", type="primary", disabled=busy)
    lot_options = training_options(objects)
    if replay and corrections > objects:
        st.error("Le nombre d’espèces corrigées ne peut pas dépasser le nombre d’oiseaux évalués.")
        replay = False
    if replay:
        try:
            if GITHUB_REPOSITORY and objects >= 30 and corrections * 5 >= objects:
                require_idle_training(GITHUB_REPOSITORY, GITHUB_TOKEN_FILE)
            run_id, _ = start_feedback(
                DATABASE,
                review_api,
                environ.get("PIAF_REVIEW_PROMETHEUS_URL") or environ["PIAF_PROMETHEUS_URL"],
                objects,
                corrections,
                lot_options,
            )
        except SimulationBusyError as error:
            st.warning(str(error))
        except (OSError, ValueError) as error:
            st.error(f"Lancement refusé : {error}")
        else:
            st.session_state.focused_simulation = ("feedback", run_id)
            st.rerun()
    show_replays(DATABASE)

    st.subheader("Simuler un réentraînement")
    st.caption(
        "GitHub prépare 30 photos déjà étiquetées et vérifie la pipeline sans GPU. "
        "Le dernier entraînement se lance explicitement dans GitHub avec check_only=false. "
        "Les photos proviennent du jeu d’entraînement existant."
    )
    if st.button("Simuler un réentraînement", type="primary", disabled=busy):
        try:
            if not GITHUB_REPOSITORY:
                raise ValueError("Le dépôt GitHub n’est pas configuré sur la VM.")
            require_idle_training(GITHUB_REPOSITORY, GITHUB_TOKEN_FILE)
            st.session_state.automatic_training = dispatch_training(
                GITHUB_REPOSITORY, GITHUB_TOKEN_FILE
            )
        except (OSError, ValueError) as error:
            st.error(f"Lancement du réentraînement impossible : {error}")

    @st.fragment(run_every="10s")
    def show_automatic_training():
        version = st.session_state.get("automatic_training")
        if not version:
            return
        try:
            runs = test_runs(GITHUB_REPOSITORY, GITHUB_TOKEN_FILE).get(f"test · {version}", [])
            if not runs:
                st.info("Demande acceptée par GitHub. Le workflow va apparaître ici.")
                return
            run = runs[0]
            st.link_button("Voir le réentraînement dans GitHub", run["html_url"])
            if run["status"] != "completed":
                st.info("Réentraînement en cours dans GitHub.")
            else:
                proof = validate_workflow(GITHUB_REPOSITORY, run, GITHUB_TOKEN_FILE)
                st.success("Entraînement, comparaison et version servie vérifiés.")
                st.link_button("Voir les preuves", proof)
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Réentraînement non validé : {error}")

    show_automatic_training()


@st.fragment(run_every=1)
def follow_execution():
    if job_signature(active(DATABASE)) != st.session_state["job_signature"]:
        st.rerun()


follow_execution()
