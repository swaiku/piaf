"""Generate simulated PIAF traffic for Grafana dashboards."""

import csv
from dataclasses import replace
from os import environ
from pathlib import Path
from tempfile import gettempdir

import streamlit as st

from history import MAX_HISTORY_HOURS, MAX_USERS, HistorySettings
from history_views import show_activities
from history_views import show_replays as render_replays
from review_runs import dispatch_training, test_runs, validate_workflow
from run_history import SimulationBusyError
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


@st.fragment(run_every=10 if GITHUB_REPOSITORY else None)
def show_replays(database):
    render_replays(database, GITHUB_REPOSITORY, GITHUB_TOKEN_FILE)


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

show_activities(DATABASE, GRAFANA_DASHBOARD)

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
        else:
            st.session_state.focused_simulation = ("feedback", run_id)
            st.rerun()
    show_replays(DATABASE)

    st.subheader("Simuler un réentraînement")
    st.caption(
        "GitHub prépare 30 photos déjà étiquetées, simule 6 corrections et entraîne un modèle "
        "dans l’espace de simulation. Les photos proviennent du jeu d’entraînement existant."
    )
    if st.button("Simuler un réentraînement", type="primary", disabled=busy):
        try:
            if not GITHUB_REPOSITORY:
                raise ValueError("Le dépôt GitHub n’est pas configuré sur la VM.")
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
            runs = test_runs(GITHUB_REPOSITORY, GITHUB_TOKEN_FILE).get(f"P4 · test · {version}", [])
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
