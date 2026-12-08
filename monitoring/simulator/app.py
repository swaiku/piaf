"""Generate simulated PIAF traffic for Grafana dashboards."""

from contextlib import closing
from dataclasses import replace
from os import environ
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from tempfile import gettempdir
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode

import streamlit as st

from history import MAX_HISTORY_HOURS, MAX_USERS, HistorySettings, load_demo_history
from review_runs import alertmanager_connected, evidence_url, test_runs

GRAFANA_DASHBOARD = environ.get("PIAF_GRAFANA_URL", "http://127.0.0.1:3000").rstrip("/") + "/d/piaf-model-usage"
GITHUB_REPOSITORY = environ.get("PIAF_REVIEW_GITHUB_REPOSITORY")
GITHUB_TOKEN_FILE = environ.get("PIAF_REVIEW_GITHUB_TOKEN_FILE")


@st.fragment(run_every=10 if GITHUB_REPOSITORY else None)
def show_replays(database):
    with closing(sqlite3.connect(database)) as connection:
        recent = connection.execute(
            "SELECT id, finished_at, passed, output FROM replays ORDER BY id DESC LIMIT 2"
        ).fetchall()
    st.subheader("Derniers rejeux")
    if not recent:
        st.caption("Aucun rejeu enregistré pour l’instant.")
        return

    runs = {}
    actions_error = None
    routing = None
    if GITHUB_REPOSITORY and any(passed for _, _, passed, _ in recent):
        try:
            routing = alertmanager_connected(
                environ.get("PIAF_REVIEW_PROMETHEUS_URL") or environ["PIAF_PROMETHEUS_URL"]
            )
        except (OSError, ValueError, KeyError):
            pass
        if GITHUB_TOKEN_FILE or environ.get("PIAF_REVIEW_GITHUB_TOKEN"):
            try:
                runs = test_runs(GITHUB_REPOSITORY, GITHUB_TOKEN_FILE)
            except HTTPError as error:
                actions_error = (
                    "Workflow P4 introuvable ou inaccessible (HTTP 404)."
                    if error.code == 404 else f"GitHub Actions indisponible (HTTP {error.code})."
                )
            except (OSError, ValueError, KeyError):
                actions_error = "Impossible de lire l’état de GitHub Actions."
        else:
            actions_error = "Accès en lecture à GitHub Actions absent sur ce simulateur."

    for index, (replay_id, finished_at, passed, output) in enumerate(recent):
        status = "✅ Rejeu Prometheus réussi" if passed else "❌ Rejeu Prometheus échoué"
        with st.expander(f"{status} · {finished_at} UTC", expanded=index == 0):
            if passed:
                st.success("Rejeu réussi. Prometheus a confirmé les deux scénarios.")
                st.markdown("- **5 désaccords sur 30** · Aucune alerte, aucune demande de revue.\n"
                            "- **6 désaccords sur 30** · Alerte déclenchée, demande de revue créée.")
                versions = dict(re.findall(r"^(normal|degraded) \| model_version=(\S+)", output, re.MULTILINE))
                matches = {}
                if GITHUB_REPOSITORY and not actions_error:
                    for scenario, version in versions.items():
                        matches[scenario] = runs.get(f"P4 · test · {version}", [])
                degraded_runs = matches.get("degraded", [])
                run = next(iter(degraded_runs), None)
                if matches:
                    st.write(f"**Runs GitHub observés** · 5/30 : {len(matches.get('normal', []))} "
                             f"· 6/30 : {len(degraded_runs)}")
                    if matches.get("normal") or len(degraded_runs) > 1:
                        st.error("Nombre de runs inattendu pour ce rejeu.")
                st.markdown("**Réentraînement GitHub Actions · scénario à 6/30**")
                if not GITHUB_REPOSITORY:
                    st.caption("GitHub Actions non connecté à ce simulateur.")
                elif not run:
                    if routing is False:
                        st.warning("Prometheus ne détecte aucun Alertmanager actif. L’alerte ne peut pas être transmise.")
                    elif routing is True:
                        st.info("Prometheus détecte un Alertmanager actif.")
                    if actions_error:
                        st.warning(actions_error)
                    elif routing is not False:
                        st.info("Aucun run trouvé pour cette version de test.")
                    st.link_button("Ouvrir les exécutions GitHub", f"https://github.com/{GITHUB_REPOSITORY}/actions")
                    st.caption("Déduplication du webhook et preuve d’entraînement · pas encore vérifiées.")
                else:
                    if run["status"] != "completed":
                        st.info("En cours" if run["status"] == "in_progress" else "En attente sur GitHub")
                    elif run["conclusion"] == "success":
                        st.success("Workflow terminé avec succès. La preuve contient la décision de publication.")
                    elif run["conclusion"] == "cancelled":
                        st.warning("Workflow annulé.")
                    else:
                        st.error(f"Workflow terminé avec le statut {run['conclusion']}.")
                    st.link_button("Ouvrir le run", run["html_url"])
                    if run["status"] == "completed":
                        try:
                            url = evidence_url(GITHUB_REPOSITORY, run, GITHUB_TOKEN_FILE)
                        except (URLError, OSError, ValueError):
                            st.warning("Impossible de lire les artefacts de ce run.")
                        else:
                            if url:
                                st.link_button("Télécharger la preuve", url)
                                st.code(
                                    f"gh run download {run['id']} --repo {GITHUB_REPOSITORY} "
                                    f"--name model-evidence-{run['id']}-{run['run_attempt']} --dir p4-evidence\n"
                                    "uv run --no-project --with pyyaml --python 3.12 "
                                    "python monitoring/alerts/verify_model_evidence.py p4-evidence",
                                    language="bash",
                                )
                            else:
                                st.caption("Aucun artefact de preuve disponible pour cette tentative.")
            else:
                st.error("Rejeu échoué. Ouvre le journal pour voir l’erreur.")
            if st.checkbox("Afficher les versions et le journal", key=f"review-log-{replay_id}"):
                st.code(output, language="text")


st.set_page_config(page_title="Simulateur Prometheus")
st.title("Simulateur Prometheus")

defaults = HistorySettings()
with st.form("simulation"):
    users_col, hours_col, gap_col = st.columns(3)
    users = users_col.number_input("Utilisateurs", 1, MAX_USERS, defaults.users, key="users")
    hours = hours_col.number_input("Période (h)", 1, MAX_HISTORY_HOURS, defaults.hours, key="hours")
    gap = gap_col.number_input(
        "Intervalle moyen (min)", 15, 2880, defaults.average_gap_minutes, key="gap",
        help="Délai entre deux photos d’un même utilisateur.",
    )

    with st.expander("Paramètres avancés"):
        gap_variation = st.number_input(
            "Variation de l’intervalle (%)", 0, 40, round(defaults.gap_variation * 100),
            key="gap_variation",
        )
        values_col, variation_col = st.columns(2)
        latency = values_col.number_input(
            "Latence moyenne (ms)", 20, 2000, int(defaults.model.average_latency_ms), key="latency",
        )
        latency_variation = variation_col.number_input(
            "Variation de la latence (%)", 0, 100, round(defaults.model.latency_variation * 100),
            key="latency_variation",
        )
        threshold = values_col.number_input(
            "Seuil d’abstention moyen (%)", 0, 100,
            round(defaults.model.average_abstention_threshold * 100), key="threshold",
            help="Le modèle s’abstient si sa confiance passe sous ce seuil.",
        )
        threshold_variation = variation_col.number_input(
            "Variation du seuil (%)", 0, 100, round(defaults.model.abstention_variation * 100),
            key="threshold_variation",
        )
        birds = values_col.number_input(
            "Oiseaux par photo (moy.)", 0.0, 3.0, defaults.model.average_birds, step=0.1, key="birds",
        )
        birds_variation = variation_col.number_input(
            "Variation des oiseaux (%)", 0, 100, round(defaults.model.bird_count_variation * 100),
            key="birds_variation",
        )

    submitted = st.form_submit_button("Simuler dans Prometheus", type="primary")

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
    st.session_state.pop("history", None)
    with st.spinner("Écriture des métriques dans Prometheus…"):
        try:
            st.session_state.history = load_demo_history(settings)
        except RuntimeError as error:
            st.error(str(error))

history = st.session_state.get("history")
if history:
    simulated_hours = (history.end - history.start).total_seconds() / 3600
    st.success(f"{history.photos} photos simulées sur {simulated_hours:g} h.")
    query = urlencode({
        "from": int(history.start.timestamp() * 1000),
        "to": int(history.end.timestamp() * 1000),
        "var-job": "piaf-simulator",
        "var-simulation": history.instance,
    })
    st.link_button("Voir cette simulation dans Grafana", f"{GRAFANA_DASHBOARD}?{query}")
else:
    st.link_button("Ouvrir Grafana", GRAFANA_DASHBOARD)

review_api = environ.get("PIAF_REVIEW_API_URL")
if review_api:
    st.header("Rejeu P4 sur l’API de test")
    st.write("Envoie deux séries de 30 corrections. À 5 désaccords, l’alerte reste inactive. "
             "À 6, Prometheus doit la déclencher.")
    replay = st.button("Rejouer les retours P4")
    if replay:
        with st.spinner("Envoi des retours et vérification dans Prometheus…"):
            script = Path(__file__).resolve().parents[1] / "alerts" / "verify_review.py"
            try:
                result = subprocess.run(
                    [sys.executable, str(script), "--api-url", review_api,
                     "--prometheus-url", environ.get("PIAF_REVIEW_PROMETHEUS_URL")
                     or environ["PIAF_PROMETHEUS_URL"]],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", timeout=175,
                )
            except subprocess.TimeoutExpired:
                passed, output = False, "Le rejeu a dépassé le délai de vérification."
            else:
                passed, output = result.returncode == 0, result.stdout

    database = environ.get("PIAF_REVIEW_HISTORY_DB", str(Path(gettempdir()) / "piaf-review-history.db"))
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS replays (id INTEGER PRIMARY KEY, "
            "finished_at TEXT DEFAULT CURRENT_TIMESTAMP, passed INTEGER, output TEXT)"
        )
        if replay:
            connection.execute("INSERT INTO replays (passed, output) VALUES (?, ?)", (passed, output))
            connection.execute("DELETE FROM replays WHERE id NOT IN "
                               "(SELECT id FROM replays ORDER BY id DESC LIMIT 2)")
    show_replays(database)
