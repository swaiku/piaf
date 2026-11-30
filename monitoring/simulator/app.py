"""Generate simulated PIAF traffic for Grafana dashboards."""

from dataclasses import replace
from os import environ
from urllib.parse import urlencode

import streamlit as st

from history import MAX_HISTORY_HOURS, MAX_USERS, HistorySettings, load_demo_history

GRAFANA_DASHBOARD = environ.get("PIAF_GRAFANA_URL", "http://127.0.0.1:3000").rstrip("/") + "/d/piaf-model-usage"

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
