import streamlit as st

from config.settings import (
    PROJECT_NAME,
    EXERCISES,
    AUTHORS
)

st.set_page_config(
    page_title=PROJECT_NAME,
    page_icon="🏋️",
    layout="wide"
)

st.title("🏋️ Smart Gym Assistant")

st.subheader(
    "Votre coach sportif intelligent"
)

st.write(
    "Reconnaissance des exercices, "
    "comptage des répétitions et correction "
    "des mouvements en temps réel."
)

st.sidebar.title("Séance sportive")

st.sidebar.selectbox(
    "Mode de reconnaissance",
    ["Automatique"] + EXERCISES
)

st.subheader("Exercices disponibles")

columns = st.columns(3)

for index, exercise in enumerate(EXERCISES):

    columns[index % 3].metric(
        exercise,
        0
    )

st.divider()

st.subheader("Analyse en direct")

st.info(
    "Le moteur de coaching en direct "
    "sera intégré dans les prochaines étapes."
)

st.subheader("Bilan de séance")

col1, col2, col3 = st.columns(3)

col1.metric("Répétitions totales", 0)
col2.metric("Correctes", 0)
col3.metric("À corriger", 0)

st.divider()

st.caption(
    "Réalisé par : " + " et ".join(AUTHORS)
)