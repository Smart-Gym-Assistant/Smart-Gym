import streamlit as st

from config.settings import PROJECT_NAME
from config.settings import AUTHORS
from config.settings import EXERCISES

st.set_page_config(
    page_title=PROJECT_NAME,
    page_icon="🏋️",
    layout="wide"
)

st.title("🏋️ Smart Gym Assistant")

st.subheader("Coach sportif intelligent")

st.write(
    "Application de Computer Vision basée "
    "sur le Landmark Tracking."
)

st.sidebar.title("Menu")

st.sidebar.selectbox(
    "Mode d'utilisation",
    ["Vidéo", "Webcam"]
)

st.subheader("Exercices pris en charge")

col1, col2, col3 = st.columns(3)

for col, exercise in zip(
    [col1, col2, col3],
    EXERCISES
):
    col.metric(exercise, 0, delta=None)

st.info("J1 : Initialisation du projet.")

st.divider()

st.write("Réalisé par :")

for author in AUTHORS:
    st.write(f"- {author}")