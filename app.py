
import time

import cv2
import pandas as pd
import streamlit as st

from config.settings import (
    CAMERA_INDEX,
    TARGET_FPS
)

from src.coach_engine import (
    CoachEngine,
    EXERCISE_NAMES
)


# =============================================
# Configuration de la page
# =============================================

st.set_page_config(
    page_title="Smart Gym Assistant",
    page_icon="🏋️",
    layout="wide"
)


# =============================================
# Initialisation de la session
# =============================================

if "running" not in st.session_state:
    st.session_state.running = False

if "camera" not in st.session_state:
    st.session_state.camera = None

if "engine" not in st.session_state:
    st.session_state.engine = None

if "start_time" not in st.session_state:
    st.session_state.start_time = None

if "last_state" not in st.session_state:
    st.session_state.last_state = None


# =============================================
# Fonctions de gestion de la webcam
# =============================================

def start_session():

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():

        camera.release()

        st.error("Impossible d'ouvrir la webcam.")

        return

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH, 960
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT, 540
    )

    try:

        engine = CoachEngine()

    except Exception as error:

        camera.release()

        st.error(f"Erreur de chargement : {error}")

        return

    st.session_state.camera = camera

    st.session_state.engine = engine

    st.session_state.start_time = time.monotonic()

    st.session_state.last_state = engine.get_state()

    st.session_state.running = True


def stop_session():

    engine = st.session_state.engine

    camera = st.session_state.camera

    if engine is not None:

        st.session_state.last_state = (
            engine.get_state()
        )

    st.session_state.running = False

    try:

        if camera is not None:
            camera.release()

    finally:

        st.session_state.camera = None

        if engine is not None:

            engine.close()

        st.session_state.engine = None


def reset_session():

    stop_session()

    st.session_state.last_state = None

    st.session_state.start_time = None


def format_duration(seconds):

    seconds = int(seconds)

    minutes, seconds = divmod(seconds, 60)

    return f"{minutes:02d}:{seconds:02d}"


# =============================================
# Menu lateral
# =============================================

st.sidebar.title("Smart Gym")

st.sidebar.caption("Coach sportif intelligent")

page = st.sidebar.radio(
    "Navigation",
    [
        "Coach en direct",
        "Bilan de séance",
        "À propos"
    ]
)

# Libérer la caméra en quittant le coach.

if (
    page != "Coach en direct"
    and st.session_state.running
):

    stop_session()

st.sidebar.divider()

st.sidebar.subheader("Exercices disponibles")

for name in EXERCISE_NAMES.values():

    st.sidebar.write(f"• {name}")

st.sidebar.divider()

st.sidebar.caption(
    "Projet réalisé par Manar Lhouel "
    "et Oumayma Bayar."
)


# =============================================
# Page 1 : Coach en direct
# =============================================

if page == "Coach en direct":

    st.title("Smart Gym Assistant")

    st.caption(
        "Reconnaissance, comptage et analyse "
        "des mouvements en temps réel."
    )

    button1, button2, button3 = st.columns(3)

    with button1:

        if st.button(
            "▶ Démarrer",
            disabled=st.session_state.running,
            use_container_width=True
        ):

            start_session()

            if st.session_state.running:

                st.rerun()

    with button2:

        if st.button(
            "■ Arrêter",
            disabled=not st.session_state.running,
            use_container_width=True
        ):

            stop_session()

            st.rerun()

    with button3:

        if st.button(
            "↻ Réinitialiser",
            use_container_width=True
        ):

            reset_session()

            st.rerun()

    refresh_interval = (
        1.0 / TARGET_FPS
        if st.session_state.running
        else None
    )

    # Rafraîchissement automatique de la caméra.

    @st.fragment(run_every=refresh_interval)
    def live_dashboard():

        frame = None

        state = st.session_state.last_state

        if st.session_state.running:

            try:

                success, frame = (
                    st.session_state.camera.read()
                )

                if not success:

                    raise RuntimeError(
                        "Image de la caméra indisponible."
                    )

                timestamp = int(
                    (
                        time.monotonic()
                        - st.session_state.start_time
                    ) * 1000
                )

                frame, state = (
                    st.session_state.engine.process(
                        frame,
                        timestamp
                    )
                )

                st.session_state.last_state = state

            except Exception as error:

                stop_session()

                st.error(str(error))

                return

        video_col, info_col = st.columns([2, 1])

        with video_col:

            st.subheader("Caméra")

            if frame is not None:

                st.image(
                    frame,
                    channels="BGR",
                    use_container_width=True
                )

            elif not st.session_state.running:

                st.info(
                    "Démarrez une séance pour "
                    "activer la webcam."
                )

        with info_col:

            st.subheader("Analyse sportive")

            state = state or {}

            exercise = state.get(
                "exercise", "unknown"
            )

            exercise_name = EXERCISE_NAMES.get(
                exercise,
                "En attente"
            )

            feedback = state.get(
                "feedback",
                {
                    "status": "unknown",
                    "message": (
                        "En attente d'une séance."
                    )
                }
            )

            st.metric(
                "Exercice reconnu",
                exercise_name
            )

            st.metric(
                "Confiance de reconnaissance",
                f"{state.get('confidence', 0):.1%}"
            )

            st.metric(
                "Répétitions",
                state.get(
                    "current_repetitions", 0
                )
            )

            st.metric(
                "Total de la séance",
                state.get(
                    "total_repetitions", 0
                )
            )

            if feedback["status"] == "good":

                st.success(
                    feedback["message"]
                )

            elif feedback["status"] == "bad":

                st.error(
                    feedback["message"]
                )

            else:

                st.warning(
                    feedback["message"]
                )

            if feedback["status"] in ["good", "bad"]:

                st.metric(
                    "Score du modèle de qualité",
                    f"{state.get('quality_score', 0):.1%}"
                )

            st.metric(
                "Durée de la séance",
                format_duration(
                    state.get("duration", 0)
                )
            )

    live_dashboard()


# =============================================
# Page 2 : Bilan de séance
# =============================================

elif page == "Bilan de séance":

    st.title("Bilan de la séance")

    state = st.session_state.last_state

    if state is None:

        st.info("Aucune séance enregistrée.")

    else:

        rows = []

        for exercise, name in EXERCISE_NAMES.items():

            rows.append({
                "Exercice": name,
                "Répétitions": state["counts"].get(
                    exercise, 0
                )
            })

        df = pd.DataFrame(rows)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total répétitions",
            int(df["Répétitions"].sum())
        )

        col2.metric(
            "Exercices réalisés",
            int((df["Répétitions"] > 0).sum())
        )

        col3.metric(
            "Durée",
            format_duration(state["duration"])
        )

        st.subheader("Répartition des répétitions")

        st.bar_chart(
            df.set_index("Exercice")["Répétitions"]
        )

        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True
        )

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="Télécharger le bilan CSV",
            data=csv_data,
            file_name="bilan_smart_gym.csv",
            mime="text/csv"
        )


# =============================================
# Page 3 : À propos
# =============================================

elif page == "À propos":

    st.title("À propos du projet")

    st.markdown(
        """
        ## Smart Gym Assistant

        Application intelligente de coaching sportif
        utilisant la vision par ordinateur et
        le Machine Learning.

        ### Fonctionnalités

        - Détection du corps humain avec MediaPipe.
        - Reconnaissance automatique de sept exercices.
        - Comptage des répétitions.
        - Classification des mouvements.
        - Feedback en temps réel.
        - Export du bilan sportif.

        ### Technologies

        Python, OpenCV, MediaPipe, NumPy, Pandas,
        Scikit-learn et Streamlit.

        ### Réalisé par

        - Manar Lhouel
        - Oumayma Bayar

        Application expérimentale : la classification
        de qualité constitue une estimation du modèle,
        et ne garantit pas une exécution sans risque.
        """
    )
