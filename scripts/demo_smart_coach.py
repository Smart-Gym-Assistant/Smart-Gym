
import time
from collections import deque

import cv2
import joblib
import numpy as np
import pandas as pd

from config.settings import (
    CAMERA_INDEX,
    EXERCISE_MODEL_PATH,
    WINDOW_SIZE,
    WINDOW_STRIDE,
    TARGET_FPS,
    MIN_EXERCISE_CONFIDENCE
)

from src.pose_detector import PoseDetector
from src.pose_visualizer import draw_pose

from src.features import (
    extract_frame_features,
    summarize_window
)

from src.repetition_counter import RepetitionCounter
from src.quality_predictor import QualityPredictor
from src.quality_smoother import QualitySmoother
from src.feedback_engine import get_feedback


def run_smart_coach():

    # ==========================================
    # 1. Chargement des modeles
    # ==========================================

    bundle = joblib.load(EXERCISE_MODEL_PATH)

    exercise_model = bundle["model"]

    feature_columns = bundle["feature_columns"]

    quality_predictor = QualityPredictor()

    quality_smoother = QualitySmoother()

    repetition_counter = RepetitionCounter()

    # ==========================================
    # 2. Initialisation des variables
    # ==========================================

    buffer = deque(maxlen=WINDOW_SIZE)

    exercise = "unknown"

    confidence = 0.0

    quality = "unknown"

    quality_score = 0.0

    feedback = {
        "status": "unknown",
        "message": "Placez-vous devant la camera.",
        "color": (0, 255, 255)
    }

    last_sample = None

    samples_since_prediction = 0

    interval = 1000 / TARGET_FPS

    start_time = time.monotonic()

    # ==========================================
    # 3. Initialisation de la webcam
    # ==========================================

    camera = cv2.VideoCapture(CAMERA_INDEX)

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)

    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    try:

        if not camera.isOpened():

            raise RuntimeError("Camera indisponible.")

        with PoseDetector() as detector:

            while True:

                success, frame = camera.read()

                if not success:

                    break

                timestamp = int(
                    (time.monotonic() - start_time) * 1000
                )

                # ==================================
                # 4. Detection de la pose
                # ==================================

                landmarks, world = detector.detect(
                    frame,
                    timestamp
                )

                # ==================================
                # 5. Gestion de la perte de detection
                # ==================================

                if landmarks is None or world is None:

                    buffer.clear()

                    samples_since_prediction = 0

                    last_sample = None

                    exercise = "unknown"

                    confidence = 0.0

                    quality = "unknown"

                    quality_score = 0.0

                    quality_smoother.reset()

                    # Annule le cycle incomplet
                    # sans perdre les repetitions precedentes.

                    repetition_counter.update(
                        "unknown",
                        None,
                        None,
                        timestamp
                    )

                    feedback = {
                        "status": "unknown",
                        "message": (
                            "Placez-vous devant la camera."
                        ),
                        "color": (0, 255, 255)
                    }

                else:

                    # ==============================
                    # 6. Verification du delai
                    # ==============================

                    if (
                        last_sample is not None
                        and timestamp - last_sample > 500
                    ):

                        buffer.clear()

                        samples_since_prediction = 0

                        last_sample = None

                        exercise = "unknown"

                        confidence = 0.0

                        quality = "unknown"

                        quality_score = 0.0

                        quality_smoother.reset()

                        repetition_counter.update(
                            "unknown",
                            None,
                            None,
                            timestamp
                        )

                        feedback = {
                            "status": "unknown",
                            "message": (
                                "Analyse du mouvement..."
                            ),
                            "color": (0, 255, 255)
                        }

                    # ==============================
                    # 7. Extraction des features
                    # ==============================

                    if (
                        last_sample is None
                        or timestamp - last_sample >= interval
                    ):

                        last_sample = timestamp

                        frame_features = (
                            extract_frame_features(
                                landmarks,
                                world
                            )
                        )

                        buffer.append(frame_features)

                        samples_since_prediction += 1

                        # ==========================
                        # 8. Analyse temporelle
                        # ==========================

                        if (
                            len(buffer) == WINDOW_SIZE
                            and samples_since_prediction
                            >= WINDOW_STRIDE
                        ):

                            samples_since_prediction = 0

                            summary = summarize_window(
                                np.array(buffer)
                            )

                            if summary is not None:

                                X = pd.DataFrame(
                                    [summary],
                                    columns=feature_columns
                                )

                                # ==================
                                # 9. Reconnaissance
                                # ==================

                                probabilities = (
                                    exercise_model
                                    .predict_proba(X)[0]
                                )

                                best = int(
                                    np.argmax(probabilities)
                                )

                                confidence = float(
                                    probabilities[best]
                                )

                                if (
                                    confidence
                                    >= MIN_EXERCISE_CONFIDENCE
                                ):

                                    exercise = str(
                                        exercise_model
                                        .classes_[best]
                                    )

                                    # ==============
                                    # 10. Qualite
                                    # ==============

                                    quality_result = (
                                        quality_predictor
                                        .predict(exercise, X)
                                    )

                                    quality, quality_score = (
                                        quality_smoother.update(
                                            exercise,
                                            quality_result[
                                                "quality"
                                            ],
                                            quality_result[
                                                "score"
                                            ]
                                        )
                                    )

                                    # ==============
                                    # 11. Feedback
                                    # ==============

                                    feedback = get_feedback(
                                        exercise,
                                        quality,
                                        quality_score
                                    )

                                else:

                                    exercise = "unknown"

                                    quality = "unknown"

                                    quality_score = 0.0

                                    quality_smoother.reset()

                                    feedback = {
                                        "status": "uncertain",
                                        "message": (
                                            "Exercice incertain."
                                        ),
                                        "color": (0, 255, 255)
                                    }

                            else:

                                exercise = "unknown"

                                confidence = 0.0

                                quality = "unknown"

                                quality_score = 0.0

                                quality_smoother.reset()

                                feedback = {
                                    "status": "uncertain",
                                    "message": (
                                        "Pose insuffisante."
                                    ),
                                    "color": (0, 255, 255)
                                }

                        # ==========================
                        # 12. Comptage des repetitions
                        # ==========================

                        # Le compteur est appele a chaque
                        # image echantillonnee, pas seulement
                        # lors d'une prediction du modele.

                        new_repetitions = (
                            repetition_counter.update(
                                exercise,
                                landmarks,
                                world,
                                timestamp
                            )
                        )

                        if new_repetitions > 0:

                            print(
                                f"{exercise} : "
                                f"{repetition_counter.get_count(exercise)}"
                                f" repetitions"
                            )

                    # ==============================
                    # 13. Dessiner le squelette
                    # ==============================

                    frame = draw_pose(
                        frame,
                        landmarks
                    )

                # ==================================
                # 14. Recuperer les compteurs
                # ==================================

                repetitions = (
                    repetition_counter.get_count(exercise)
                )

                total_repetitions = (
                    repetition_counter.get_total()
                )

                # ==================================
                # 15. Affichage de l'exercice
                # ==================================

                display_exercise = (
                    exercise.replace("_", " ").title()
                    if exercise != "unknown"
                    else "Analyse..."
                )

                cv2.putText(
                    frame,
                    f"Exercice : {display_exercise}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Confiance : {confidence:.1%}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # ==================================
                # 16. Affichage des repetitions
                # ==================================

                cv2.putText(
                    frame,
                    f"Repetitions : {repetitions}",
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 200, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Total : {total_repetitions}",
                    (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # ==================================
                # 17. Affichage de la qualite
                # ==================================

                quality_labels = {
                    "good": "Correct",
                    "bad": "Incorrect",
                    "unknown": "En attente",
                    "uncertain": "Analyse..."
                }

                display_quality = quality_labels.get(
                    feedback["status"],
                    "En attente"
                )

                cv2.putText(
                    frame,
                    f"Qualite : {display_quality}",
                    (20, 185),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    feedback["color"],
                    2
                )

                score_text = (
                    f"Score qualite : {quality_score:.1%}"
                    if feedback["status"] in ["good", "bad"]
                    else "Score qualite : --"
                )

                cv2.putText(
                    frame,
                    score_text,
                    (20, 220),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    feedback["color"],
                    2
                )

                # ==================================
                # 18. Affichage du feedback
                # ==================================

                cv2.putText(
                    frame,
                    feedback["message"],
                    (20, 255),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    feedback["color"],
                    2
                )

                # Message de navigation

                cv2.putText(
                    frame,
                    "Q: Quitter | R: Reinitialiser",
                    (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                # ==================================
                # 19. Afficher la webcam
                # ==================================

                cv2.imshow(
                    "Smart Gym Assistant",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):

                    break

                if key == ord("r"):

                    repetition_counter.reset()

                    quality_smoother.reset()

                    buffer.clear()

                    samples_since_prediction = 0

                    last_sample = None

                    exercise = "unknown"

                    confidence = 0.0

                    quality = "unknown"

                    quality_score = 0.0

                    feedback = {
                        "status": "unknown",
                        "message": "Nouvelle seance.",
                        "color": (0, 255, 255)
                    }

                    print("Compteurs reinitialises.")

    finally:

        # ======================================
        # 20. Bilan de la seance
        # ======================================

        camera.release()

        cv2.destroyAllWindows()

        print("\n" + "=" * 45)

        print("BILAN DE LA SEANCE")

        print("=" * 45)

        for name in repetition_counter.counters:

            count = repetition_counter.get_count(name)

            print(f"{name}: {count} repetitions")

        print("-" * 45)

        print(
            "Total :",
            repetition_counter.get_total()
        )


if __name__ == "__main__":

    run_smart_coach()
