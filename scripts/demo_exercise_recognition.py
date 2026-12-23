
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

from src.quality_predictor import QualityPredictor
from src.feedback_engine import get_feedback
from src.quality_smoother import QualitySmoother


def run_recognition():

    # 1. Chargement du modele de reconnaissance

    bundle = joblib.load(EXERCISE_MODEL_PATH)

    model = bundle["model"]

    feature_columns = bundle["feature_columns"]

    # 2. Initialisation des modules de qualite

    quality_predictor = QualityPredictor()

    quality_smoother = QualitySmoother()

    quality = "unknown"

    quality_score = 0.0

    feedback = get_feedback(
        "unknown",
        quality,
        quality_score
    )

    # 3. Initialisation du buffer et de la webcam

    buffer = deque(maxlen=WINDOW_SIZE)

    camera = cv2.VideoCapture(CAMERA_INDEX)

    label = "Analyse du mouvement..."

    confidence = 0.0

    last_sample = None

    samples_since_prediction = 0

    interval = 1000 / TARGET_FPS

    start_time = time.monotonic()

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

                # 4. Detection de la pose

                landmarks, world = detector.detect(
                    frame,
                    timestamp
                )

                # 5. Reinitialisation si aucune pose

                if landmarks is None or world is None:

                    buffer.clear()

                    samples_since_prediction = 0

                    last_sample = None

                    label = "Aucune pose"

                    confidence = 0.0

                    quality_smoother.reset()

                    quality = "unknown"

                    quality_score = 0.0

                    feedback = {
                        "status": "unknown",
                        "message": "Placez votre corps devant la camera.",
                        "color": (0, 255, 255)
                    }

                else:

                    frame = draw_pose(
                        frame,
                        landmarks
                    )

                    # 6. Verification du delai entre les images

                    if last_sample is not None:

                        if timestamp - last_sample > 500:

                            buffer.clear()

                            samples_since_prediction = 0

                            last_sample = None

                            label = "Analyse du mouvement..."

                            confidence = 0.0

                            quality_smoother.reset()

                            quality = "unknown"

                            quality_score = 0.0

                            feedback = get_feedback(
                                "unknown",
                                quality,
                                quality_score
                            )

                    # 7. Extraction des caracteristiques

                    if (
                        last_sample is None
                        or timestamp - last_sample >= interval
                    ):

                        last_sample = timestamp

                        features = extract_frame_features(
                            landmarks,
                            world
                        )

                        buffer.append(features)

                        samples_since_prediction += 1

                        # 8. Analyse de la fenetre temporelle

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

                                # 9. Reconnaissance de l'exercice

                                probabilities = (
                                    model.predict_proba(X)[0]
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

                                    label = str(
                                        model.classes_[best]
                                    )

                                    # 10. Prediction de la qualite

                                    result = (
                                        quality_predictor.predict(
                                            label,
                                            X
                                        )
                                    )

                                    # 11. Stabilisation

                                    quality, quality_score = (
                                        quality_smoother.update(
                                            label,
                                            result["quality"],
                                            result["score"]
                                        )
                                    )

                                    # 12. Generation du feedback

                                    feedback = get_feedback(
                                        label,
                                        quality,
                                        quality_score
                                    )

                                else:

                                    label = "Exercice incertain"

                                    quality_smoother.reset()

                                    quality = "unknown"

                                    quality_score = 0.0

                                    feedback = {
                                        "status": "uncertain",
                                        "message": (
                                            "Continuez le mouvement..."
                                        ),
                                        "color": (0, 255, 255)
                                    }

                            else:

                                label = "Pose insuffisante"

                                confidence = 0.0

                                quality_smoother.reset()

                                quality = "unknown"

                                quality_score = 0.0

                                feedback = {
                                    "status": "uncertain",
                                    "message": (
                                        "Verifiez votre position."
                                    ),
                                    "color": (0, 255, 255)
                                }

                # 13. Affichage du nom de l'exercice

                cv2.putText(
                    frame,
                    f"Exercice: {label}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                # 14. Affichage de la confiance

                confidence_text = (
                    f"Confiance: {confidence:.1%}"
                    if landmarks is not None
                    and world is not None
                    else "Confiance: --"
                )

                cv2.putText(
                    frame,
                    confidence_text,
                    (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # 15. Affichage de la qualite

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
                    f"Qualite: {display_quality}",
                    (15, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    feedback["color"],
                    2
                )

                # 16. Affichage du score de qualite

                score_text = (
                    f"Score qualite: {quality_score:.1%}"
                    if feedback["status"] in ["good", "bad"]
                    else "Score qualite: --"
                )

                cv2.putText(
                    frame,
                    score_text,
                    (15, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    feedback["color"],
                    2
                )

                # 17. Affichage du conseil correctif

                cv2.putText(
                    frame,
                    feedback["message"],
                    (15, 165),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    feedback["color"],
                    2
                )

                # 18. Affichage de l'instruction de sortie

                cv2.putText(
                    frame,
                    "Appuyez sur Q pour quitter",
                    (15, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

                # 19. Affichage de la webcam

                cv2.imshow(
                    "Smart Gym - Quality Recognition",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):

                    break

    finally:

        camera.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":

    run_recognition()
