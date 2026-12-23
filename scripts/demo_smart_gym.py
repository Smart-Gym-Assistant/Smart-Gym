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
    MIN_EXERCISE_CONFIDENCE,
    MAX_POSE_GAP_MS
)

from src.pose_detector import PoseDetector
from src.pose_visualizer import draw_pose

from src.features import (
    extract_frame_features,
    summarize_window
)

from src.repetition_counter import RepetitionCounter
from src.quality_classifier import QualityClassifier


def run_smart_gym():

    bundle = joblib.load(EXERCISE_MODEL_PATH)

    exercise_model = bundle["model"]

    feature_columns = bundle["feature_columns"]

    quality_model = QualityClassifier()

    counter = RepetitionCounter()

    buffer = deque(maxlen=WINDOW_SIZE)

    exercise = "unknown"

    candidate = None

    candidate_hits = 0

    confidence = 0.0

    quality = "unknown"

    quality_confidence = 0.0

    last_sample = None

    samples = 0

    interval = 1000 / TARGET_FPS

    camera = cv2.VideoCapture(CAMERA_INDEX)

    start_time = time.monotonic()

    try:

        if not camera.isOpened():

            raise RuntimeError("Camera indisponible")

        with PoseDetector() as detector:

            while True:

                success, frame = camera.read()

                if not success:

                    break

                timestamp = int(

                    (time.monotonic() - start_time) * 1000
                )

                landmarks, world = detector.detect(

                    frame,

                    timestamp
                )

                if landmarks is not None:

                    frame = draw_pose(frame, landmarks)

                if last_sample is not None:

                    if (
                        timestamp - last_sample
                        > MAX_POSE_GAP_MS
                    ):

                        buffer.clear()

                        samples = 0

                        exercise = "unknown"

                        candidate = None

                        candidate_hits = 0

                        confidence = 0.0

                        quality = "unknown"

                        quality_confidence = 0.0

                        counter.update(

                            "unknown",

                            None,

                            None,

                            timestamp
                        )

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

                    samples += 1

                    if (

                        len(buffer) == WINDOW_SIZE

                        and samples >= WINDOW_STRIDE
                    ):

                        samples = 0

                        summary = summarize_window(

                            np.array(buffer)
                        )

                        predicted = "unknown"

                        confidence = 0.0

                        if summary is not None:

                            X = pd.DataFrame(

                                [summary],

                                columns=feature_columns
                            )

                            probabilities = (

                                exercise_model.predict_proba(X)[0]
                            )

                            best = np.argmax(probabilities)

                            confidence = float(

                                probabilities[best]
                            )

                            if confidence >= MIN_EXERCISE_CONFIDENCE:

                                predicted = str(

                                    exercise_model.classes_[best]
                                )

                        if predicted == candidate:

                            candidate_hits += 1

                        else:

                            candidate = predicted

                            candidate_hits = 1

                        # Eviter les changements trop rapides

                        if predicted != exercise:

                            exercise = "unknown"

                        if (
                            candidate_hits >= 2

                            and predicted != "unknown"
                        ):

                            exercise = predicted

                        quality, quality_confidence = (

                            quality_model.predict(

                                exercise,

                                summary
                            )
                        )

                    active_exercise = (

                        exercise

                        if landmarks is not None

                        else "unknown"
                    )

                    counter.update(

                        active_exercise,

                        landmarks,

                        world,

                        timestamp
                    )

                visible = landmarks is not None

                display_exercise = exercise

                if not visible:

                    display_exercise = "Aucune pose"

                elif exercise == "unknown":

                    display_exercise = "Analyse..."

                total_reps = counter.get_total()

                current_reps = counter.get_count(exercise)

                if not visible or exercise == "unknown":

                    quality_text = "En attente"

                    color = (255, 255, 255)

                elif quality == "good":

                    quality_text = "GOOD"

                    color = (0, 255, 0)

                elif quality == "bad":

                    quality_text = "BAD"

                    color = (0, 0, 255)

                else:

                    quality_text = "Incertaine"

                    color = (0, 255, 255)

                lines = [

                    f"Exercice: {display_exercise}",

                    f"Confiance: {confidence:.1%}"
                    if visible and exercise != "unknown"
                    else "Confiance: --",

                    f"Repetitions exercice: {current_reps}"
                    if visible and exercise != "unknown"
                    else "Repetitions exercice: --",

                    f"Total seance: {total_reps}",

                    f"Qualite: {quality_text}"
                ]

                for index, text in enumerate(lines):

                    cv2.putText(

                        frame,

                        text,

                        (15, 30 + index * 32),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.7,

                        color if index == 4 else (255, 255, 255),

                        2
                    )

                cv2.imshow(

                    "Smart Gym Assistant - J5",

                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):

                    break

                if key == ord("r"):

                    counter.reset()

    finally:

        camera.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":

    run_smart_gym()