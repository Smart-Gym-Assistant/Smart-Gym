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


def run_recognition():

    bundle = joblib.load(EXERCISE_MODEL_PATH)

    model = bundle["model"]

    feature_columns = bundle["feature_columns"]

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

            raise RuntimeError("Caméra indisponible.")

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

                    frame = draw_pose(

                        frame,

                        landmarks
                    )

                if last_sample is not None:

                    if timestamp - last_sample > 500:

                        buffer.clear()

                        samples_since_prediction = 0

                        label = "Analyse du mouvement..."

                        confidence = 0.0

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

                    if (

                        len(buffer) == WINDOW_SIZE

                        and samples_since_prediction >= WINDOW_STRIDE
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

                            probabilities = model.predict_proba(X)[0]

                            best = np.argmax(probabilities)

                            confidence = float(probabilities[best])

                            if confidence >= MIN_EXERCISE_CONFIDENCE:

                                label = str(model.classes_[best])

                            else:

                                label = "Exercice incertain"

                        else:

                            label = "Pose insuffisante"

                            confidence = 0.0

                display_label = label

                if landmarks is None:

                    display_label = "Aucune pose"

                cv2.putText(

                    frame,

                    f"Exercice: {display_label}",

                    (15, 30),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.7,

                    (0, 255, 0),

                    2
                )

                cv2.putText(

                    frame,

                    f"Confiance: {confidence:.1%}"

                    if landmarks is not None

                    else "Confiance: --",

                    (15, 60),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.7,

                    (255, 255, 255),

                    2
                )

                cv2.imshow(

                    "Smart Gym - Reconnaissance",

                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):

                    break

    finally:

        camera.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":

    run_recognition()