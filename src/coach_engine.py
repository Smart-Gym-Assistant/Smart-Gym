
from collections import deque
from contextlib import ExitStack

import joblib
import numpy as np
import pandas as pd

from config.settings import (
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
from src.quality_predictor import QualityPredictor
from src.quality_smoother import QualitySmoother
from src.feedback_engine import get_feedback


EXERCISE_NAMES = {
    "squat": "Squat",
    "push_up": "Push Up",
    "biceps_curl": "Biceps Curl",
    "triceps_extension": "Triceps Extension",
    "dumbbell_row": "Dumbbell Row",
    "shoulder_press": "Shoulder Press",
    "side_bend": "Side Bend"
}


class CoachEngine:

    def __init__(self):

        bundle = joblib.load(EXERCISE_MODEL_PATH)

        self.exercise_model = bundle["model"]

        self.feature_columns = bundle["feature_columns"]

        self.quality_predictor = QualityPredictor()

        self.quality_smoother = QualitySmoother()

        self.repetition_counter = RepetitionCounter()

        self.buffer = deque(maxlen=WINDOW_SIZE)

        self.interval = 1000 / TARGET_FPS

        self.last_timestamp = 0

        self.stack = ExitStack()

        self.detector = self.stack.enter_context(
            PoseDetector()
        )

        self.clear_analysis()

    def clear_analysis(self):

        self.exercise = "unknown"

        self.confidence = 0.0

        self.quality = "unknown"

        self.quality_score = 0.0

        self.feedback = {
            "status": "unknown",
            "message": "Analyse du mouvement...",
            "color": (0, 255, 255)
        }

        self.buffer.clear()

        self.last_sample = None

        self.samples_since_prediction = 0

        self.quality_smoother.reset()

        # Annule la repetition incomplete,
        # mais conserve les repetitions validees.

        self.repetition_counter.update(
            "unknown",
            None,
            None,
            self.last_timestamp
        )

    def process(self, frame, timestamp):

        self.last_timestamp = timestamp

        landmarks, world = self.detector.detect(
            frame,
            timestamp
        )

        if landmarks is None or world is None:

            self.clear_analysis()

            self.feedback["message"] = (
                "Placez votre corps devant la camera."
            )

            return frame, self.get_state()

        if (
            self.last_sample is not None
            and timestamp - self.last_sample
            > MAX_POSE_GAP_MS
        ):

            self.clear_analysis()

        should_sample = (
            self.last_sample is None
            or timestamp - self.last_sample
            >= self.interval * 0.9
        )

        if should_sample:

            self.last_sample = timestamp

            features = extract_frame_features(
                landmarks,
                world
            )

            self.buffer.append(features)

            self.samples_since_prediction += 1

            if (
                len(self.buffer) == WINDOW_SIZE
                and self.samples_since_prediction
                >= WINDOW_STRIDE
            ):

                self.samples_since_prediction = 0

                summary = summarize_window(
                    np.array(self.buffer)
                )

                if summary is None:

                    self.clear_analysis()

                else:

                    X = pd.DataFrame(
                        [summary],
                        columns=self.feature_columns
                    )

                    probabilities = (
                        self.exercise_model
                        .predict_proba(X)[0]
                    )

                    best = int(
                        np.argmax(probabilities)
                    )

                    self.confidence = float(
                        probabilities[best]
                    )

                    if (
                        self.confidence
                        >= MIN_EXERCISE_CONFIDENCE
                    ):

                        self.exercise = str(
                            self.exercise_model
                            .classes_[best]
                        )

                        result = (
                            self.quality_predictor.predict(
                                self.exercise,
                                X
                            )
                        )

                        (
                            self.quality,
                            self.quality_score
                        ) = self.quality_smoother.update(
                            self.exercise,
                            result["quality"],
                            result["score"]
                        )

                        self.feedback = get_feedback(
                            self.exercise,
                            self.quality,
                            self.quality_score
                        )

                    else:

                        self.exercise = "unknown"

                        self.quality = "unknown"

                        self.quality_score = 0.0

                        self.quality_smoother.reset()

                        self.feedback = {
                            "status": "uncertain",
                            "message": (
                                "Exercice incertain."
                            ),
                            "color": (0, 255, 255)
                        }

            self.repetition_counter.update(
                self.exercise,
                landmarks,
                world,
                timestamp
            )

        frame = draw_pose(
            frame,
            landmarks
        )

        return frame, self.get_state()

    def get_state(self):

        counts = {

            name: self.repetition_counter.get_count(name)

            for name in EXERCISE_NAMES
        }

        return {
            "exercise": self.exercise,
            "confidence": self.confidence,
            "quality": self.quality,
            "quality_score": self.quality_score,
            "feedback": self.feedback.copy(),
            "current_repetitions": (
                self.repetition_counter.get_count(
                    self.exercise
                )
            ),
            "total_repetitions": sum(counts.values()),
            "counts": counts,
            "duration": self.last_timestamp / 1000
        }

    def reset(self):

        self.repetition_counter.reset()

        self.clear_analysis()

    def close(self):

        self.stack.close()
