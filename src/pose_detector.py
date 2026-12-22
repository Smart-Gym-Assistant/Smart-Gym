import cv2
import mediapipe as mp
import numpy as np

from config.settings import (
    POSE_MODEL_PATH,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MIN_POSE_PRESENCE_CONFIDENCE,
    NUM_LANDMARKS
)


class PoseDetector:

    def __init__(self, model_path=POSE_MODEL_PATH):

        if not model_path.is_file():

            raise FileNotFoundError(
                f"Modèle introuvable : {model_path}"
            )

        options = mp.tasks.vision.PoseLandmarkerOptions(

            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),

            running_mode=mp.tasks.vision.RunningMode.VIDEO,

            num_poses=1,

            min_pose_detection_confidence=(
                MIN_DETECTION_CONFIDENCE
            ),

            min_pose_presence_confidence=(
                MIN_POSE_PRESENCE_CONFIDENCE
            ),

            min_tracking_confidence=(
                MIN_TRACKING_CONFIDENCE
            ),

            output_segmentation_masks=False
        )

        self.detector = (
            mp.tasks.vision.PoseLandmarker
            .create_from_options(options)
        )

        self.last_timestamp = -1

    @staticmethod
    def to_array(landmarks):

        return np.array([

            [
                landmark.x,
                landmark.y,
                landmark.z,
                landmark.visibility
            ]

            for landmark in landmarks

        ], dtype=np.float32)

    def detect(self, frame, timestamp_ms):

        timestamp_ms = max(
            int(timestamp_ms),
            self.last_timestamp + 1
        )

        self.last_timestamp = timestamp_ms

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = mp.Image(

            image_format=mp.ImageFormat.SRGB,

            data=rgb_frame
        )

        result = self.detector.detect_for_video(

            image,

            timestamp_ms
        )

        if not result.pose_landmarks:

            return None, None

        landmarks = self.to_array(

            result.pose_landmarks[0]
        )

        if landmarks.shape != (NUM_LANDMARKS, 4):

            return None, None

        if result.pose_world_landmarks:

            world_landmarks = self.to_array(

                result.pose_world_landmarks[0]
            )

        else:

            world_landmarks = np.full(

                (NUM_LANDMARKS, 4),

                np.nan,

                dtype=np.float32
            )

        return landmarks, world_landmarks

    def close(self):

        self.detector.close()

    def __enter__(self):

        return self

    def __exit__(self, exc_type, exc_value, traceback):

        self.close()