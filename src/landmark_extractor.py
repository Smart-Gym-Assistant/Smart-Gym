from pathlib import Path

import cv2
import numpy as np

from config.settings import (
    TARGET_FPS,
    NUM_LANDMARKS
)

from src.pose_detector import PoseDetector


def extract_video_landmarks(video_path):

    video_path = Path(video_path)

    if not video_path.is_file():

        raise FileNotFoundError(
            f"Vidéo introuvable : {video_path}"
        )

    video = cv2.VideoCapture(str(video_path))

    if not video.isOpened():

        video.release()

        raise ValueError(
            "Impossible de lire la vidéo."
        )

    sequences = []

    world_sequences = []

    timestamps = []

    detection_mask = []

    frame_index = 0

    next_sample_ms = 0

    try:

        fps = video.get(cv2.CAP_PROP_FPS)

        if not np.isfinite(fps) or fps <= 0:

            raise ValueError(
                "FPS de la vidéo invalide."
            )

        sample_interval_ms = 1000 / TARGET_FPS

        with PoseDetector() as detector:

            while True:

                success, frame = video.read()

                if not success:

                    break

                timestamp_ms = int(

                    frame_index * 1000 / fps
                )

                frame_index += 1

                if timestamp_ms < next_sample_ms:

                    continue

                while next_sample_ms <= timestamp_ms:

                    next_sample_ms += sample_interval_ms

                landmarks, world_landmarks = detector.detect(

                    frame,

                    timestamp_ms
                )

                timestamps.append(timestamp_ms)

                if landmarks is None:

                    sequences.append(

                        np.full(
                            (NUM_LANDMARKS, 4),
                            np.nan,
                            dtype=np.float32
                        )
                    )

                    world_sequences.append(

                        np.full(
                            (NUM_LANDMARKS, 4),
                            np.nan,
                            dtype=np.float32
                        )
                    )

                    detection_mask.append(False)

                else:

                    sequences.append(landmarks)

                    world_sequences.append(world_landmarks)

                    detection_mask.append(True)

        if not sequences:

            raise ValueError(
                "Aucune image extraite de la vidéo."
            )

        return {

            "landmarks": np.array(
                sequences,
                dtype=np.float32
            ),

            "world_landmarks": np.array(
                world_sequences,
                dtype=np.float32
            ),

            "timestamps_ms": np.array(
                timestamps,
                dtype=np.int64
            ),

            "detected": np.array(
                detection_mask,
                dtype=bool
            )
        }

    finally:

        video.release()