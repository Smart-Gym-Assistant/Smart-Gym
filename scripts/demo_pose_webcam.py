import time

import cv2

from config.settings import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT
)

from src.pose_detector import PoseDetector
from src.pose_visualizer import draw_pose


def run_webcam():

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():

        camera.release()

        raise RuntimeError(
            "Impossible d'ouvrir la webcam."
        )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT
    )

    start_time = time.monotonic()

    previous_time = start_time

    try:

        with PoseDetector() as detector:

            while True:

                success, frame = camera.read()

                if not success:

                    break

                timestamp_ms = int(

                    (time.monotonic() - start_time) * 1000
                )

                landmarks, world_landmarks = detector.detect(

                    frame,

                    timestamp_ms
                )

                if landmarks is not None:

                    frame = draw_pose(
                        frame,
                        landmarks
                    )

                    status = "Pose detectee"

                    color = (0, 255, 0)

                else:

                    status = "Aucune personne detectee"

                    color = (0, 0, 255)

                current_time = time.monotonic()

                elapsed = current_time - previous_time

                fps = 1 / elapsed if elapsed > 0 else 0

                previous_time = current_time

                cv2.putText(

                    frame,

                    status,

                    (15, 30),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.7,

                    color,

                    2
                )

                cv2.putText(

                    frame,

                    f"FPS: {fps:.1f}",

                    (15, 60),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.7,

                    (255, 255, 255),

                    2
                )

                cv2.imshow(

                    "Smart Gym Assistant - J3",

                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):

                    break

    finally:

        camera.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":

    run_webcam()