import time

import cv2
import numpy as np

from config.settings import CAMERA_INDEX

from src.pose_detector import PoseDetector
from src.pose_visualizer import draw_pose

from src.pose_normalizer import normalize_pose

from src.angle_calculator import calculate_body_angles


def run_webcam():

    camera = cv2.VideoCapture(CAMERA_INDEX)

    try:

        if not camera.isOpened():

            raise RuntimeError("Caméra indisponible.")

        start_time = time.monotonic()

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

                    points = normalize_pose(

                        landmarks,

                        world
                    )

                    angles = calculate_body_angles(points)

                    height, width = frame.shape[:2]

                    indices = {

                        "left_elbow": 13,
                        "right_elbow": 14,

                        "left_knee": 25,
                        "right_knee": 26,

                        "left_shoulder": 11,
                        "right_shoulder": 12
                    }

                    for name, index in indices.items():

                        angle = angles[name]

                        if not np.isfinite(angle):

                            continue

                        x = int(

                            landmarks[index, 0] * width
                        )

                        y = int(

                            landmarks[index, 1] * height
                        )

                        cv2.putText(

                            frame,

                            f"{angle:.0f} deg",

                            (x + 10, y - 10),

                            cv2.FONT_HERSHEY_SIMPLEX,

                            0.6,

                            (0, 255, 255),

                            2
                        )

                cv2.imshow(

                    "Smart Gym - Angles articulaires",

                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):

                    break

    finally:

        camera.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":

    run_webcam()