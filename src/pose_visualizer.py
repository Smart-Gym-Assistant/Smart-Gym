import cv2
import numpy as np

from config.settings import (
    MIN_LANDMARK_VISIBILITY
)


POSE_CONNECTIONS = [

    # Tronc
    (11, 12),
    (11, 23),
    (12, 24),
    (23, 24),

    # Bras gauche
    (11, 13),
    (13, 15),
    (15, 17),
    (15, 19),
    (15, 21),

    # Bras droit
    (12, 14),
    (14, 16),
    (16, 18),
    (16, 20),
    (16, 22),

    # Jambe gauche
    (23, 25),
    (25, 27),
    (27, 29),
    (29, 31),
    (27, 31),

    # Jambe droite
    (24, 26),
    (26, 28),
    (28, 30),
    (30, 32),
    (28, 32)
]


def draw_pose(frame, landmarks):

    if landmarks is None:

        return frame

    height, width = frame.shape[:2]

    points = {}

    for index, landmark in enumerate(landmarks):

        x, y, z, visibility = landmark

        if not np.isfinite(landmark).all():

            continue

        if visibility < MIN_LANDMARK_VISIBILITY:

            continue

        if not (0 <= x < 1 and 0 <= y < 1):

            continue

        points[index] = (

            int(x * width),

            int(y * height)
        )

    for start, end in POSE_CONNECTIONS:

        if start in points and end in points:

            cv2.line(

                frame,

                points[start],

                points[end],

                (255, 180, 0),

                2
            )

    for point in points.values():

        cv2.circle(

            frame,

            point,

            4,

            (0, 255, 0),

            -1
        )

    return frame