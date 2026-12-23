import numpy as np


ANGLE_DEFINITIONS = {

    "left_elbow": (11, 13, 15),
    "right_elbow": (12, 14, 16),

    "left_shoulder": (13, 11, 23),
    "right_shoulder": (14, 12, 24),

    "left_hip": (11, 23, 25),
    "right_hip": (12, 24, 26),

    "left_knee": (23, 25, 27),
    "right_knee": (24, 26, 28),

    "left_ankle": (25, 27, 31),
    "right_ankle": (26, 28, 32)
}


def calculate_angle(a, b, c):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)

    if not (
        np.isfinite(a).all()
        and np.isfinite(b).all()
        and np.isfinite(c).all()
    ):

        return np.nan

    vector_ab = a - b

    vector_cb = c - b

    denominator = (

        np.linalg.norm(vector_ab)

        * np.linalg.norm(vector_cb)
    )

    if denominator < 1e-8:

        return np.nan

    cosine = np.dot(

        vector_ab,

        vector_cb

    ) / denominator

    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.degrees(

        np.arccos(cosine)
    )

    return float(angle)


def calculate_body_angles(points):

    angles = {}

    for name, indices in ANGLE_DEFINITIONS.items():

        a, b, c = indices

        angles[name] = calculate_angle(

            points[a],

            points[b],

            points[c]
        )

    return angles