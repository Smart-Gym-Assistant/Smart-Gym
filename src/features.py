import numpy as np

from config.settings import (
    WINDOW_SIZE,
    MIN_VALID_FRAME_RATIO
)

from src.pose_normalizer import normalize_pose

from src.angle_calculator import (
    ANGLE_DEFINITIONS,
    calculate_body_angles
)


JOINTS = {

    "left_shoulder": 11,
    "right_shoulder": 12,

    "left_elbow": 13,
    "right_elbow": 14,

    "left_wrist": 15,
    "right_wrist": 16,

    "left_hip": 23,
    "right_hip": 24,

    "left_knee": 25,
    "right_knee": 26,

    "left_ankle": 27,
    "right_ankle": 28
}


FRAME_FEATURE_NAMES = [

    f"angle_{name}"

    for name in ANGLE_DEFINITIONS

] + [

    f"{joint}_{axis}"

    for joint in JOINTS

    for axis in ["x", "y", "z"]
]


def extract_frame_features(
    landmarks,
    world_landmarks
):

    points = normalize_pose(

        landmarks,

        world_landmarks
    )

    angles = calculate_body_angles(points)

    features = list(angles.values())

    for index in JOINTS.values():

        features.extend(

            points[index].tolist()
        )

    return np.array(

        features,

        dtype=np.float32
    )


def summarize_window(window):

    window = np.asarray(window)

    if window.shape != (

        WINDOW_SIZE,

        len(FRAME_FEATURE_NAMES)
    ):

        return None

    valid_frames = np.isfinite(

        window

    ).any(axis=1)

    valid_ratio = valid_frames.mean()

    if valid_ratio < MIN_VALID_FRAME_RATIO:

        return None

    features = {}

    for index, name in enumerate(

        FRAME_FEATURE_NAMES
    ):

        values = window[:, index]

        valid_values = values[

            np.isfinite(values)
        ]

        if len(valid_values) > 0:

            mean = np.mean(valid_values)

            std = np.std(valid_values)

            minimum = np.min(valid_values)

            maximum = np.max(valid_values)

        else:

            mean = np.nan

            std = np.nan

            minimum = np.nan

            maximum = np.nan

        differences = np.diff(values)

        differences = differences[

            np.isfinite(differences)
        ]

        movement = (

            np.mean(np.abs(differences))

            if len(differences) > 0

            else np.nan
        )

        features[f"f_{name}_mean"] = float(mean)

        features[f"f_{name}_std"] = float(std)

        features[f"f_{name}_min"] = float(minimum)

        features[f"f_{name}_max"] = float(maximum)

        features[f"f_{name}_movement"] = float(movement)

        features[f"f_{name}_valid_ratio"] = (

            len(valid_values) / len(values)
        )

    return features