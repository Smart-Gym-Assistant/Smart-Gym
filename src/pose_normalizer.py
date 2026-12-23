import numpy as np

from config.settings import (
    MIN_LANDMARK_VISIBILITY
)


def normalize_pose(landmarks, world_landmarks):

    if landmarks is None or world_landmarks is None:

        return np.full((33, 3), np.nan)

    points = np.asarray(

        world_landmarks[:, :3],

        dtype=float
    ).copy()

    visibility = landmarks[:, 3]

    valid = (

        np.isfinite(points).all(axis=1)

        & np.isfinite(visibility)

        & (visibility >= MIN_LANDMARK_VISIBILITY)
    )

    points[~valid] = np.nan

    anchors = [11, 12, 23, 24]

    if not valid[anchors].all():

        return np.full((33, 3), np.nan)

    hip_center = (

        points[23] + points[24]

    ) / 2

    shoulder_center = (

        points[11] + points[12]

    ) / 2

    scale = np.linalg.norm(

        shoulder_center - hip_center
    )

    if scale < 1e-8:

        return np.full((33, 3), np.nan)

    normalized_points = (

        points - hip_center

    ) / scale

    return normalized_points