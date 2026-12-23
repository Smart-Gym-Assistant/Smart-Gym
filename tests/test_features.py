import numpy as np

from src.angle_calculator import calculate_angle

from src.pose_normalizer import normalize_pose

from src.features import (
    FRAME_FEATURE_NAMES,
    summarize_window
)

from config.settings import WINDOW_SIZE


def test_angle_90():

    angle = calculate_angle(

        [1, 0, 0],

        [0, 0, 0],

        [0, 1, 0]
    )

    assert np.isclose(angle, 90)


def test_angle_180():

    angle = calculate_angle(

        [-1, 0, 0],

        [0, 0, 0],

        [1, 0, 0]
    )

    assert np.isclose(angle, 180)


def test_invalid_angle():

    angle = calculate_angle(

        [0, 0, 0],

        [0, 0, 0],

        [1, 0, 0]
    )

    assert np.isnan(angle)


def test_missing_pose():

    points = normalize_pose(None, None)

    assert points.shape == (33, 3)

    assert np.isnan(points).all()


def test_window_features():

    window = np.ones(

        (
            WINDOW_SIZE,

            len(FRAME_FEATURE_NAMES)
        )
    )

    features = summarize_window(window)

    assert features is not None

    assert len(features) == 276


def test_empty_window():

    window = np.full(

        (
            WINDOW_SIZE,

            len(FRAME_FEATURE_NAMES)
        ),

        np.nan
    )

    assert summarize_window(window) is None