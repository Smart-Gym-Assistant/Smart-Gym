import numpy as np
import pytest

from types import SimpleNamespace

from src.pose_detector import PoseDetector
from src.pose_visualizer import draw_pose


def test_model_not_found(tmp_path):

    path = tmp_path / "missing.task"

    with pytest.raises(FileNotFoundError):

        PoseDetector(path)


def test_landmarks_conversion():

    landmarks = [

        SimpleNamespace(
            x=0.5,
            y=0.5,
            z=0.0,
            visibility=0.9
        )

        for _ in range(33)
    ]

    result = PoseDetector.to_array(landmarks)

    assert result.shape == (33, 4)

    assert result.dtype == np.float32


def test_draw_pose_without_person():

    frame = np.zeros(

        (480, 640, 3),

        dtype=np.uint8
    )

    result = draw_pose(frame.copy(), None)

    assert np.array_equal(result, frame)


def test_draw_pose_with_landmarks():

    frame = np.zeros(

        (480, 640, 3),

        dtype=np.uint8
    )

    landmarks = np.full(

        (33, 4),

        0.5,

        dtype=np.float32
    )

    landmarks[:, 3] = 0.9

    result = draw_pose(frame.copy(), landmarks)

    assert result.sum() > 0