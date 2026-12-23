import numpy as np
import pytest

from config.settings import PROCESSED_DATA_DIR

from src.landmark_extractor import (
    extract_video_landmarks
)


def test_missing_video(tmp_path):

    with pytest.raises(FileNotFoundError):

        extract_video_landmarks(

            tmp_path / "missing.mp4"
        )


@pytest.fixture
def extracted_files():

    directory = PROCESSED_DATA_DIR / "smoke" / "train"

    files = sorted(directory.glob("*.npz"))

    if not files:

        pytest.skip(
            "Lancer d'abord l'extraction de cinq vidéos."
        )

    return files


def test_landmark_shape(extracted_files):

    for path in extracted_files:

        with np.load(path) as data:

            landmarks = data["landmarks"]

            assert landmarks.ndim == 3

            assert landmarks.shape[1:] == (33, 4)

            assert landmarks.shape[0] > 0


def test_world_landmark_shape(extracted_files):

    for path in extracted_files:

        with np.load(path) as data:

            assert (

                data["world_landmarks"].shape

                == data["landmarks"].shape
            )


def test_timestamp_order(extracted_files):

    for path in extracted_files:

        with np.load(path) as data:

            timestamps = data["timestamps_ms"]

            assert np.all(

                np.diff(timestamps) > 0
            )


def test_sequence_alignment(extracted_files):

    for path in extracted_files:

        with np.load(path) as data:

            frames = len(data["landmarks"])

            assert len(data["timestamps_ms"]) == frames

            assert len(data["detected"]) == frames


def test_detection_mask(extracted_files):

    for path in extracted_files:

        with np.load(path) as data:

            assert data["detected"].dtype == bool