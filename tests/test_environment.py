import cv2
import mediapipe
import numpy
import pandas
import streamlit
import sklearn
import matplotlib

from mediapipe.tasks.python import vision


def test_opencv():
    assert cv2.__version__ is not None


def test_mediapipe():
    assert mediapipe.__version__ is not None
    assert hasattr(vision, "PoseLandmarker")


def test_numpy():
    assert numpy.array([1, 2, 3]).sum() == 6


def test_pandas():
    assert pandas.__version__ is not None


def test_streamlit():
    assert streamlit.__version__ is not None


def test_sklearn():
    assert sklearn.__version__ is not None


def test_matplotlib():
    assert matplotlib.__version__ is not None