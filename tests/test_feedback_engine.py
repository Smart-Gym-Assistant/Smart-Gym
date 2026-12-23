import pytest

from src.feedback_engine import (
    FEEDBACK_MESSAGES,
    get_feedback
)

from src.quality_smoother import QualitySmoother


@pytest.mark.parametrize(
    "exercise",
    list(FEEDBACK_MESSAGES)
)
def test_good_feedback(exercise):

    result = get_feedback(
        exercise, "good", 0.95
    )

    assert result["status"] == "good"
    assert result["color"] == (0, 255, 0)


@pytest.mark.parametrize(
    "exercise",
    list(FEEDBACK_MESSAGES)
)
def test_bad_feedback(exercise):

    result = get_feedback(
        exercise, "bad", 0.95
    )

    assert result["status"] == "bad"
    assert result["color"] == (0, 0, 255)


def test_low_confidence():

    result = get_feedback(
        "squat", "bad", 0.40
    )

    assert result["status"] == "uncertain"


def test_unknown_exercise():

    result = get_feedback(
        "unknown", "good", 0.90
    )

    assert result["status"] == "unknown"


def test_number_of_exercises():

    assert len(FEEDBACK_MESSAGES) == 7


def test_quality_smoother():

    smoother = QualitySmoother(window_size=3)

    assert smoother.update(
        "squat", "good", 0.90
    )[0] == "unknown"

    smoother.update("squat", "good", 0.90)

    quality, score = smoother.update(
        "squat", "good", 0.90
    )

    assert quality == "good"
    assert score == pytest.approx(0.90)


def test_change_exercise():

    smoother = QualitySmoother()

    for _ in range(3):
        smoother.update("squat", "good", 0.9)

    quality, _ = smoother.update(
        "push_up", "bad", 0.9
    )

    assert quality == "unknown"


def test_reset():

    smoother = QualitySmoother()

    smoother.update("squat", "good", 0.9)

    smoother.reset()

    assert len(smoother.history) == 0