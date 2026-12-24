import pytest

from src.coach_engine import EXERCISE_NAMES
from src.repetition_counter import RepetitionCounter


def test_supported_exercises():

    assert len(EXERCISE_NAMES) == 7


def test_exercise_counter_compatibility():

    counter = RepetitionCounter()

    assert set(counter.counters) == set(EXERCISE_NAMES)


def test_initial_repetition_count():

    counter = RepetitionCounter()

    assert counter.get_total() == 0


@pytest.mark.parametrize(
    "exercise",
    list(EXERCISE_NAMES)
)
def test_initial_exercise_count(exercise):

    counter = RepetitionCounter()

    assert counter.get_count(exercise) == 0


def test_unknown_exercise():

    counter = RepetitionCounter()

    result = counter.update(
        "unknown", None, None, 0
    )

    assert result == 0


def test_counter_reset():

    counter = RepetitionCounter()

    counter.counters["squat"][0].count = 5

    assert counter.get_total() == 5

    counter.reset()

    assert counter.get_total() == 0