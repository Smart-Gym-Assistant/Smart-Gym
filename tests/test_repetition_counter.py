import numpy as np

from src.repetition_counter import (
    CycleCounter,
    RepetitionCounter
)


def feed(counter, values):

    for index, value in enumerate(values):

        counter.update(

            value,

            index * 100
        )


def test_complete_repetition():

    counter = CycleCounter(100, 155)

    feed(counter, [

        170, 170,

        130,

        90, 90,

        130, 140,

        170, 170
    ])

    assert counter.count == 1


def test_incomplete_repetition():

    counter = CycleCounter(100, 155)

    feed(counter, [

        170, 170,

        130, 120,

        170, 170
    ])

    assert counter.count == 0


def test_static_position():

    counter = CycleCounter(100, 155)

    feed(counter, [170] * 20)

    assert counter.count == 0


def test_missing_landmarks():

    counter = CycleCounter(100, 155)

    feed(counter, [np.nan] * 10)

    assert counter.count == 0


def test_start_low():

    counter = CycleCounter(

        95, 155,

        start_low=True
    )

    feed(counter, [

        80, 80,

        120,

        170, 170,

        130, 110,

        80, 80
    ])

    assert counter.count == 1


def test_two_repetitions():

    counter = CycleCounter(100, 155)

    feed(counter, [

        170, 170,

        90, 90,

        130, 140,

        170, 170,

        90, 90,

        130, 140,

        170, 170
    ])

    assert counter.count == 2


def test_long_tracking_interruption():

    counter = CycleCounter(100, 155)

    counter.update(170, 0)
    counter.update(170, 100)

    counter.update(90, 200)
    counter.update(90, 300)

    counter.update(170, 2000)
    counter.update(170, 2100)

    assert counter.count == 0


def test_reset_session():

    counter = RepetitionCounter()

    counter.counters["squat"][0].count = 5

    counter.reset()

    assert counter.get_total() == 0