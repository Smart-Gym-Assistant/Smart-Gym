import numpy as np

from config.settings import (
    STABLE_FRAMES,
    MIN_REP_DURATION_MS,
    MAX_REP_DURATION_MS,
    MAX_POSE_GAP_MS
)

from src.pose_normalizer import normalize_pose

from src.angle_calculator import calculate_body_angles


class CycleCounter:

    def __init__(
        self,
        low_threshold,
        high_threshold,
        start_low=False
    ):

        self.low = low_threshold
        self.high = high_threshold

        self.start_low = start_low

        self.count = 0

        self.reset_partial()

    def reset_partial(self):

        self.state = "WAIT_START"

        self.stable = 0

        self.active_time = None

        self.last_valid_time = None

    def update(self, value, timestamp_ms):

        if not np.isfinite(value):

            if (
                self.last_valid_time is not None

                and timestamp_ms - self.last_valid_time
                > MAX_POSE_GAP_MS
            ):

                self.reset_partial()

            return 0

        if (
            self.last_valid_time is not None

            and timestamp_ms - self.last_valid_time
            > MAX_POSE_GAP_MS
        ):

            self.reset_partial()

        self.last_valid_time = timestamp_ms

        if self.start_low:

            start_zone = value <= self.low

            active_zone = value >= self.high

        else:

            start_zone = value >= self.high

            active_zone = value <= self.low

        if self.active_time is not None:

            if (
                timestamp_ms - self.active_time
                > MAX_REP_DURATION_MS
            ):

                self.reset_partial()

                self.last_valid_time = timestamp_ms

        if self.state == "WAIT_START":

            reached = start_zone

        elif self.state == "WAIT_ACTIVE":

            reached = active_zone

        else:

            reached = start_zone

        if reached:

            self.stable += 1

        else:

            self.stable = 0

        if self.stable < STABLE_FRAMES:

            return 0

        self.stable = 0

        if self.state == "WAIT_START":

            self.state = "WAIT_ACTIVE"

        elif self.state == "WAIT_ACTIVE":

            self.state = "WAIT_RETURN"

            self.active_time = timestamp_ms

        elif self.state == "WAIT_RETURN":

            elapsed = (

                timestamp_ms - self.active_time
            )

            if elapsed >= MIN_REP_DURATION_MS:

                self.count += 1

                self.state = "WAIT_ACTIVE"

                self.active_time = None

                return 1

        return 0


def valid_mean(*values):

    values = np.array(values, dtype=float)

    valid = values[np.isfinite(values)]

    if len(valid) == 0:

        return np.nan

    return float(np.mean(valid))


def lateral_bend_angle(points):

    hip_axis = points[24] - points[23]

    hip_center = (

        points[23] + points[24]

    ) / 2

    shoulder_center = (

        points[11] + points[12]

    ) / 2

    torso = shoulder_center - hip_center

    denominator = (

        np.linalg.norm(hip_axis)

        * np.linalg.norm(torso)
    )

    if (
        not np.isfinite(denominator)

        or denominator < 1e-8
    ):

        return np.nan

    cosine = np.dot(

        hip_axis,

        torso

    ) / denominator

    return abs(

        np.degrees(

            np.arcsin(

                np.clip(cosine, -1, 1)
            )
        )
    )


class RepetitionCounter:

    def __init__(self):

        self.counters = {

            "squat": [

                CycleCounter(100, 155)
            ],

            "biceps_curl": [

                CycleCounter(65, 150),

                CycleCounter(65, 150)
            ],

            "push_up": [

                CycleCounter(95, 155)
            ],

            "shoulder_press": [

                CycleCounter(
                    95, 155,
                    start_low=True
                )
            ],

            "dumbbell_row": [

                CycleCounter(90, 145)
            ],

            "side_bend": [

                CycleCounter(
                    7, 20,
                    start_low=True
                )
            ],

            "triceps_extension": [

                CycleCounter(
                    95, 155,
                    start_low=True
                )
            ]
        }

        self.active_exercise = None

    def update(
        self,
        exercise,
        landmarks,
        world_landmarks,
        timestamp_ms
    ):

        if exercise != self.active_exercise:

            for counter in self.counters.get(

                self.active_exercise, []
            ):

                counter.reset_partial()

            self.active_exercise = exercise

        if exercise not in self.counters:

            return 0

        points = normalize_pose(

            landmarks,

            world_landmarks
        )

        angles = calculate_body_angles(points)

        elbow = valid_mean(

            angles["left_elbow"],

            angles["right_elbow"]
        )

        knee = valid_mean(

            angles["left_knee"],

            angles["right_knee"]
        )

        signals = {

            "squat": [knee],

            "biceps_curl": [

                angles["left_elbow"],

                angles["right_elbow"]
            ],

            "push_up": [elbow],

            "shoulder_press": [elbow],

            "dumbbell_row": [elbow],

            "side_bend": [

                lateral_bend_angle(points)
            ],

            "triceps_extension": [elbow]
        }

        new_repetitions = 0

        for counter, value in zip(

            self.counters[exercise],

            signals[exercise]
        ):

            new_repetitions += counter.update(

                value,

                timestamp_ms
            )

        return new_repetitions

    def get_count(self, exercise):

        return sum(

            counter.count

            for counter in self.counters.get(

                exercise, []
            )
        )

    def get_total(self):

        return sum(

            self.get_count(exercise)

            for exercise in self.counters
        )

    def reset(self):

        self.__init__()