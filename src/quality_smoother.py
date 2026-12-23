from collections import deque


class QualitySmoother:

    def __init__(self, window_size=3):

        self.history = deque(maxlen=window_size)
        self.current_exercise = None
        self.window_size = window_size

    def reset(self):

        self.history.clear()
        self.current_exercise = None

    def update(self, exercise, quality, score):

        if exercise != self.current_exercise:

            self.history.clear()
            self.current_exercise = exercise

        if quality not in ["good", "bad"] or score < 0.65:

            self.history.clear()

            return "unknown", 0.0

        self.history.append((quality, score))

        if len(self.history) < self.window_size:

            return "unknown", 0.0

        labels = [
            item[0] for item in self.history
        ]

        if len(set(labels)) != 1:

            return "unknown", 0.0

        average_score = sum(
            item[1] for item in self.history
        ) / len(self.history)

        return labels[0], average_score