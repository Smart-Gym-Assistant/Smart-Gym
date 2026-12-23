import joblib
import numpy as np
import pandas as pd

from config.settings import (
    QUALITY_MODEL_PATH,
    MIN_QUALITY_CONFIDENCE
)


class QualityClassifier:

    def __init__(self):

        if not QUALITY_MODEL_PATH.is_file():

            raise FileNotFoundError(

                f"Modèle introuvable : {QUALITY_MODEL_PATH}"
            )

        bundle = joblib.load(QUALITY_MODEL_PATH)

        self.models = bundle["models"]

        self.feature_columns = bundle["feature_columns"]

    def predict(self, exercise, features):

        if (
            exercise not in self.models

            or features is None
        ):

            return "unknown", 0.0

        model = self.models[exercise]

        X = pd.DataFrame(

            [features],

            columns=self.feature_columns
        )

        probabilities = model.predict_proba(X)[0]

        index = np.argmax(probabilities)

        confidence = float(probabilities[index])

        if confidence < MIN_QUALITY_CONFIDENCE:

            return "unknown", confidence

        quality = str(model.classes_[index])

        return quality, confidence
