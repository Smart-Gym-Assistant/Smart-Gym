
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

QUALITY_MODEL_PATH = (
    BASE_DIR / "models" / "quality_classifier.joblib"
)


class QualityPredictor:

    def __init__(self, model_path=QUALITY_MODEL_PATH):

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Modele introuvable : {model_path}"
            )

        bundle = joblib.load(model_path)

        self.models = bundle["models"]
        self.feature_columns = bundle["feature_columns"]

    def predict(self, exercise, features):

        if exercise not in self.models:

            return {
                "quality": "unknown",
                "score": 0.0
            }

        if isinstance(features, dict):

            X = pd.DataFrame([features])

        elif isinstance(features, pd.DataFrame):

            X = features.copy()

        else:

            values = np.asarray(features).reshape(1, -1)

            X = pd.DataFrame(
                values,
                columns=self.feature_columns
            )

        missing = set(self.feature_columns) - set(X.columns)

        if missing:
            raise ValueError(
                f"Caracteristiques manquantes : {missing}"
            )

        X = X[self.feature_columns]

        if len(X) != 1:
            raise ValueError(
                "Une seule fenetre de mouvement est attendue."
            )

        X = (
            X.apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )

        if X.isna().mean(axis=1).iloc[0] > 0.30:
            return {
                "quality": "unknown",
                "score": 0.0
            }

        model = self.models[exercise]

        probabilities = model.predict_proba(X)[0]

        index = int(np.argmax(probabilities))

        return {
            "quality": str(model.classes_[index]),
            "score": float(probabilities[index])
        }
