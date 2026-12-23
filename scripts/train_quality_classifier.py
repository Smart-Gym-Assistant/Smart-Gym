
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parents[1]

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

EXERCISES = {
    "abs": "side_bend",
    "back": "dumbbell_row",
    "bicep_curl": "biceps_curl",
    "push_up": "push_up",
    "shoulder": "shoulder_press",
    "squat": "squat",
    "tricep": "triceps_extension"
}

LABELS = ["good", "bad"]


def load_features(path):

    df = pd.read_csv(path)

    if "video_path" not in df.columns:
        raise ValueError("Colonne video_path manquante.")

    parts = df["video_path"].apply(
        lambda p: str(p).replace("\\", "/").split("/")
    )

    df["participant_id"] = parts.apply(
        lambda p: p[-5]
    )

    df["exercise"] = parts.apply(
        lambda p: EXERCISES.get(p[-4].lower())
    )

    df["quality"] = parts.apply(
        lambda p: p[-3].lower()
    )

    if df["exercise"].isna().any():
        raise ValueError("Exercices inconnus dans les chemins.")

    if not df["quality"].isin(LABELS).all():
        raise ValueError("Labels de qualité inconnus.")

    return df


def get_feature_columns():

    bundle = joblib.load(
        MODELS_DIR / "exercise_classifier.joblib"
    )

    if isinstance(bundle, dict):

        for key in [
            "feature_columns",
            "feature_names",
            "features"
        ]:
            if key in bundle:
                columns = list(bundle[key])

                if columns and all(
                    isinstance(c, str) for c in columns
                ):
                    return columns

        for key in ["model", "pipeline", "classifier"]:

            model = bundle.get(key)

            if hasattr(model, "feature_names_in_"):
                return list(model.feature_names_in_)

    elif hasattr(bundle, "feature_names_in_"):
        return list(bundle.feature_names_in_)

    raise ValueError(
        "Impossible de récupérer les noms des "
        "caractéristiques du modèle J4."
    )


def prepare_features(df, feature_columns):

    return (
        df[feature_columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )


def train_quality_classifier(train_path, validation_path):

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train = load_features(train_path)
    validation = load_features(validation_path)

    feature_columns = get_feature_columns()

    # Vérifier l'absence de fuite de données.
    common = (
        set(train["participant_id"])
        & set(validation["participant_id"])
    )

    if common:
        raise ValueError(
            f"Participants communs aux deux ensembles : {common}"
        )

    models = {}
    results = []

    for exercise in EXERCISES.values():

        print(f"\n{'=' * 50}")
        print(f"Exercice : {exercise}")

        train_exercise = train[
            train["exercise"] == exercise
        ]

        validation_exercise = validation[
            validation["exercise"] == exercise
        ]

        if set(train_exercise["quality"]) != set(LABELS):
            raise ValueError(
                f"Classes d'entraînement manquantes : {exercise}"
            )

        if set(validation_exercise["quality"]) != set(LABELS):
            raise ValueError(
                f"Classes de validation manquantes : {exercise}"
            )

        X_train = prepare_features(
            train_exercise, feature_columns
        )

        y_train = train_exercise["quality"]

        X_validation = prepare_features(
            validation_exercise, feature_columns
        )

        y_validation = validation_exercise["quality"]

        model = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True
                )
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1
                )
            )
        ])

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        accuracy = accuracy_score(
            y_validation, predictions
        )

        f1 = f1_score(
            y_validation,
            predictions,
            average="macro"
        )

        print(f"Accuracy : {accuracy:.4f}")
        print(f"F1-score macro : {f1:.4f}")

        report = classification_report(
            y_validation,
            predictions,
            labels=LABELS,
            zero_division=0
        )

        print(report)

        matrix = confusion_matrix(
            y_validation,
            predictions,
            labels=LABELS
        )

        pd.DataFrame(
            matrix,
            index=LABELS,
            columns=LABELS
        ).to_csv(
            RESULTS_DIR /
            f"quality_confusion_{exercise}.csv"
        )

        (
            RESULTS_DIR /
            f"quality_report_{exercise}.txt"
        ).write_text(
            report,
            encoding="utf-8"
        )

        models[exercise] = model

        results.append({
            "exercise": exercise,
            "train_samples": len(train_exercise),
            "validation_samples": len(validation_exercise),
            "accuracy": accuracy,
            "f1_macro": f1
        })

    bundle = {
        "models": models,
        "feature_columns": feature_columns,
        "classes": LABELS
    }

    model_path = MODELS_DIR / "quality_classifier.joblib"

    joblib.dump(bundle, model_path)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "quality_classification_results.csv",
        index=False
    )

    print("\nRésultats :")
    print(results_df.to_string(index=False))

    print("\nAccuracy moyenne :", results_df["accuracy"].mean())
    print("F1-score moyen :", results_df["f1_macro"].mean())

    print("\nModèles sauvegardés :", model_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)

    args = parser.parse_args()

    train_quality_classifier(
        args.train,
        args.validation
    )
