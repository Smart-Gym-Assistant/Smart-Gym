import joblib
import pandas as pd

from config.settings import (
    FEATURES_DIR,
    QUALITY_MODEL_PATH,
    EXERCISE_CLASSES
)

from src.quality_classifier import QualityClassifier


def test_quality_model_exists():

    assert QUALITY_MODEL_PATH.is_file()


def test_number_of_quality_models():

    bundle = joblib.load(QUALITY_MODEL_PATH)

    assert len(bundle["models"]) == 7


def test_all_exercises_supported():

    bundle = joblib.load(QUALITY_MODEL_PATH)

    assert set(bundle["models"]) == set(

        EXERCISE_CLASSES
    )


def test_quality_classes():

    bundle = joblib.load(QUALITY_MODEL_PATH)

    for model in bundle["models"].values():

        assert set(model.classes_) == {

            "good", "bad"
        }


def test_quality_prediction():

    classifier = QualityClassifier()

    df = pd.read_csv(

        FEATURES_DIR / "validation_features.csv"
    )

    row = df.iloc[0]

    features = {

        column: row[column]

        for column in classifier.feature_columns
    }

    quality, confidence = classifier.predict(

        row["exercise"],

        features
    )

    assert quality in [

        "good", "bad", "unknown"
    ]

    assert 0 <= confidence <= 1


def test_unknown_exercise():

    classifier = QualityClassifier()

    quality, confidence = classifier.predict(

        "unknown",

        None
    )

    assert quality == "unknown"

    assert confidence == 0