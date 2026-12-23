import joblib
import pandas as pd

from config.settings import (
    FEATURES_DIR,
    EXERCISE_MODEL_PATH,
    EXERCISE_CLASSES
)


def test_model_exists():

    assert EXERCISE_MODEL_PATH.is_file()


def test_feature_count():

    bundle = joblib.load(EXERCISE_MODEL_PATH)

    assert len(bundle["feature_columns"]) == 276


def test_model_classes():

    bundle = joblib.load(EXERCISE_MODEL_PATH)

    assert set(bundle["model"].classes_) == set(

        EXERCISE_CLASSES
    )


def test_model_prediction():

    bundle = joblib.load(EXERCISE_MODEL_PATH)

    validation = pd.read_csv(

        FEATURES_DIR / "validation_features.csv"
    )

    X = validation[

        bundle["feature_columns"]

    ].head(5)

    predictions = bundle["model"].predict(X)

    assert len(predictions) == len(X)

    assert set(predictions).issubset(

        set(EXERCISE_CLASSES)
    )


def test_no_participant_leakage():

    train = pd.read_csv(

        FEATURES_DIR / "train_features.csv"
    )

    validation = pd.read_csv(

        FEATURES_DIR / "validation_features.csv"
    )

    assert not (

        set(train["participant_id"])

        & set(validation["participant_id"])
    )