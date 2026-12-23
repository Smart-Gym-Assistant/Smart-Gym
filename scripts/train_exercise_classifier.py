import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

from sklearn.impute import SimpleImputer

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

from config.settings import (
    FEATURES_DIR,
    EXERCISE_MODEL_PATH,
    EXERCISE_CLASSES,
    RANDOM_STATE,
    BASE_DIR
)


def train_classifier():

    train = pd.read_csv(

        FEATURES_DIR / "train_features.csv"
    )

    validation = pd.read_csv(

        FEATURES_DIR / "validation_features.csv"
    )

    if set(train["participant_id"]) & set(
        validation["participant_id"]
    ):

        raise ValueError(

            "Data Leakage détecté."
        )

    if set(train["exercise"]) != set(EXERCISE_CLASSES):

        raise ValueError(

            "Une ou plusieurs classes sont absentes du Train."
        )

    if set(validation["exercise"]) != set(EXERCISE_CLASSES):

        raise ValueError(

            "Une ou plusieurs classes sont absentes de la validation."
        )

    feature_columns = [

        column

        for column in train.columns

        if column.startswith("f_")
    ]

    X_train = train[feature_columns]

    y_train = train["exercise"]

    X_validation = validation[feature_columns]

    y_validation = validation["exercise"]

    # Donner un poids comparable à chaque vidéo

    sample_weights = (

        1 / train.groupby("video_path")[

            "video_path"

        ].transform("size")
    )

    sample_weights = (

        sample_weights / sample_weights.mean()
    )

    # Pipeline Machine Learning

    model = Pipeline([

        (

            "imputer",

            SimpleImputer(

                strategy="median"
            )
        ),

        (

            "classifier",

            RandomForestClassifier(

                n_estimators=250,

                random_state=RANDOM_STATE,

                n_jobs=-1
            )
        )
    ])

    print("Début de l'entraînement...")

    model.fit(

        X_train,

        y_train,

        classifier__sample_weight=sample_weights
    )

    print("Entraînement terminé.")

    # Évaluation par fenêtre

    predictions = model.predict(X_validation)

    window_accuracy = accuracy_score(

        y_validation,

        predictions
    )

    window_f1 = f1_score(

        y_validation,

        predictions,

        average="macro"
    )

    print("\nAccuracy par fenêtre :", window_accuracy)

    print("F1-score macro par fenêtre :", window_f1)

    # Évaluation par vidéo

    probabilities = model.predict_proba(X_validation)

    classes = model.classes_

    probability_df = pd.DataFrame(

        probabilities,

        columns=classes
    )

    probability_df["video_path"] = (

        validation["video_path"].values
    )

    video_probabilities = probability_df.groupby(

        "video_path"

    )[list(classes)].mean()

    video_predictions = video_probabilities.idxmax(

        axis=1
    )

    video_labels = validation.groupby(

        "video_path"

    )["exercise"].first().reindex(

        video_predictions.index
    )

    video_accuracy = accuracy_score(

        video_labels,

        video_predictions
    )

    video_f1 = f1_score(

        video_labels,

        video_predictions,

        average="macro"
    )

    print("\nAccuracy par vidéo :", video_accuracy)

    print("F1-score macro par vidéo :", video_f1)

    print("\nRapport de classification :")

    print(

        classification_report(

            video_labels,

            video_predictions,

            labels=EXERCISE_CLASSES,

            zero_division=0
        )
    )

    results_dir = BASE_DIR / "results"

    results_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    # Sauvegarde des métriques

    metrics = pd.DataFrame([{

        "window_accuracy": window_accuracy,

        "window_macro_f1": window_f1,

        "video_accuracy": video_accuracy,

        "video_macro_f1": video_f1
    }])

    metrics.to_csv(

        results_dir / "exercise_model_metrics.csv",

        index=False
    )

    report = classification_report(

        video_labels,

        video_predictions,

        labels=EXERCISE_CLASSES,

        output_dict=True,

        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(

        results_dir / "exercise_classification_report.csv"
    )

    # Matrice de confusion

    fig, ax = plt.subplots(figsize=(11, 8))

    ConfusionMatrixDisplay.from_predictions(

        video_labels,

        video_predictions,

        labels=EXERCISE_CLASSES,

        cmap="Blues",

        xticks_rotation=45,

        ax=ax
    )

    plt.title(

        "Matrice de confusion - Validation"
    )

    plt.tight_layout()

    plt.savefig(

        results_dir / "exercise_confusion_matrix.png",

        dpi=150
    )

    plt.close(fig)

    # Sauvegarde du modèle et des features

    EXERCISE_MODEL_PATH.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    joblib.dump({

        "model": model,

        "feature_columns": feature_columns

    }, EXERCISE_MODEL_PATH)

    print("\nModèle sauvegardé :")

    print(EXERCISE_MODEL_PATH)


if __name__ == "__main__":

    train_classifier()