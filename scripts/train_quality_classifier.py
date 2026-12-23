import joblib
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
    BASE_DIR,
    FEATURES_DIR,
    QUALITY_MODEL_PATH,
    EXERCISE_CLASSES,
    RANDOM_STATE
)


def train_quality_classifier():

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

    feature_columns = [

        column

        for column in train.columns

        if column.startswith("f_")
    ]

    models = {}

    metrics = []

    video_results = []

    for exercise in EXERCISE_CLASSES:

        print("\n" + "=" * 50)

        print(f"Entraînement : {exercise}")

        train_subset = train[

            train["exercise"] == exercise
        ].copy()

        val_subset = validation[

            validation["exercise"] == exercise
        ].copy()

        if set(train_subset["quality"]) != {

            "good", "bad"
        }:

            raise ValueError(

                f"Classes Good/Bad manquantes : {exercise}"
            )

        if set(val_subset["quality"]) != {

            "good", "bad"
        }:

            raise ValueError(

                f"Validation Good/Bad incomplète : {exercise}"
            )

        X_train = train_subset[feature_columns]

        y_train = train_subset["quality"]

        X_val = val_subset[feature_columns]

        y_val = val_subset["quality"]

        weights = (

            1 / train_subset.groupby("video_path")[

                "video_path"

            ].transform("size")
        )

        weights = weights / weights.mean()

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

                    n_estimators=200,

                    random_state=RANDOM_STATE,

                    n_jobs=-1
                )
            )
        ])

        model.fit(

            X_train,

            y_train,

            classifier__sample_weight=weights
        )

        predictions = model.predict(X_val)

        window_accuracy = accuracy_score(

            y_val,

            predictions
        )

        window_f1 = f1_score(

            y_val,

            predictions,

            average="macro"
        )

        probabilities = model.predict_proba(X_val)

        good_index = list(model.classes_).index("good")

        video_predictions = pd.DataFrame({

            "video_path": val_subset["video_path"].values,

            "actual_quality": y_val.values,

            "probability_good": probabilities[:, good_index]
        })

        video_predictions = video_predictions.groupby(

            "video_path",

            as_index=False

        ).agg({

            "actual_quality": "first",

            "probability_good": "mean"
        })

        video_predictions["predicted_quality"] = (

            video_predictions["probability_good"]

            .apply(

                lambda value:

                "good" if value >= 0.5 else "bad"
            )
        )

        video_predictions["exercise"] = exercise

        video_accuracy = accuracy_score(

            video_predictions["actual_quality"],

            video_predictions["predicted_quality"]
        )

        video_f1 = f1_score(

            video_predictions["actual_quality"],

            video_predictions["predicted_quality"],

            average="macro"
        )

        metrics.append({

            "exercise": exercise,

            "window_accuracy": window_accuracy,

            "window_macro_f1": window_f1,

            "video_accuracy": video_accuracy,

            "video_macro_f1": video_f1,

            "validation_videos": len(video_predictions)
        })

        video_results.append(video_predictions)

        models[exercise] = model

        print("Accuracy par vidéo :", video_accuracy)

        print("F1-score par vidéo :", video_f1)

        print(

            classification_report(

                video_predictions["actual_quality"],

                video_predictions["predicted_quality"],

                zero_division=0
            )
        )

    QUALITY_MODEL_PATH.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    joblib.dump({

        "models": models,

        "feature_columns": feature_columns

    }, QUALITY_MODEL_PATH)

    results_dir = BASE_DIR / "results"

    results_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    metrics_df = pd.DataFrame(metrics)

    metrics_df.to_csv(

        results_dir / "quality_model_metrics.csv",

        index=False
    )

    all_predictions = pd.concat(

        video_results,

        ignore_index=True
    )

    all_predictions.to_csv(

        results_dir / "quality_validation_predictions.csv",

        index=False
    )

    # Matrice de confusion globale

    fig, ax = plt.subplots(figsize=(6, 6))

    ConfusionMatrixDisplay.from_predictions(

        all_predictions["actual_quality"],

        all_predictions["predicted_quality"],

        labels=["good", "bad"],

        cmap="Blues",

        ax=ax
    )

    plt.title("Classification Good/Bad - Validation")

    plt.tight_layout()

    plt.savefig(

        results_dir / "quality_confusion_matrix.png",

        dpi=150
    )

    plt.close(fig)

    # Comparaison par exercice

    metrics_df.set_index("exercise")[[

        "video_accuracy",

        "video_macro_f1"

    ]].plot(

        kind="bar",

        figsize=(12, 6),

        color=["steelblue", "seagreen"]
    )

    plt.title("Performances de qualité par exercice")

    plt.ylabel("Score")

    plt.ylim(0, 1)

    plt.xticks(rotation=35)

    plt.tight_layout()

    plt.savefig(

        results_dir / "quality_model_comparison.png",

        dpi=150
    )

    plt.close()

    print("\nEntraînement terminé.")

    print("Nombre de modèles :", len(models))

    print("Modèles sauvegardés :", QUALITY_MODEL_PATH)

    print("\nRésultats :")

    print(metrics_df)


if __name__ == "__main__":

    train_quality_classifier()
    