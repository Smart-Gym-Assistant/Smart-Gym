
import argparse
import time

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

from config.settings import EXERCISE_MODEL_PATH

from src.quality_predictor import QualityPredictor


BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = BASE_DIR / "results"

METADATA_DIR = BASE_DIR / "data" / "metadata"


EXERCISES = {
    "abs": "side_bend",
    "back": "dumbbell_row",
    "bicep_curl": "biceps_curl",
    "push_up": "push_up",
    "shoulder": "shoulder_press",
    "squat": "squat",
    "tricep": "triceps_extension"
}


# =============================================
# 1. Normalisation des chemins
# =============================================

def normalize_path(path):

    return str(path).replace("\\", "/")


# =============================================
# 2. Recuperation des participants
# =============================================

def participant_ids(paths):

    return {
        normalize_path(path).split("/")[-5]
        for path in paths
    }


# =============================================
# 3. Extraction des labels
# =============================================

def extract_labels(path):

    parts = normalize_path(path).split("/")

    exercise = EXERCISES[parts[-4].lower()]

    quality = parts[-3].lower()

    if quality not in ["good", "bad"]:

        raise ValueError(
            f"Qualite inconnue : {quality}"
        )

    return exercise, quality


# =============================================
# 4. Limitation du parallelisme
# =============================================

def limit_parallelism(model):

    params = model.get_params(deep=True)

    updates = {

        name: 1

        for name in params

        if name == "n_jobs"
        or name.endswith("__n_jobs")
    }

    if updates:

        model.set_params(**updates)

    return model


# =============================================
# 5. Evaluation finale
# =============================================

def evaluate_final_models(features_path):

    start_time = time.perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    features_path = Path(features_path)

    if not features_path.is_file():

        raise FileNotFoundError(
            f"Fichier introuvable : {features_path}"
        )

    print("\n" + "=" * 60)

    print("EVALUATION FINALE - SMART GYM ASSISTANT")

    print("=" * 60)

    # ==========================================
    # Chargement des donnees
    # ==========================================

    print("\nChargement des donnees...", flush=True)

    df = pd.read_csv(features_path)

    df = df.reset_index(drop=True)

    if df.empty:

        raise ValueError(
            "Aucune caracteristique de test."
        )

    if "video_path" not in df.columns:

        raise ValueError(
            "Colonne video_path manquante."
        )

    train = pd.read_csv(
        METADATA_DIR / "train.csv"
    )

    validation = pd.read_csv(
        METADATA_DIR / "validation.csv"
    )

    test = pd.read_csv(
        METADATA_DIR / "test.csv"
    )

    # ==========================================
    # Verification des participants
    # ==========================================

    train_ids = participant_ids(
        train["video_path"]
    )

    validation_ids = participant_ids(
        validation["video_path"]
    )

    test_ids = participant_ids(
        test["video_path"]
    )

    if test_ids & (train_ids | validation_ids):

        raise ValueError(
            "Fuite de donnees detectee."
        )

    print("Absence de fuite de donnees : OK")

    # ==========================================
    # Verification du split test
    # ==========================================

    allowed_paths = set(
        test["video_path"].map(normalize_path)
    )

    df["video_path"] = df["video_path"].map(
        normalize_path
    )

    if not set(df["video_path"]).issubset(
        allowed_paths
    ):

        raise ValueError(
            "Certaines videos ne font pas "
            "partie du split test."
        )

    print("Verification du split test : OK")

    print("Nombre de participants :", len(test_ids))

    print("Nombre de lignes :", len(df))

    print(
        "Nombre de videos :",
        df["video_path"].nunique()
    )

    # ==========================================
    # Chargement des modeles
    # ==========================================

    print("\nChargement des modeles...", flush=True)

    bundle = joblib.load(
        EXERCISE_MODEL_PATH
    )

    exercise_model = bundle["model"]

    feature_columns = list(
        bundle["feature_columns"]
    )

    quality_predictor = QualityPredictor()

    # Limitation du parallelisme

    limit_parallelism(exercise_model)

    for name, quality_model in (
        quality_predictor.models.items()
    ):

        limit_parallelism(quality_model)

        print(
            f"Modele de qualite charge : {name}"
        )

    print("Modeles charges avec succes.")

    # ==========================================
    # Preparation des caracteristiques
    # ==========================================

    missing_columns = (
        set(feature_columns)
        - set(df.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Caracteristiques manquantes : "
            f"{missing_columns}"
        )

    X = (
        df[feature_columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
    )

    print(
        "\nNombre de caracteristiques :",
        len(feature_columns)
    )

    # ==========================================
    # Recuperation des labels reels
    # ==========================================

    labels = df["video_path"].apply(
        extract_labels
    )

    expected_exercises = np.array(
        [item[0] for item in labels],
        dtype=object
    )

    expected_qualities = np.array(
        [item[1] for item in labels],
        dtype=object
    )

    # ==========================================
    # 6. Evaluation de la reconnaissance
    # ==========================================

    print(
        "\nEvaluation de la reconnaissance...",
        flush=True
    )

    predicted_exercises = (
        exercise_model.predict(X)
    )

    print(
        "Reconnaissance terminee.",
        flush=True
    )

    # ==========================================
    # 7. Evaluation de la qualite par lots
    # ==========================================

    print(
        "\nEvaluation de la qualite...",
        flush=True
    )

    predicted_qualities = np.full(
        len(df),
        "unknown",
        dtype=object
    )

    quality_scores = np.zeros(
        len(df),
        dtype=float
    )

    quality_columns = list(
        quality_predictor.feature_columns
    )

    missing_quality_columns = (
        set(quality_columns)
        - set(X.columns)
    )

    if missing_quality_columns:

        raise ValueError(
            f"Caracteristiques de qualite "
            f"manquantes : "
            f"{missing_quality_columns}"
        )

    exercises = list(EXERCISES.values())

    for number, exercise in enumerate(
        exercises,
        start=1
    ):

        print(
            f"\n[{number}/{len(exercises)}] "
            f"Evaluation : {exercise}",
            flush=True
        )

        indices = np.flatnonzero(
            expected_exercises == exercise
        )

        if len(indices) == 0:

            print(
                "Aucun exemple disponible."
            )

            continue

        if exercise not in quality_predictor.models:

            raise ValueError(
                f"Modele de qualite absent : "
                f"{exercise}"
            )

        X_exercise = X.iloc[
            indices
        ][quality_columns]

        # Respecter la regle de QualityPredictor :
        # refuser les fenetres avec plus de 30 %
        # de caracteristiques manquantes.

        valid_mask = (
            X_exercise.isna().mean(axis=1)
            <= 0.30
        ).to_numpy()

        valid_indices = indices[valid_mask]

        if len(valid_indices) == 0:

            print(
                "Aucune caracteristique valide."
            )

            continue

        X_valid = X_exercise.iloc[
            np.flatnonzero(valid_mask)
        ]

        quality_model = (
            quality_predictor.models[exercise]
        )

        # Une prediction par lot au lieu
        # d'une prediction par ligne.

        probabilities = (
            quality_model.predict_proba(X_valid)
        )

        best_indices = np.argmax(
            probabilities,
            axis=1
        )

        predictions = (
            quality_model.classes_[best_indices]
        )

        scores = np.max(
            probabilities,
            axis=1
        )

        predicted_qualities[
            valid_indices
        ] = predictions

        quality_scores[
            valid_indices
        ] = scores

        print(
            f"Exemples evalues : "
            f"{len(valid_indices)}/{len(indices)}",
            flush=True
        )

    # ==========================================
    # 8. Construction des resultats
    # ==========================================

    results = pd.DataFrame({

        "video_path": df["video_path"],

        "expected_exercise":
            expected_exercises,

        "predicted_exercise":
            predicted_exercises,

        "expected_quality":
            expected_qualities,

        "predicted_quality":
            predicted_qualities,

        "quality_score":
            quality_scores

    })

    results["exercise_correct"] = (

        results["expected_exercise"]

        == results["predicted_exercise"]
    )

    results["quality_correct"] = (

        results["expected_quality"]

        == results["predicted_quality"]
    )

    results["joint_correct"] = (

        results["exercise_correct"]

        & results["quality_correct"]
    )

    # ==========================================
    # 9. Metriques de reconnaissance
    # ==========================================

    exercise_accuracy = accuracy_score(

        results["expected_exercise"],

        results["predicted_exercise"]
    )

    exercise_f1 = f1_score(

        results["expected_exercise"],

        results["predicted_exercise"],

        average="macro",

        zero_division=0
    )

    # ==========================================
    # 10. Metriques de qualite
    # ==========================================

    quality_accuracy = accuracy_score(

        results["expected_quality"],

        results["predicted_quality"]
    )

    quality_f1 = f1_score(

        results["expected_quality"],

        results["predicted_quality"],

        labels=["good", "bad"],

        average="macro",

        zero_division=0
    )

    quality_coverage = (

        results["predicted_quality"] != "unknown"

    ).mean()

    joint_accuracy = (
        results["joint_correct"].mean()
    )

    # ==========================================
    # 11. Sauvegarde des metriques
    # ==========================================

    metrics = pd.DataFrame([

        {
            "model": "Exercise Recognition",

            "accuracy": exercise_accuracy,

            "f1_macro": exercise_f1
        },

        {
            "model": "Quality Classification",

            "accuracy": quality_accuracy,

            "f1_macro": quality_f1
        }

    ])

    metrics.to_csv(

        RESULTS_DIR / "final_model_metrics.csv",

        index=False
    )

    results.to_csv(

        RESULTS_DIR / "final_model_predictions.csv",

        index=False
    )

    # ==========================================
    # 12. Rapports de classification
    # ==========================================

    exercise_report = classification_report(

        results["expected_exercise"],

        results["predicted_exercise"],

        zero_division=0
    )

    quality_report = classification_report(

        results["expected_quality"],

        results["predicted_quality"],

        zero_division=0
    )

    (
        RESULTS_DIR / "final_exercise_report.txt"

    ).write_text(

        exercise_report,

        encoding="utf-8"
    )

    (
        RESULTS_DIR / "final_quality_report.txt"

    ).write_text(

        quality_report,

        encoding="utf-8"
    )

    # ==========================================
    # 13. Matrices de confusion
    # ==========================================

    exercise_matrix = pd.crosstab(

        results["expected_exercise"],

        results["predicted_exercise"]
    )

    exercise_matrix.to_csv(

        RESULTS_DIR / "final_exercise_confusion.csv"
    )

    quality_matrix = pd.crosstab(

        results["expected_quality"],

        results["predicted_quality"]
    )

    quality_matrix.to_csv(

        RESULTS_DIR / "final_quality_confusion.csv"
    )

    # ==========================================
    # 14. Resultats par exercice
    # ==========================================

    exercise_results = []

    for exercise in exercises:

        subset = results[
            results["expected_exercise"]
            == exercise
        ]

        if subset.empty:

            continue

        exercise_results.append({

            "exercise": exercise,

            "samples": len(subset),

            "exercise_accuracy":
                subset["exercise_correct"].mean(),

            "quality_accuracy":
                subset["quality_correct"].mean(),

            "joint_accuracy":
                subset["joint_correct"].mean()

        })

    pd.DataFrame(exercise_results).to_csv(

        RESULTS_DIR /
        "final_results_by_exercise.csv",

        index=False
    )

    # ==========================================
    # 15. Metriques combinees
    # ==========================================

    elapsed_time = (
        time.perf_counter() - start_time
    )

    pd.DataFrame([{

        "joint_accuracy": joint_accuracy,

        "quality_coverage": quality_coverage,

        "samples": len(results),

        "videos":
            results["video_path"].nunique(),

        "evaluation_time_seconds":
            round(elapsed_time, 2)

    }]).to_csv(

        RESULTS_DIR / "final_joint_metrics.csv",

        index=False
    )

    # ==========================================
    # 16. Affichage des resultats
    # ==========================================

    print("\n" + "=" * 60)

    print("RESULTATS FINAUX")

    print("=" * 60)

    print(metrics.to_string(index=False))

    print(
        "\nAccuracy reconnaissance :",
        f"{exercise_accuracy:.2%}"
    )

    print(
        "F1-score reconnaissance :",
        f"{exercise_f1:.4f}"
    )

    print(
        "\nAccuracy qualite :",
        f"{quality_accuracy:.2%}"
    )

    print(
        "F1-score qualite :",
        f"{quality_f1:.4f}"
    )

    print(
        "Couverture qualite :",
        f"{quality_coverage:.2%}"
    )

    print(
        "\nAccuracy combinee :",
        f"{joint_accuracy:.2%}"
    )

    print(
        "Lignes evaluees :",
        len(results)
    )

    print(
        "Videos evaluees :",
        results["video_path"].nunique()
    )

    print(
        "Temps total :",
        f"{elapsed_time:.2f} secondes"
    )

    print("\nRAPPORT DE RECONNAISSANCE")

    print(exercise_report)

    print("\nRAPPORT DE QUALITE")

    print(quality_report)

    print("\nResultats sauvegardes dans :")

    print(RESULTS_DIR)

    print("\nEvaluation terminee avec succes.")


# =============================================
# Point d'entree
# =============================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--features",

        required=True,

        help="Chemin du fichier test_features.csv"
    )

    args = parser.parse_args()

    evaluate_final_models(args.features)
