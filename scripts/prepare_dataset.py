import re

import pandas as pd

from sklearn.model_selection import train_test_split

from config.settings import (
    BASE_DIR,
    RAW_DATA_DIR,
    METADATA_DIR,
    EXERCISE_CLASSES,
    RANDOM_STATE
)


def resolve_video_path(value):
    path = BASE_DIR / value
    if path.is_file():
        return value

    root = RAW_DATA_DIR / "subject_wise"
    wrapper = root / "Dataset Subject-wise"
    if path.is_relative_to(root):
        if path.is_relative_to(wrapper):
            candidate = root / path.relative_to(wrapper)
        else:
            candidate = wrapper / path.relative_to(root)
        if candidate.is_file():
            return candidate.relative_to(BASE_DIR).as_posix()

    raise FileNotFoundError(f"Vidéo introuvable : {path}")


def normalize(value):

    value = str(value).strip().lower()

    return re.sub(
        r"[^a-z0-9]+",
        "_",
        value
    ).strip("_")


EXERCISE_MAPPING = {

    "squat": "squat",
    "bodyweight_squat": "squat",
    "leg": "squat",
    "legs": "squat",

    "bicep": "biceps_curl",
    "biceps": "biceps_curl",
    "bicep_curl": "biceps_curl",
    "biceps_curl": "biceps_curl",
    "alternating_dumbbell_bicep_curl": "biceps_curl",

    "push_up": "push_up",
    "pushup": "push_up",
    "pushups": "push_up",
    "standard_push_up": "push_up",
    "chest": "push_up",

    "shoulder": "shoulder_press",
    "shoulders": "shoulder_press",
    "shoulder_press": "shoulder_press",
    "standing_dumbbell_shoulder_press": "shoulder_press",

    "back": "dumbbell_row",
    "dumbbell_row": "dumbbell_row",
    "bent_over_dumbbell_row": "dumbbell_row",

    "abs": "side_bend",
    "side_bend": "side_bend",
    "standing_dumbbell_side_bend": "side_bend",

    "tricep": "triceps_extension",
    "triceps": "triceps_extension",
    "triceps_extension": "triceps_extension",
    "overhead_dumbbell_triceps_extension": "triceps_extension"
}


QUALITY_MAPPING = {

    "good": "good",
    "good_form": "good",
    "good_posture": "good",
    "correct": "good",

    "bad": "bad",
    "bad_form": "bad",
    "bad_posture": "bad",
    "incorrect": "bad"
}


def prepare_dataset():

    print("Chargement du dataset...")

    df = pd.read_csv(

        METADATA_DIR / "inventory.csv",

        dtype={
            "participant_id": str
        }
    )

    print("Nombre initial de vidéos :", len(df))

    required_columns = [

        "video_path",
        "participant_id",
        "exercise_raw",
        "quality_raw",
        "camera_view"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Colonne manquante : {column}"
            )

        if df[column].isna().any():

            raise ValueError(
                f"Valeurs manquantes : {column}"
            )

    df["video_path"] = df["video_path"].map(resolve_video_path)
    df = df.drop_duplicates().copy()

    if df["video_path"].duplicated().any():

        raise ValueError(
            "Plusieurs annotations pour une même vidéo."
        )

    print("Après suppression des doublons :", len(df))

    # Standardisation des exercices

    df["exercise"] = (

        df["exercise_raw"]

        .apply(normalize)

        .map(EXERCISE_MAPPING)
    )

    # Standardisation de la qualité

    df["quality"] = (

        df["quality_raw"]

        .apply(normalize)

        .map(QUALITY_MAPPING)
    )

    # Vérification des exercices non reconnus

    unknown_exercises = df.loc[

        df["exercise"].isna(),

        "exercise_raw"

    ].unique()

    if len(unknown_exercises) > 0:

        raise ValueError(

            f"Exercices non reconnus : {unknown_exercises}"
        )

    # Vérification des qualités non reconnues

    unknown_quality = df.loc[

        df["quality"].isna(),

        "quality_raw"

    ].unique()

    if len(unknown_quality) > 0:

        raise ValueError(

            f"Qualités non reconnues : {unknown_quality}"
        )

    # Encodage numérique

    exercise_labels = {

        exercise: index

        for index, exercise
        in enumerate(EXERCISE_CLASSES)
    }

    df["exercise_label"] = (

        df["exercise"].map(exercise_labels)
    )

    df["quality_label"] = df["quality"].map({

        "bad": 0,

        "good": 1
    })

    if df["exercise_label"].isna().any():

        raise ValueError(
            "Configuration des classes incorrecte."
        )

    # Séparation par participant

    participants = sorted(

        df["participant_id"].unique()
    )

    print(
        "Nombre de participants :",
        len(participants)
    )

    expected_pairs = {

        (exercise, quality)

        for exercise in EXERCISE_CLASSES

        for quality in ["good", "bad"]
    }

    split_found = False

    for attempt in range(100):

        train_people, remaining_people = train_test_split(

            participants,

            test_size=0.30,

            random_state=RANDOM_STATE + attempt
        )

        validation_people, test_people = train_test_split(

            remaining_people,

            test_size=0.50,

            random_state=RANDOM_STATE + attempt
        )

        split_mapping = {

            **{

                person: "train"

                for person in train_people
            },

            **{

                person: "validation"

                for person in validation_people
            },

            **{

                person: "test"

                for person in test_people
            }
        }

        df["split"] = df["participant_id"].map(

            split_mapping
        )

        valid_split = True

        for split in ["train", "validation", "test"]:

            subset = df[df["split"] == split]

            present_pairs = set(

                zip(
                    subset["exercise"],
                    subset["quality"]
                )
            )

            if not expected_pairs.issubset(present_pairs):

                valid_split = False

                break

        if valid_split:

            split_found = True

            break

    if not split_found:

        raise ValueError(

            "Impossible de trouver une séparation "
            "contenant toutes les classes Good/Bad."
        )

    # Enregistrement du dataset complet

    df.to_csv(

        METADATA_DIR / "annotations.csv",

        index=False
    )

    # Enregistrement des trois ensembles

    for split in ["train", "validation", "test"]:

        subset = df[df["split"] == split]

        subset.to_csv(

            METADATA_DIR / f"{split}.csv",

            index=False
        )

        print(

            f"{split} : {len(subset)} vidéos, "

            f"{subset['participant_id'].nunique()} participants"
        )

    print("\nRépartition des exercices :")

    print(

        pd.crosstab(

            df["exercise"],

            df["split"]
        )
    )

    print("\nRépartition de la qualité :")

    print(

        pd.crosstab(

            df["quality"],

            df["split"]
        )
    )

    print("\nDataset préparé avec succès.")


if __name__ == "__main__":

    prepare_dataset()
