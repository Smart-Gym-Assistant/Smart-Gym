import pandas as pd

from config.settings import (

    BASE_DIR,

    METADATA_DIR,

    EXERCISE_CLASSES
)


def load_dataset():

    return pd.read_csv(

        METADATA_DIR / "annotations.csv"
    )


def test_dataset_not_empty():

    df = load_dataset()

    assert len(df) > 0


def test_exercise_classes():

    df = load_dataset()

    assert set(df["exercise"].unique()) == set(

        EXERCISE_CLASSES
    )


def test_quality_classes():

    df = load_dataset()

    assert set(df["quality"].unique()) == {

        "good", "bad"
    }


def test_exercise_labels():

    df = load_dataset()

    assert set(df["exercise_label"].unique()) == set(

        range(len(EXERCISE_CLASSES))
    )


def test_quality_labels():

    df = load_dataset()

    assert set(df["quality_label"].unique()) == {

        0, 1
    }


def test_no_duplicate_videos():

    df = load_dataset()

    assert df["video_path"].duplicated().sum() == 0


def test_no_missing_values():

    df = load_dataset()

    columns = [

        "video_path",

        "exercise",

        "quality",

        "participant_id",

        "split"
    ]

    assert df[columns].isnull().sum().sum() == 0


def test_video_paths():

    df = load_dataset()

    assert all(

        (BASE_DIR / path).is_file()

        for path in df["video_path"]
    )


def test_no_data_leakage():

    df = load_dataset()

    participants = df.groupby(

        "participant_id"

    )["split"].nunique()

    assert participants.max() == 1


def test_splits():

    df = load_dataset()

    assert set(df["split"].unique()) == {

        "train",

        "validation",

        "test"
    }


def test_classes_in_each_split():

    df = load_dataset()

    for split in ["train", "validation", "test"]:

        subset = df[df["split"] == split]

        assert set(subset["exercise"].unique()) == set(

            EXERCISE_CLASSES
        )


def test_quality_per_exercise_and_split():

    df = load_dataset()

    for split in ["train", "validation", "test"]:

        for exercise in EXERCISE_CLASSES:

            subset = df[

                (df["split"] == split) &

                (df["exercise"] == exercise)
            ]

            assert set(subset["quality"].unique()) == {

                "good",

                "bad"
            }