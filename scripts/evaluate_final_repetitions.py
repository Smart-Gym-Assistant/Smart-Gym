
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config.settings import TARGET_FPS

from src.pose_detector import PoseDetector

from src.repetition_counter import RepetitionCounter


BASE_DIR = Path(__file__).resolve().parents[1]

METADATA_DIR = BASE_DIR / "data" / "metadata"

RESULTS_DIR = BASE_DIR / "results"


def normalize_path(path):

    return str(path).replace("\\", "/")


def count_video(video_path, exercise):

    video = cv2.VideoCapture(str(video_path))

    counter = RepetitionCounter()

    try:

        if not video.isOpened():

            raise RuntimeError(
                f"Video illisible : {video_path}"
            )

        fps = video.get(cv2.CAP_PROP_FPS)

        if not np.isfinite(fps) or fps <= 0:

            raise ValueError("FPS invalide.")

        if exercise not in counter.counters:

            raise ValueError(
                f"Exercice inconnu : {exercise}"
            )

        frame_index = 0

        last_sample = None

        interval = 1000 / TARGET_FPS

        with PoseDetector() as detector:

            while True:

                success, frame = video.read()

                if not success:

                    break

                timestamp = int(
                    frame_index * 1000 / fps
                )

                frame_index += 1

                if (
                    last_sample is not None
                    and timestamp - last_sample
                    < interval * 0.9
                ):

                    continue

                last_sample = timestamp

                landmarks, world = detector.detect(
                    frame,
                    timestamp
                )

                if landmarks is None or world is None:

                    counter.update(
                        "unknown",
                        None,
                        None,
                        timestamp
                    )

                    continue

                counter.update(
                    exercise,
                    landmarks,
                    world,
                    timestamp
                )

        if frame_index == 0:

            raise RuntimeError(
                "Aucune image video lue."
            )

        return counter.get_count(exercise)

    finally:

        video.release()


def evaluate_repetitions():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    annotations = pd.read_csv(
        METADATA_DIR /
        "repetition_annotations.csv"
    )

    test = pd.read_csv(
        METADATA_DIR / "test.csv"
    )

    annotations["video_path"] = (
        annotations["video_path"].map(normalize_path)
    )

    test_paths = set(
        test["video_path"].map(normalize_path)
    )

    annotations = annotations[
        annotations["video_path"].isin(test_paths)
    ].copy()

    if annotations.empty:

        raise ValueError(
            "Aucune video annotee dans le split test. "
            "Annotez des videos existantes du split test."
        )

    expected = pd.to_numeric(
        annotations["expected_repetitions"],
        errors="raise"
    )

    if (
        expected.isna().any()
        or (expected < 0).any()
        or (expected % 1 != 0).any()
    ):

        raise ValueError(
            "Annotations de repetitions invalides."
        )

    if annotations["video_path"].duplicated().any():

        raise ValueError(
            "Videos dupliquees dans les annotations."
        )

    records = []

    for index, (_, row) in enumerate(
        annotations.iterrows(),
        start=1
    ):

        video_path = BASE_DIR / row["video_path"]

        exercise = row["exercise"]

        expected_count = int(
            row["expected_repetitions"]
        )

        if not video_path.is_file():

            raise FileNotFoundError(video_path)

        predicted = count_video(
            video_path,
            exercise
        )

        error = predicted - expected_count

        records.append({
            "video_path": row["video_path"],
            "exercise": exercise,
            "expected_repetitions": expected_count,
            "predicted_repetitions": predicted,
            "error": error,
            "absolute_error": abs(error)
        })

        print(
            f"[{index}/{len(annotations)}] "
            f"{exercise} | "
            f"Attendu : {expected_count} | "
            f"Detecte : {predicted}"
        )

    results = pd.DataFrame(records)

    mae = results["absolute_error"].mean()

    rmse = np.sqrt(
        np.mean(results["error"] ** 2)
    )

    exact_match = (
        results["error"] == 0
    ).mean()

    metrics = pd.DataFrame([{
        "videos": len(results),
        "mae": mae,
        "rmse": rmse,
        "exact_match": exact_match
    }])

    results.to_csv(
        RESULTS_DIR /
        "final_repetition_predictions.csv",
        index=False
    )

    metrics.to_csv(
        RESULTS_DIR /
        "final_repetition_metrics.csv",
        index=False
    )

    print("\nEVALUATION FINALE DU COMPTEUR")

    print(metrics.to_string(index=False))


if __name__ == "__main__":

    evaluate_repetitions()
