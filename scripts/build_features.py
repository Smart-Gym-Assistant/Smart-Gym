import argparse

import numpy as np
import pandas as pd

from config.settings import (
    LANDMARKS_DIR,
    FEATURES_DIR,
    BASE_DIR,
    WINDOW_SIZE,
    WINDOW_STRIDE
)

from src.features import (
    extract_frame_features,
    summarize_window
)


def build_features(split):

    manifest = pd.read_csv(

        LANDMARKS_DIR / split / "manifest.csv",

        dtype={"participant_id": str}
    )

    manifest = manifest[

        manifest["status"] == "success"
    ]

    records = []

    skipped = 0

    total = len(manifest)

    for index, row in enumerate(

        manifest.to_dict("records"),

        start=1
    ):

        print(

            f"[{index}/{total}] "

            f"{row['exercise']}"
        )

        path = BASE_DIR / row["landmark_path"]

        with np.load(path) as data:

            landmarks = data["landmarks"]

            world_landmarks = data["world_landmarks"]

            timestamps = data["timestamps_ms"]

        frame_features = np.array([

            extract_frame_features(

                landmarks[i],

                world_landmarks[i]
            )

            for i in range(len(landmarks))
        ])

        for start in range(

            0,

            len(frame_features) - WINDOW_SIZE + 1,

            WINDOW_STRIDE
        ):

            end = start + WINDOW_SIZE

            window = frame_features[start:end]

            window_times = timestamps[start:end]

            if np.any(

                np.diff(window_times) > 500
            ):

                skipped += 1

                continue

            features = summarize_window(window)

            if features is None:

                skipped += 1

                continue

            records.append({

                **features,

                "exercise": row["exercise"],

                "exercise_label": row["exercise_label"],

                "quality": row["quality"],

                "quality_label": row["quality_label"],

                "participant_id": row["participant_id"],

                "video_path": row["video_path"],

                "split": split,

                "start_frame": start,

                "end_frame": end
            })

    if not records:

        raise ValueError(

            "Aucune fenêtre exploitable."
        )

    FEATURES_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    df = pd.DataFrame(records)

    output = FEATURES_DIR / f"{split}_features.csv"

    df.to_csv(

        output,

        index=False
    )

    print("\nExtraction terminée.")

    print("Dimensions :", df.shape)

    print("Fenêtres ignorées :", skipped)

    print("Vidéos représentées :", df["video_path"].nunique())

    print("\nDistribution des exercices :")

    print(df["exercise"].value_counts())

    print("\nFichier généré :", output)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--split",

        choices=["train", "validation", "test"],

        required=True
    )

    args = parser.parse_args()

    build_features(args.split)