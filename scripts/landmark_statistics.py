import argparse

import pandas as pd
import matplotlib.pyplot as plt

from config.settings import (
    LANDMARKS_DIR,
    BASE_DIR
)


def generate_statistics(split):

    manifest = pd.read_csv(

        LANDMARKS_DIR / split / "manifest.csv"
    )

    successful = manifest[

        manifest["status"] == "success"
    ]

    if successful.empty:

        raise ValueError(
            "Aucune extraction réussie."
        )

    results_dir = BASE_DIR / "results"

    results_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    statistics = successful.groupby(

        "exercise"

    ).agg(

        videos=("video_path", "count"),

        total_frames=("total_frames", "sum"),

        detected_frames=("detected_frames", "sum"),

        mean_detection_rate=("detection_rate", "mean")
    )

    statistics["mean_detection_rate"] *= 100

    statistics.to_csv(

        results_dir / f"landmark_statistics_{split}.csv"
    )

    statistics["mean_detection_rate"].plot(

        kind="bar",

        figsize=(12, 6),

        color="green"
    )

    plt.title(

        f"Taux moyen de détection - {split}"
    )

    plt.xlabel("Exercice")

    plt.ylabel("Taux de détection (%)")

    plt.ylim(0, 100)

    plt.xticks(rotation=35)

    plt.tight_layout()

    plt.savefig(

        results_dir / f"landmark_detection_{split}.png",

        dpi=150
    )

    plt.close()

    print(statistics)

    print("\nStatistiques générées avec succès.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--split", default="train")

    args = parser.parse_args()

    generate_statistics(args.split)