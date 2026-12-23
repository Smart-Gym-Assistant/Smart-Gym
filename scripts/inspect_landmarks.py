import argparse

import numpy as np
import pandas as pd

from config.settings import (
    BASE_DIR,
    LANDMARKS_DIR,
    PROCESSED_DATA_DIR
)


def inspect_landmarks(split, smoke=False):

    if smoke:

        directory = PROCESSED_DATA_DIR / "smoke" / split

    else:

        directory = LANDMARKS_DIR / split

    manifest = pd.read_csv(

        directory / "manifest.csv"
    )

    print("Nombre de vidéos :", len(manifest))

    print("\nStatut :")

    print(manifest["status"].value_counts())

    successful = manifest[

        manifest["status"] == "success"
    ]

    if successful.empty:

        raise ValueError(
            "Aucune extraction réussie."
        )

    print("\nTaux de détection par exercice :")

    print(

        successful.groupby("exercise")[

            "detection_rate"

        ].mean()
    )

    first = successful.iloc[0]

    path = BASE_DIR / first["landmark_path"]

    with np.load(path) as data:

        print("\nExemple de fichier :", path.name)

        print("Exercice :", first["exercise"])

        print("Qualité :", first["quality"])

        print(

            "Dimensions landmarks :",

            data["landmarks"].shape
        )

        print(

            "Dimensions coordonnées 3D :",

            data["world_landmarks"].shape
        )

        print(

            "Dimensions timestamps :",

            data["timestamps_ms"].shape
        )

        print(

            "Nombre de poses détectées :",

            data["detected"].sum()
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--split", default="train")

    parser.add_argument("--smoke", action="store_true")

    args = parser.parse_args()

    inspect_landmarks(args.split, args.smoke)