import argparse
import hashlib

import numpy as np
import pandas as pd

from config.settings import (
    BASE_DIR,
    METADATA_DIR,
    PROCESSED_DATA_DIR,
    LANDMARKS_DIR
)

from src.landmark_extractor import (
    extract_video_landmarks
)


def extract_dataset(split, limit=None):

    annotations_path = METADATA_DIR / f"{split}.csv"

    df = pd.read_csv(

        annotations_path,

        dtype={"participant_id": str}
    )

    if limit is not None:

        df = df.head(limit)

        output_dir = (

            PROCESSED_DATA_DIR / "smoke" / split
        )

    else:

        output_dir = LANDMARKS_DIR / split

    output_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    records = []

    total = len(df)

    print(f"Ensemble : {split}")

    print(f"Nombre de vidéos à traiter : {total}")

    for index, row in enumerate(

        df.to_dict("records"),

        start=1
    ):

        video_path = BASE_DIR / row["video_path"]

        video_id = hashlib.sha256(

            row["video_path"].encode("utf-8")

        ).hexdigest()[:16]

        output_path = output_dir / f"{video_id}.npz"

        print(

            f"[{index}/{total}] "

            f"{row['exercise']} - "

            f"{video_path.name}"
        )

        record = {

            "video_path": row["video_path"],

            "exercise": row["exercise"],

            "exercise_label": row["exercise_label"],

            "quality": row["quality"],

            "quality_label": row["quality_label"],

            "participant_id": row["participant_id"],

            "camera_view": row["camera_view"],

            "split": split
        }

        try:

            data = extract_video_landmarks(

                video_path
            )

            detection_rate = float(

                data["detected"].mean()
            )

            np.savez_compressed(

                output_path,

                **data
            )

            record.update({

                "landmark_path": output_path.relative_to(

                    BASE_DIR

                ).as_posix(),

                "total_frames": len(data["landmarks"]),

                "detected_frames": int(
                    data["detected"].sum()
                ),

                "detection_rate": detection_rate,

                "status": "success",

                "error": ""
            })

            print(

                f"  Détection : {detection_rate:.2%}"
            )

        except Exception as error:

            record.update({

                "landmark_path": "",

                "total_frames": 0,

                "detected_frames": 0,

                "detection_rate": 0,

                "status": "error",

                "error": str(error)
            })

            print(f"  ERREUR : {error}")

        records.append(record)

    if not records:

        raise ValueError(
            "Aucune vidéo à traiter."
        )

    manifest = pd.DataFrame(records)

    manifest.to_csv(

        output_dir / "manifest.csv",

        index=False
    )

    successful = manifest[

        manifest["status"] == "success"
    ]

    print("\nExtraction terminée.")

    print("Vidéos traitées :", len(manifest))

    print("Vidéos réussies :", len(successful))

    print(

        "Erreurs :",

        (manifest["status"] == "error").sum()
    )

    if not successful.empty:

        print(

            "Taux moyen de détection :",

            f"{successful['detection_rate'].mean():.2%}"
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--split",

        choices=["train", "validation", "test"],

        required=True
    )

    parser.add_argument(

        "--limit",

        type=int,

        default=None
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:

        parser.error("--limit doit être positif.")

    extract_dataset(

        args.split,

        args.limit
    )