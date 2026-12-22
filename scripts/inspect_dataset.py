from pathlib import Path

import cv2
import pandas as pd

from config.settings import (
    RAW_DATA_DIR,
    METADATA_DIR,
    BASE_DIR
)


DATASET_ROOT = RAW_DATA_DIR / "subject_wise"

SUBJECT_WISE_WRAPPER = DATASET_ROOT / "Dataset Subject-wise"

if SUBJECT_WISE_WRAPPER.is_dir():
    DATASET_ROOT = SUBJECT_WISE_WRAPPER


def inspect_dataset():

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dossier introuvable : {DATASET_ROOT}"
        )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    videos = [
        path
        for path in DATASET_ROOT.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".mp4"
    ]

    records = []
    errors = []

    print(f"Nombre de vidéos trouvées : {len(videos)}")

    for path in videos:

        parts = path.relative_to(DATASET_ROOT).parts

        if len(parts) != 5:

            errors.append({
                "video_path": str(path),
                "error": "Structure de dossiers inattendue"
            })

            continue

        participant, exercise, quality, view, filename = parts

        video = cv2.VideoCapture(str(path))

        try:

            success, frame = video.read()

            if not success or frame is None:

                errors.append({
                    "video_path": str(path),
                    "error": "Vidéo illisible"
                })

                continue

            fps = video.get(cv2.CAP_PROP_FPS)

            frame_count = int(
                video.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            height, width = frame.shape[:2]

            duration = (
                frame_count / fps
                if fps > 0
                else 0
            )

            records.append({

                "video_path": path.relative_to(
                    BASE_DIR
                ).as_posix(),

                "participant_id": participant,
                "exercise_raw": exercise,
                "quality_raw": quality,
                "camera_view": view,
                "filename": filename,
                "fps": round(fps, 2),
                "width": width,
                "height": height,
                "frame_count": frame_count,
                "duration": round(duration, 2)
            })

        finally:

            video.release()

    if not records:
        raise ValueError(
            "Aucune vidéo valide. Vérifiez la structure du dataset."
        )

    df = pd.DataFrame(records)

    output_path = METADATA_DIR / "inventory.csv"

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    if errors:

        pd.DataFrame(errors).to_csv(
            METADATA_DIR / "video_errors.csv",
            index=False
        )

    print("\nNombre de vidéos valides :", len(df))
    print("Nombre d'erreurs :", len(errors))

    print("\nExercices disponibles :")
    print(df["exercise_raw"].value_counts())

    print("\nQualité des mouvements :")
    print(df["quality_raw"].value_counts())

    print("\nNombre de participants :")
    print(df["participant_id"].nunique())

    print("\nAngles de caméra :")
    print(df["camera_view"].value_counts())

    print("\nFichier créé :", output_path)


if __name__ == "__main__":

    inspect_dataset()