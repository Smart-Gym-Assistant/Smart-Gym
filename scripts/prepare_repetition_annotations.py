import pandas as pd

from config.settings import METADATA_DIR


df = pd.read_csv(
    METADATA_DIR / "train.csv"
)

# Sélectionner trois vidéos par exercice

samples = (

    df.sample(
        frac=1,
        random_state=42
    )

    .groupby("exercise")

    .head(3)
)

annotations = samples[[

    "video_path",

    "exercise"

]].copy()

annotations["expected_repetitions"] = ""

output = METADATA_DIR / "repetition_annotations.csv"

if output.exists():

    raise FileExistsError(
        "Le fichier existe déjà. Ne pas écraser les annotations."
    )

annotations.to_csv(

    output,

    index=False
)

print("Fichier créé :", output)

print("Nombre de vidéos sélectionnées :", len(annotations))