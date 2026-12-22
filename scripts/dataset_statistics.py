import pandas as pd
import matplotlib.pyplot as plt

from config.settings import (
    METADATA_DIR,
    BASE_DIR
)


df = pd.read_csv(

    METADATA_DIR / "annotations.csv"
)

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(

    parents=True,

    exist_ok=True
)


# 1. Distribution des exercices

plt.figure(figsize=(12, 6))

df["exercise"].value_counts().plot(

    kind="bar",

    color="steelblue"
)

plt.title("Distribution des exercices")

plt.xlabel("Exercice")
plt.ylabel("Nombre de vidéos")

plt.xticks(rotation=35)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "exercise_distribution.png",

    dpi=150
)

plt.close()


# 2. Distribution Good / Bad

plt.figure(figsize=(8, 6))

df["quality"].value_counts().reindex(

    ["good", "bad"],

    fill_value=0

).plot(

    kind="bar",

    color=["#2ecc71", "#e74c3c"]
)

plt.title("Qualité des mouvements")

plt.xlabel("Qualité")
plt.ylabel("Nombre de vidéos")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "quality_distribution.png",

    dpi=150
)

plt.close()


# 3. Qualité par exercice

quality_table = pd.crosstab(

    df["exercise"],

    df["quality"]
)

quality_table = quality_table.reindex(

    columns=["good", "bad"],

    fill_value=0
)

quality_table.plot(

    kind="bar",

    figsize=(12, 6),

    color=["#2ecc71", "#e74c3c"]
)

plt.title("Qualité par exercice")

plt.xlabel("Exercice")
plt.ylabel("Nombre de vidéos")

plt.xticks(rotation=35)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "quality_per_exercise.png",

    dpi=150
)

plt.close()


# 4. Répartition du dataset

plt.figure(figsize=(8, 8))

df["split"].value_counts().reindex(

    ["train", "validation", "test"]

).plot(

    kind="pie",

    autopct="%1.1f%%",

    colors=["#3498db", "#f1c40f", "#2ecc71"]
)

plt.title("Répartition Train / Validation / Test")

plt.ylabel("")

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "dataset_split.png",

    dpi=150
)

plt.close()


# 5. Position des caméras

plt.figure(figsize=(10, 6))

df["camera_view"].value_counts().plot(

    kind="bar",

    color="purple"
)

plt.title("Distribution des angles de caméra")

plt.xlabel("Vue")
plt.ylabel("Nombre de vidéos")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "camera_views.png",

    dpi=150
)

plt.close()


# 6. Statistiques générales

summary = pd.DataFrame({

    "metric": [

        "total_videos",

        "total_participants",

        "total_exercises",

        "good_videos",

        "bad_videos"
    ],

    "value": [

        len(df),

        df["participant_id"].nunique(),

        df["exercise"].nunique(),

        (df["quality"] == "good").sum(),

        (df["quality"] == "bad").sum()
    ]
})

summary.to_csv(

    RESULTS_DIR / "dataset_summary.csv",

    index=False
)

print(summary)

print("\nGraphiques générés avec succès.")