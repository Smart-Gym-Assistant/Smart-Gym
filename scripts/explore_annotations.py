import pandas as pd

from config.settings import METADATA_DIR


df = pd.read_csv(
    METADATA_DIR / "inventory.csv"
)

print("=" * 50)
print("SMART GYM ASSISTANT - EXPLORATION")
print("=" * 50)

print("\nDimensions du dataset :")
print(df.shape)

print("\nLes 5 premières lignes :")
print(df.head())

print("\nInformations générales :")
df.info()

print("\nValeurs manquantes :")
print(df.isnull().sum())

print("\nNombre de doublons :")
print(df.duplicated().sum())

print("\nExercices disponibles :")
print(df["exercise_raw"].unique())

print("\nQualité des mouvements :")
print(df["quality_raw"].unique())

print("\nNombre de participants :")
print(df["participant_id"].nunique())

print("\nAngles de caméra :")
print(df["camera_view"].value_counts())

print("\nNombre de vidéos par exercice :")
print(df["exercise_raw"].value_counts())

print("\nRépartition exercice et qualité :")

print(
    pd.crosstab(
        df["exercise_raw"],
        df["quality_raw"]
    )
)