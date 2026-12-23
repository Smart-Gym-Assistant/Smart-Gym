import pandas as pd

from config.settings import FEATURES_DIR


train = pd.read_csv(

    FEATURES_DIR / "train_features.csv"
)

validation = pd.read_csv(

    FEATURES_DIR / "validation_features.csv"
)

feature_columns = [

    column

    for column in train.columns

    if column.startswith("f_")
]

print("===== TRAIN =====")

print("Dimensions :", train.shape)

print(train["exercise"].value_counts())

print("\n===== VALIDATION =====")

print("Dimensions :", validation.shape)

print(validation["exercise"].value_counts())

print("\nNombre de features :", len(feature_columns))

print("\nValeurs manquantes :")

print(

    train[feature_columns]

    .isna()

    .sum()

    .sort_values(ascending=False)

    .head(10)
)

print("\nParticipants communs :")

common = set(

    train["participant_id"]

) & set(

    validation["participant_id"]
)

print(common)