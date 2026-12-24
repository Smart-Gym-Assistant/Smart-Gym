from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = BASE_DIR / "results"


# Graphique 1 : modeles de classification

metrics = pd.read_csv(
    RESULTS_DIR / "final_model_metrics.csv"
)

ax = metrics.set_index("model")[
    ["accuracy", "f1_macro"]
].plot(
    kind="bar",
    figsize=(10, 6),
    color=["#2563EB", "#10B981"]
)

ax.set_title("Performances finales des modèles")
ax.set_ylabel("Score")
ax.set_xlabel("")
ax.set_ylim(0, 1)

plt.xticks(rotation=0)

plt.legend(["Accuracy", "F1-score macro"])

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "final_model_performance.png",
    dpi=200
)

plt.close()


# Graphique 2 : comparaison des repetitions

reps = pd.read_csv(
    RESULTS_DIR / "final_repetition_predictions.csv"
)

reps["video"] = [
    f"V{i + 1}" for i in range(len(reps))
]

ax = reps.set_index("video")[
    [
        "expected_repetitions",
        "predicted_repetitions"
    ]
].plot(
    kind="bar",
    figsize=(12, 6),
    color=["#2563EB", "#F59E0B"]
)

ax.set_title(
    "Comparaison des répétitions attendues et détectées"
)

ax.set_ylabel("Nombre de répétitions")
ax.set_xlabel("Vidéo")

plt.legend([
    "Attendu",
    "Détecté"
])

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "final_repetition_comparison.png",
    dpi=200
)

plt.close()

print("Graphiques générés avec succès.")