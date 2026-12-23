from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = BASE_DIR / "results"

df = pd.read_csv(
    RESULTS_DIR / "quality_classification_results.csv"
)

ax = df.set_index("exercise")[
    ["accuracy", "f1_macro"]
].plot(
    kind="bar",
    figsize=(12, 6),
    color=["#2563eb", "#16a34a"]
)

ax.set_title("Performance de la classification de qualité")
ax.set_ylabel("Score")
ax.set_xlabel("Exercice")
ax.set_ylim(0, 1)
ax.legend(["Accuracy", "F1-score macro"])

plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "quality_performance.png",
    dpi=200
)

plt.show()