
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results"

df = pd.read_csv(
    OUTPUT / "model_comparison.csv"
).set_index("model")

# Chart 1: Retrieval accuracy

metrics = [
    "top1_accuracy",
    "top5_accuracy",
    "top10_accuracy"
]

x = np.arange(3)
width = 0.35

fig, ax = plt.subplots(figsize=(9, 6))

bars1 = ax.bar(
    x - width / 2,
    df.loc["resnet50", metrics],
    width,
    label="ResNet50",
    color="#3975CF"
)

bars2 = ax.bar(
    x + width / 2,
    df.loc["clip", metrics],
    width,
    label="CLIP",
    color="#26976E"
)

ax.bar_label(bars1, fmt="%.1f%%")
ax.bar_label(bars2, fmt="%.1f%%")

ax.set_xticks(x)
ax.set_xticklabels(["Top-1", "Top-5", "Top-10"])
ax.set_ylabel("Retrieval Accuracy (%)")
ax.set_title("Comparison of Retrieval Accuracy")
ax.set_ylim(0, 100)
ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(
    OUTPUT / "accuracy_comparison.png",
    dpi=300
)
plt.close()

# Chart 2: Mean Reciprocal Rank

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(
    ["ResNet50", "CLIP"],
    df.loc[["resnet50", "clip"], "mrr"],
    color=["#3975CF", "#26976E"]
)

ax.bar_label(bars, fmt="%.4f")
ax.set_title("Mean Reciprocal Rank Comparison")
ax.set_ylabel("MRR")
ax.set_ylim(0, 1)

plt.tight_layout()
plt.savefig(
    OUTPUT / "mrr_comparison.png",
    dpi=300
)
plt.close()

# Chart 3: Search time

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(
    ["ResNet50", "CLIP"],
    df.loc[
        ["resnet50", "clip"],
        "average_search_time_ms"
    ],
    color=["#3975CF", "#26976E"]
)

ax.bar_label(bars, fmt="%.2f ms")
ax.set_title("Average Search Time Comparison")
ax.set_ylabel("Search Time (ms)")
ax.set_ylim(
    0,
    df["average_search_time_ms"].max() * 1.25
)

plt.tight_layout()
plt.savefig(
    OUTPUT / "search_time_comparison.png",
    dpi=300
)
plt.close()

print("All three scientific charts generated!")
