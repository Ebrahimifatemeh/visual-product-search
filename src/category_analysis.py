
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

df = pd.read_csv(RESULTS / "detailed_results.csv")

# Calculate retrieval metrics

df["recall1"] = (df["rank"] == 1).astype(int)

df["recall5"] = (
    (df["rank"] > 0) &
    (df["rank"] <= 5)
).astype(int)

df["recall10"] = (
    (df["rank"] > 0) &
    (df["rank"] <= 10)
).astype(int)

df["reciprocal_rank"] = df["rank"].apply(
    lambda rank: 1 / rank if rank > 0 else 0
)

# Group results by category and model

summary = df.groupby(
    ["category", "model"]
).agg(
    queries=("rank", "size"),
    recall_at_1=("recall1", "mean"),
    recall_at_5=("recall5", "mean"),
    recall_at_10=("recall10", "mean"),
    mrr=("reciprocal_rank", "mean"),
    average_time=("search_time_seconds", "mean")
).reset_index()

# Convert recall to percentages

for column in [
    "recall_at_1",
    "recall_at_5",
    "recall_at_10"
]:
    summary[column] *= 100

summary["average_time_ms"] = (
    summary.pop("average_time") * 1000
)

summary["model"] = summary["model"].replace({
    "resnet50": "ResNet50",
    "clip": "CLIP"
})

# Save category-specific results

summary.to_csv(
    RESULTS / "category_comparison.csv",
    index=False
)

print("\nCATEGORY-SPECIFIC EVALUATION")
print(summary.round(4).to_string(index=False))

# Generate comparison graphs

metrics = {
    "recall_at_1": "Recall@1",
    "recall_at_5": "Recall@5",
    "recall_at_10": "Recall@10"
}

for metric, title in metrics.items():

    chart_data = summary.pivot(
        index="category",
        columns="model",
        values=metric
    )

    ax = chart_data.plot(
        kind="bar",
        figsize=(12, 6)
    )

    ax.set_title(
        f"{title} Comparison by Product Category"
    )

    ax.set_ylabel("Retrieval Recall (%)")
    ax.set_xlabel("Product Category")
    ax.set_ylim(0, 110)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.2)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.1f%%"
        )

    plt.tight_layout()

    plt.savefig(
        RESULTS / f"category_{metric}.png",
        dpi=300
    )

    plt.close()

print("\nCategory analysis completed!")
print("Results and graphs saved successfully!")
