
import pandas as pd
from scipy.stats import binomtest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

df = pd.read_csv(
    RESULTS / "detailed_results.csv",
    dtype={"product_id": str}
)

paired = df.pivot(
    index=["product_id", "category"],
    columns="model",
    values="rank"
)

assert paired.notna().all().all()
assert len(paired) == 100

records = []

print("=" * 45)
print("STATISTICAL PERFORMANCE ANALYSIS")
print("=" * 45)

for k in [1, 5, 10]:

    resnet = (
        (paired["resnet50"] > 0) &
        (paired["resnet50"] <= k)
    )

    clip = (
        (paired["clip"] > 0) &
        (paired["clip"] <= k)
    )

    both_correct = int((resnet & clip).sum())

    resnet_only = int(
        (resnet & ~clip).sum()
    )

    clip_only = int(
        (~resnet & clip).sum()
    )

    both_wrong = int(
        (~resnet & ~clip).sum()
    )

    discordant = resnet_only + clip_only

    if discordant > 0:

        p_value = binomtest(
            resnet_only,
            discordant,
            p=0.5
        ).pvalue

    else:
        p_value = 1.0

    records.append({
        "metric": f"Recall@{k}",
        "both_correct": both_correct,
        "resnet50_only_correct": resnet_only,
        "clip_only_correct": clip_only,
        "both_wrong": both_wrong,
        "p_value": p_value
    })

results = pd.DataFrame(records)

# Bonferroni correction for three tests

results["adjusted_p_value"] = (
    results["p_value"] * len(results)
).clip(upper=1.0)

results["statistically_significant"] = (
    results["adjusted_p_value"] < 0.05
)

print("\nMcNemar Exact Test Results\n")

print(
    results.round(4).to_string(index=False)
)

results.to_csv(
    RESULTS / "statistical_comparison.csv",
    index=False
)

print("\nSignificance level: 0.05")
print("Multiple testing: Bonferroni correction")
print("Statistical analysis completed!")
