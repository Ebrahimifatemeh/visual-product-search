
import time
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

from src.search import search_products

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data" / "dataset.csv",
    dtype={"product_id": str}
)

references = df[df["split"] == "reference"]
tests = df[df["split"] == "test"]

# Basic dataset validation
assert len(references) == 500
assert len(tests) == 100
assert references["product_id"].is_unique
assert set(tests["product_id"]).issubset(
    set(references["product_id"])
)
assert df["image_id"].is_unique

for path in df["path"]:
    assert (ROOT / path).is_file()

print("Basic dataset validation passed!")

all_results = []
summary = []

for model in ["resnet50", "clip"]:

    print(f"\nEvaluating {model}...")

    ranks = []
    times = []

    # Warm up model before measuring time
    with Image.open(ROOT / tests.iloc[0]["path"]) as image:
        search_products(image, model, top_k=500)

    for i, (_, row) in enumerate(tests.iterrows()):

        with Image.open(ROOT / row["path"]) as image:

            start = time.perf_counter()

            results = search_products(
                image,
                model,
                top_k=500
            )

            elapsed = time.perf_counter() - start

        matches = np.flatnonzero(
            results["product_id"].astype(str).values
            == str(row["product_id"])
        )

        rank = int(matches[0] + 1) if len(matches) else 0

        ranks.append(rank)
        times.append(elapsed)

        all_results.append({
            "model": model,
            "product_id": row["product_id"],
            "category": row["category"],
            "rank": rank,
            "search_time_seconds": elapsed
        })

        if (i + 1) % 10 == 0:
            print(f"Evaluated {i + 1}/{len(tests)}")

    ranks = np.array(ranks)

    metrics = {
        "model": model,
        "top1_accuracy": np.mean(ranks == 1) * 100,
        "top5_accuracy": np.mean(
            (ranks > 0) & (ranks <= 5)
        ) * 100,
        "top10_accuracy": np.mean(
            (ranks > 0) & (ranks <= 10)
        ) * 100,
        "mrr": np.mean([
            1 / r if r > 0 else 0 for r in ranks
        ]),
        "average_search_time_ms": np.mean(times) * 1000
    }

    summary.append(metrics)

output = ROOT / "results"
output.mkdir(exist_ok=True)

pd.DataFrame(all_results).to_csv(
    output / "detailed_results.csv",
    index=False
)

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    output / "model_comparison.csv",
    index=False
)

print("\nFINAL EVALUATION RESULTS")
print(summary_df.round(4).to_string(index=False))
print("\nResults saved successfully!")