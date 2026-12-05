
import time
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image
from src.search import search_products

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

REPETITIONS = 5

dataset = pd.read_csv(
    ROOT / "data" / "dataset.csv"
)

tests = dataset[
    dataset["split"] == "test"
].reset_index(drop=True)

records = []

print("Starting repeated performance benchmark...")
print("Test images:", len(tests))
print("Repetitions:", REPETITIONS)

# Load query images before timing

images = []

for _, row in tests.iterrows():
    with Image.open(ROOT / row["path"]) as image:
        images.append(image.convert("RGB"))

# Warm up both models

for model in ["resnet50", "clip"]:

    print(f"Warming up {model}...")

    for image in images[:5]:
        search_products(image, model, top_k=10)

# Run repeated experiments

for repetition in range(REPETITIONS):

    print(
        f"\nExperiment {repetition + 1}"
        f"/{REPETITIONS}"
    )

    models = ["resnet50", "clip"]

    # Alternate model order to reduce order bias

    if repetition % 2 == 1:
        models.reverse()

    for model in models:

        times = []

        for image in images:

            start = time.perf_counter()

            search_products(
                image,
                model,
                top_k=10
            )

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            times.append(elapsed)

        records.append({
            "model": model,
            "experiment": repetition + 1,
            "queries": len(images),
            "mean_ms": np.mean(times),
            "median_ms": np.median(times),
            "std_ms": np.std(times),
            "p95_ms": np.percentile(times, 95),
            "min_ms": np.min(times),
            "max_ms": np.max(times)
        })

        print(
            f"{model}: "
            f"{np.mean(times):.3f} ms"
        )

# Save experiment results

df = pd.DataFrame(records)

RESULTS.mkdir(exist_ok=True)

df.to_csv(
    RESULTS / "benchmark_results.csv",
    index=False
)

summary = df.groupby("model").agg(
    average_time_ms=("mean_ms", "mean"),
    median_time_ms=("median_ms", "mean"),
    run_mean_std_ms=("mean_ms", "std"),
    average_p95_ms=("p95_ms", "mean")
).reset_index()

summary.to_csv(
    RESULTS / "benchmark_summary.csv",
    index=False
)

print("\nFINAL BENCHMARK RESULTS")
print(summary.round(4).to_string(index=False))

print("\nBenchmark completed successfully!")
