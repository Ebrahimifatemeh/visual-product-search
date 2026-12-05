
import pandas as pd
import imagehash

from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

THRESHOLD = 5

df = pd.read_csv(
    ROOT / "data" / "dataset.csv",
    dtype={"product_id": str, "image_id": str}
)

references = df[df["split"] == "reference"]
tests = df[df["split"] == "test"]

print("Starting near-duplicate validation...")
print("Reference images:", len(references))
print("Test images:", len(tests))


def calculate_hash(row):

    with Image.open(ROOT / row["path"]) as image:
        return imagehash.phash(
            image.convert("RGB"),
            hash_size=8
        )


print("\nCalculating reference image hashes...")

reference_hashes = [
    (row, calculate_hash(row))
    for _, row in references.iterrows()
]

print("Calculating test image hashes...")

test_hashes = [
    (row, calculate_hash(row))
    for _, row in tests.iterrows()
]

matches = []

print("\nComparing reference and test images...")

for test_row, test_hash in test_hashes:

    for ref_row, ref_hash in reference_hashes:

        distance = test_hash - ref_hash

        if distance <= THRESHOLD:

            matches.append({
                "test_product_id": test_row["product_id"],
                "reference_product_id": ref_row["product_id"],
                "category": test_row["category"],
                "test_path": test_row["path"],
                "reference_path": ref_row["path"],
                "hash_distance": distance,
                "same_product": (
                    test_row["product_id"]
                    == ref_row["product_id"]
                )
            })

columns = [
    "test_product_id",
    "reference_product_id",
    "category",
    "test_path",
    "reference_path",
    "hash_distance",
    "same_product"
]

report = pd.DataFrame(matches, columns=columns)

RESULTS.mkdir(exist_ok=True)

report.to_csv(
    RESULTS / "near_duplicate_report.csv",
    index=False
)

same_product = report[
    report["same_product"] == True
]

different_product = report[
    report["same_product"] == False
]

print("\n" + "=" * 45)
print("NEAR-DUPLICATE VALIDATION RESULTS")
print("=" * 45)

print(
    "Total image comparisons:",
    len(references) * len(tests)
)

print("Hash distance threshold:", THRESHOLD)
print("Potential near-duplicate pairs:", len(report))
print("Same-product pairs:", len(same_product))
print("Different-product pairs:", len(different_product))

if len(report) > 0:
    print("\nPotential matches require visual inspection.")
else:
    print("\nNo potential near-duplicates detected.")

print("\nReport saved successfully!")
