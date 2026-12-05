
import hashlib
import pandas as pd
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data" / "dataset.csv",
    dtype={"product_id": str, "image_id": str}
)

references = df[df["split"] == "reference"]
tests = df[df["split"] == "test"]

print("=" * 50)
print("DATASET VALIDATION")
print("=" * 50)

print("\nTotal images:", len(df))
print("Reference images:", len(references))
print("Test images:", len(tests))
print("Categories:", df["category"].nunique())

# Check category distribution

print("\nCATEGORY DISTRIBUTION")
print(pd.crosstab(df["category"], df["split"]))

# Check missing and corrupted images

missing = []
corrupted = []
hash_records = []

for _, row in df.iterrows():

    path = ROOT / row["path"]

    if not path.is_file():
        missing.append(row["path"])
        continue

    try:
        with Image.open(path) as image:
            image.load()
            image = image.convert("RGB")

            content = (
                str(image.size).encode()
                + image.tobytes()
            )

            image_hash = hashlib.sha256(
                content
            ).hexdigest()

        hash_records.append({
            "product_id": row["product_id"],
            "path": row["path"],
            "split": row["split"],
            "hash": image_hash
        })

    except Exception:
        corrupted.append(row["path"])

# Check identical decoded images

hash_df = pd.DataFrame(
    hash_records,
    columns=["product_id", "path", "split", "hash"]
)

duplicates = hash_df[
    hash_df.duplicated("hash", keep=False)
]

reference_hashes = set(
    hash_df[hash_df["split"] == "reference"]["hash"]
)

test_hashes = set(
    hash_df[hash_df["split"] == "test"]["hash"]
)

cross_split_duplicates = (
    reference_hashes & test_hashes
)

# Check correct product associations

unmatched = set(tests["product_id"]) - set(
    references["product_id"]
)

repeated_reference_ids = int(
    references["product_id"].duplicated().sum()
)

repeated_image_ids = int(
    df["image_id"].duplicated().sum()
)

print("\nVALIDATION RESULTS")

checks = {
    "Missing images": len(missing),
    "Corrupted images": len(corrupted),
    "Images with duplicate content": len(duplicates),
    "Cross-split duplicate hashes": len(cross_split_duplicates),
    "Unmatched test products": len(unmatched),
    "Repeated reference product IDs": repeated_reference_ids,
    "Repeated image IDs": repeated_image_ids
}

for name, count in checks.items():
    print(f"{name}: {count}")

# Save validation report

output = ROOT / "results"
output.mkdir(exist_ok=True)

report = pd.DataFrame(
    checks.items(),
    columns=["check", "count"]
)

report.to_csv(
    output / "dataset_validation.csv",
    index=False
)

duplicates.to_csv(
    output / "duplicate_images.csv",
    index=False
)

if all(count == 0 for count in checks.values()):
    print("\nBasic dataset validation PASSED!")
else:
    print("\nDataset requires further inspection.")

print("Validation reports saved successfully!")
