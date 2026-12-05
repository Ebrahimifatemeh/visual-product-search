
import gzip
import json
import random
import shutil
from pathlib import Path
from collections import defaultdict

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
LISTINGS = RAW / "listings" / "metadata"
IMAGES = RAW / "images" / "small"

PRODUCTS = ROOT / "data" / "products"
TEST = ROOT / "data" / "test"

random.seed(42)

# Experimental settings
NUM_CATEGORIES = 5
PRODUCTS_PER_CATEGORY = 100
TEST_PER_CATEGORY = 20

# Load image metadata
print("Loading image metadata...")

df = pd.read_csv(
    RAW / "images" / "metadata" / "images.csv.gz",
    dtype={"image_id": str}
)

image_paths = dict(zip(df["image_id"], df["path"]))

# Group eligible products by category
categories = defaultdict(list)
seen_products = set()

print("Reading product listings...")

for file in sorted(LISTINGS.glob("*.json.gz")):
    with gzip.open(file, "rt", encoding="utf-8") as f:
        for line in f:
            product = json.loads(line)

            item_id = product.get("item_id")
            types = product.get("product_type") or []
            main_id = product.get("main_image_id")
            other_ids = product.get("other_image_id") or []

            if not item_id or not types or item_id in seen_products:
                continue

            category = types[0].get("value")

            if not category or main_id not in image_paths:
                continue

            main_path = IMAGES / image_paths[main_id]

            if not main_path.is_file():
                continue

            alternatives = [
                image_id for image_id in other_ids
                if image_id in image_paths
                and image_id != main_id
                and image_paths[image_id] != image_paths[main_id]
                and (IMAGES / image_paths[image_id]).is_file()
            ]

            if not alternatives:
                continue

            seen_products.add(item_id)

            categories[category].append({
                "item_id": item_id,
                "main_id": main_id,
                "alternatives": alternatives
            })

# Select five well-represented categories
selected = sorted(
    categories,
    key=lambda c: (-len(categories[c]), c)
)[:NUM_CATEGORIES]

print("Selected categories:", selected)

records = []
used_paths = set()

for category in selected:
    candidates = categories[category].copy()
    random.shuffle(candidates)

    reference_count = 0
    test_count = 0

    for product in candidates:
        if reference_count >= PRODUCTS_PER_CATEGORY:
            break

        item_id = product["item_id"]
        main_id = product["main_id"]
        main_path = image_paths[main_id]

        if main_path in used_paths:
            continue

        alternatives = [
            image_id for image_id in product["alternatives"]
            if image_paths[image_id] not in used_paths
        ]

        if not alternatives:
            continue

        reference_dir = PRODUCTS / category
        test_dir = TEST / category

        reference_dir.mkdir(parents=True, exist_ok=True)
        test_dir.mkdir(parents=True, exist_ok=True)

        destination = reference_dir / f"{item_id}.jpg"

        shutil.copy2(IMAGES / main_path, destination)

        used_paths.add(main_path)
        reference_count += 1

        records.append({
            "product_id": item_id,
            "category": category,
            "image_id": main_id,
            "split": "reference",
            "path": str(destination.relative_to(ROOT))
        })

        if test_count < TEST_PER_CATEGORY:
            test_id = random.choice(alternatives)
            test_path = image_paths[test_id]

            destination = test_dir / f"{item_id}.jpg"

            shutil.copy2(IMAGES / test_path, destination)

            used_paths.add(test_path)
            test_count += 1

            records.append({
                "product_id": item_id,
                "category": category,
                "image_id": test_id,
                "split": "test",
                "path": str(destination.relative_to(ROOT))
            })

    print(
        f"{category}: {reference_count} reference, "
        f"{test_count} test images"
    )

# Save experimental dataset manifest
manifest = pd.DataFrame(records)
manifest.to_csv(ROOT / "data" / "dataset.csv", index=False)

print("\nDataset preparation completed!")
print(manifest["split"].value_counts())
