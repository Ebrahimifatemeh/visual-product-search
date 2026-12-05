
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def build_index(model_name):

    if model_name == "resnet50":
        from src.resnet_model import get_embedding

    elif model_name == "clip":
        from src.clip_model import get_embedding

    else:
        raise ValueError("Unknown model")

    df = pd.read_csv(ROOT / "data" / "dataset.csv")

    references = df[
        df["split"] == "reference"
    ].reset_index(drop=True)

    embeddings = []

    print(f"Building {model_name} index...")

    for i, row in references.iterrows():

        with Image.open(ROOT / row["path"]) as image:
            embedding = get_embedding(image)

        embeddings.append(embedding)

        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(references)}")

    embeddings = np.stack(embeddings)

    output = ROOT / "models"
    output.mkdir(exist_ok=True)

    np.save(
        output / f"{model_name}_embeddings.npy",
        embeddings
    )

    references.to_csv(
        output / f"{model_name}_index.csv",
        index=False
    )

    print(f"{model_name} index completed!")
    print("Embedding matrix:", embeddings.shape)


def search_products(image, model_name, top_k=5):

    if model_name == "resnet50":
        from src.resnet_model import get_embedding

    elif model_name == "clip":
        from src.clip_model import get_embedding

    else:
        raise ValueError("Unknown model")

    embeddings = np.load(
        ROOT / "models" /
        f"{model_name}_embeddings.npy"
    )

    references = pd.read_csv(
        ROOT / "models" /
        f"{model_name}_index.csv"
    )

    query = get_embedding(image)

    scores = embeddings @ query

    indices = np.argsort(-scores)[:top_k]

    results = references.iloc[indices].copy()
    results["similarity"] = scores[indices]

    return results.reset_index(drop=True)


if __name__ == "__main__":
    build_index("resnet50")
    build_index("clip")
