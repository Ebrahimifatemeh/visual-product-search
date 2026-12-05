
import streamlit as st
import pandas as pd
import time

from PIL import Image
from pathlib import Path
from src.search import search_products

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Visual Product Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# WEBSITE DESIGN
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

.hero {
    background: linear-gradient(
        120deg, #0F172A, #1D4ED8
    );
    padding: 40px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 10px;
}

.hero p {
    color: #DBEAFE;
    font-size: 17px;
}

.product-rank {
    background: #EFF6FF;
    color: #1D4ED8;
    padding: 6px 12px;
    border-radius: 8px;
    font-weight: 600;
    display: inline-block;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Visual Search")

st.sidebar.caption(
    "AI-Powered Product Retrieval"
)

st.sidebar.divider()

st.sidebar.header("Search Settings")

model_choice = st.sidebar.selectbox(
    "Embedding Model",
    ["Compare Both", "ResNet50", "CLIP"]
)

top_k = st.sidebar.slider(
    "Number of Results",
    min_value=1,
    max_value=10,
    value=5
)

st.sidebar.divider()

st.sidebar.header("About the Models")

st.sidebar.markdown("""
**ResNet50**

Convolutional neural network.

2,048-dimensional embeddings.

**CLIP ViT-B/32**

Vision-language model.

512-dimensional embeddings.
""")

st.sidebar.divider()

st.sidebar.caption(
    "American University of Central Asia"
)

st.sidebar.caption(
    "Software Engineering Senior Project"
)

# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>Visual Product Search</h1>
    <p>
        Discover similar products through artificial
        intelligence and image embeddings.
    </p>
    <p>
        Comparative Evaluation of ResNet50 and CLIP
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# DATASET STATISTICS
# ==========================================

dataset = pd.read_csv(
    ROOT / "data" / "dataset.csv"
)

reference_count = (
    dataset["split"] == "reference"
).sum()

test_count = (
    dataset["split"] == "test"
).sum()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Reference Images", int(reference_count))
c2.metric("AI Models", 2)
c3.metric("Product Categories", dataset["category"].nunique())
c4.metric("Test Queries", int(test_count))

st.divider()

# ==========================================
# IMAGE UPLOAD
# ==========================================

st.header("Search by Image")

st.write(
    "Upload a product photograph to discover "
    "visually similar items in our research catalog."
)

uploaded_file = st.file_uploader(
    "Upload Product Image",
    type=["jpg", "jpeg", "png"]
)

# ==========================================
# SEARCH FUNCTION
# ==========================================

def display_results(results, title, elapsed):

    st.subheader(title)

    st.caption(
        f"Search latency: {elapsed:.2f} ms"
    )

    columns = st.columns(min(len(results), 5))

    for i, row in results.iterrows():

        with columns[i % len(columns)]:

            with st.container(border=True):

                st.markdown(
                    f'<span class="product-rank">'
                    f'Rank {i + 1}</span>',
                    unsafe_allow_html=True
                )

                st.image(
                    str(ROOT / row["path"]),
                    width="stretch"
                )

                category = str(
                    row["category"]
                ).replace("_", " ").title()

                st.write(category)

                st.caption(
                    f"Product ID: {row['product_id']}"
                )

                st.metric(
                    "Cosine Similarity",
                    f"{row['similarity']:.3f}"
                )

# ==========================================
# SEARCH RESULTS
# ==========================================

if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.subheader("Query Image")

    st.image(
        image,
        width=250
    )

    search_clicked = st.button(
        "Search Similar Products",
        type="primary",
        width="stretch"
    )

    if search_clicked:

        models = []

        if model_choice in ["Compare Both", "ResNet50"]:
            models.append(("resnet50", "ResNet50"))

        if model_choice in ["Compare Both", "CLIP"]:
            models.append(("clip", "CLIP ViT-B/32"))

        for model_name, title in models:

            with st.spinner(f"Searching with {title}..."):

                start = time.perf_counter()

                results = search_products(
                    image,
                    model_name,
                    top_k
                )

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

            display_results(
                results,
                title,
                elapsed
            )

            st.divider()

        st.caption(
            "Similarity scores represent cosine similarity, "
            "not probabilities or accuracy percentages. "
            "Scores from different models are not directly "
            "comparable as confidence measures."
        )

        st.caption(
            "Search latency may include initial model loading "
            "and is not a controlled benchmark."
        )

else:

    st.info(
        "Upload an image to begin your visual product search."
    )

# ==========================================
# RESEARCH INFORMATION
# ==========================================

st.divider()

st.header("About This Research")

st.write("""
This project investigates the effectiveness of
pretrained image embedding models for instance-level
visual product retrieval.

ResNet50 and CLIP are evaluated using the same
reference images and test queries from the
Amazon Berkeley Objects dataset.
""")

st.write("""
For experimental results, evaluation methodology,
dataset validation, category-specific performance
and academic references, visit the Research Dashboard.
""")

st.page_link(
    "pages/1_Research_Dashboard.py",
    label="Open Research Dashboard",
    icon="📊"
)

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Visual Product Search | "
    "American University of Central Asia | "
    "Software Engineering Senior Project"
)

st.caption(
    "Dataset: Amazon Berkeley Objects — CC BY 4.0"
)
