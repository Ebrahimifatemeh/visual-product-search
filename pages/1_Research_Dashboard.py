
import streamlit as st
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

st.set_page_config(
    page_title="Research Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Research & Evaluation Dashboard")

st.caption(
    "Comparative Evaluation of Image Embedding "
    "Models for Visual Product Search"
)

st.info(
    "American University of Central Asia | "
    "Software Engineering Senior Project"
)

# ==========================================
# 1. RESEARCH OBJECTIVE
# ==========================================

st.header("1. Research Objective")

st.write("""
This study investigates the effectiveness of two pretrained
image embedding models, ResNet50 and CLIP ViT-B/32,
for instance-level visual product retrieval.

The models are compared in terms of retrieval accuracy,
ranking quality, search latency, and embedding dimensions.
""")

st.subheader("Research Question")

st.write("""
How do ResNet50 and CLIP differ in retrieval performance
and computational efficiency when evaluated under
identical experimental conditions?
""")

# ==========================================
# 2. EXPERIMENTAL DATASET
# ==========================================

st.header("2. Experimental Dataset")

dataset = pd.read_csv(ROOT / "data" / "dataset.csv")

references = dataset[dataset["split"] == "reference"]
tests = dataset[dataset["split"] == "test"]

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Images", len(dataset))
c2.metric("Reference Images", len(references))
c3.metric("Test Queries", len(tests))
c4.metric("Categories", dataset["category"].nunique())

st.write("""
The experimental dataset is a selected subset of the
Amazon Berkeley Objects dataset (Collins et al., 2022).

Different images associated with the same product
are used as reference and query images.
""")

st.subheader("Dataset Distribution")

distribution = pd.crosstab(
    dataset["category"],
    dataset["split"]
)

st.dataframe(distribution, width="stretch")

st.bar_chart(distribution)

# ==========================================
# 3. AI MODELS
# ==========================================

st.header("3. Image Embedding Models")

col1, col2 = st.columns(2)

with col1:
    st.subheader("ResNet50")
    st.metric("Embedding Dimensions", "2048")

    st.write("""
    ResNet50 is a convolutional neural network
    based on residual learning.

    The classification layer is removed to extract
    visual feature representations.

    Reference: He et al. (2016).
    """)

with col2:
    st.subheader("CLIP ViT-B/32")
    st.metric("Embedding Dimensions", "512")

    st.write("""
    CLIP is a vision-language model trained
    using image-text pairs.

    Its vision encoder generates image embeddings
    for similarity-based product retrieval.

    Reference: Radford et al. (2021).
    """)

# ==========================================
# 4. RESEARCH METHODOLOGY
# ==========================================

st.header("4. Research Methodology")

st.write("""
The evaluation methodology is informed by
Govindappa (2026), particularly the use of pretrained
embeddings, separate query and gallery images,
L2 normalization, cosine similarity, and consistent
retrieval conditions.

Both models use the same reference dataset and test
queries without additional fine-tuning.
""")

st.subheader("Cosine Similarity")

st.latex(
    r"\mathrm{Similarity}(q,g)="
    r"\frac{q \cdot g}{\|q\|\|g\|}"
)

st.write("""
Where q represents the query image embedding
and g represents the reference image embedding.
""")

st.subheader("Evaluation Metrics")

st.markdown("""
- **Recall@1:** Correct product retrieved at rank 1.
- **Recall@5:** Correct product retrieved within the first 5 results.
- **Recall@10:** Correct product retrieved within the first 10 results.
- **MRR:** Mean Reciprocal Rank of the correct product.
- **Search Time:** Average query processing and retrieval time.
""")

# ==========================================
# 5. EXPERIMENTAL RESULTS
# ==========================================

st.header("5. Experimental Results")

result_file = RESULTS / "model_comparison.csv"

if result_file.exists():

    df = pd.read_csv(result_file)

    df["model"] = df["model"].replace({
        "resnet50": "ResNet50",
        "clip": "CLIP"
    })

    comparison = df.rename(columns={
        "model": "Model",
        "top1_accuracy": "Recall@1 (%)",
        "top5_accuracy": "Recall@5 (%)",
        "top10_accuracy": "Recall@10 (%)",
        "mrr": "MRR",
        "average_search_time_ms": "Search Time (ms)"
    })

    st.dataframe(
        comparison.round(4),
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download Experimental Results",
        data=comparison.to_csv(index=False),
        file_name="model_comparison.csv",
        mime="text/csv"
    )

    # Performance indicators

    scores = df.set_index("model")

    if {"ResNet50", "CLIP"}.issubset(scores.index):

        resnet = scores.loc["ResNet50"]
        clip = scores.loc["CLIP"]

        improvement = (
            clip["top1_accuracy"]
            - resnet["top1_accuracy"]
        )

        time_reduction = (
            1 - clip["average_search_time_ms"]
            / resnet["average_search_time_ms"]
        ) * 100

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "CLIP Recall@1",
            f"{clip['top1_accuracy']:.1f}%",
            f"{improvement:.1f} pp"
        )

        c2.metric(
            "CLIP MRR",
            f"{clip['mrr']:.4f}"
        )

        c3.metric(
            "CLIP Search Time",
            f"{clip['average_search_time_ms']:.2f} ms",
            f"{-time_reduction:.1f}%",
            delta_color="inverse"
        )

    # Scientific graphs

    st.subheader("Retrieval Accuracy Comparison")

    chart = RESULTS / "accuracy_comparison.png"

    if chart.exists():
        st.image(str(chart), width="stretch")

    col1, col2 = st.columns(2)

    with col1:

        chart = RESULTS / "mrr_comparison.png"

        if chart.exists():
            st.image(str(chart), width="stretch")

    with col2:

        chart = RESULTS / "search_time_comparison.png"

        if chart.exists():
            st.image(str(chart), width="stretch")

else:

    st.warning(
        "Evaluation results are not available yet."
    )

# ==========================================
# 6. RESEARCH DISCUSSION
# ==========================================

st.header("6. Research Discussion")

st.write("""
The experimental results provide evidence about the
relative performance of convolutional and vision-language
image representations on the selected product dataset.

Hingu (2022) investigated deep learning approaches
for marketplace image retrieval, including ResNet50.

The present study extends this research direction
by comparing ResNet50 with a CLIP vision encoder.

The study also follows methodological principles
described by Govindappa (2026), while using a different
dataset and computational environment.
""")

# ==========================================
# 7. RESEARCH LIMITATIONS
# ==========================================

st.header("7. Research Limitations")

st.markdown("""
- The experiment uses a limited subset of the ABO dataset.
- Only two pretrained embedding models are evaluated.
- The models are not fine-tuned on product images.
- Performance may vary across product categories.
- Catalog images may differ from real-world user photographs.
- Near-duplicate images require further validation.
- Search latency depends on hardware and software configuration.
""")

st.warning("""
These experimental results are preliminary.
Additional dataset validation and repeated timing
experiments are required before drawing final conclusions.
""")

# ==========================================
# 8. ACADEMIC REFERENCES
# ==========================================

st.header("8. Academic References")

st.markdown("""
### [1] Govindappa, K. S. (2026).

*Visual Product Search Benchmark.*

arXiv preprint, arXiv:2603.17186.

[Read research paper](https://arxiv.org/abs/2603.17186)

---

### [2] Hingu, D. (2022).

*Image Based Search of Products on Marketplace
using Real-World Images.*

MSc Research Project, National College of Ireland.

---

### [3] He, K., Zhang, X., Ren, S., & Sun, J. (2016).

*Deep Residual Learning for Image Recognition.*

Proceedings of the IEEE Conference on Computer
Vision and Pattern Recognition (CVPR).

[Read research paper](https://arxiv.org/abs/1512.03385)

---

### [4] Radford, A., et al. (2021).

*Learning Transferable Visual Models from
Natural Language Supervision.*

International Conference on Machine Learning (ICML).

[Read research paper](https://proceedings.mlr.press/v139/radford21a.html)

---

### [5] Collins, J., et al. (2022).

*ABO: Dataset and Benchmarks for Real-World
3D Object Understanding.*

Conference on Computer Vision and Pattern Recognition
(CVPR).

[Dataset website](https://amazon-berkeley-objects.s3.amazonaws.com/index.html)

---

### Dataset License

Amazon Berkeley Objects Dataset.

Licensed under Creative Commons Attribution 4.0
International (CC BY 4.0).

Images have been selected and organized into
an experimental subset for this research.

[CC BY 4.0 License](https://creativecommons.org/licenses/by/4.0/)
""")

st.divider()

st.caption(
    "Visual Product Search | "
    "AUCA Software Engineering Senior Project"
)

# ==========================================
# 9. CATEGORY-SPECIFIC PERFORMANCE
# ==========================================

st.header("9. Category-Specific Performance")

category_file = RESULTS / "category_comparison.csv"

if category_file.exists():

    category_df = pd.read_csv(category_file)

    metric = st.selectbox(
        "Select Evaluation Metric",
        [
            "recall_at_1",
            "recall_at_5",
            "recall_at_10",
            "mrr",
            "average_time_ms"
        ]
    )

    chart_data = category_df.pivot(
        index="category",
        columns="model",
        values=metric
    )

    st.bar_chart(chart_data)

    st.dataframe(
        category_df.round(4),
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download Category Results",
        data=category_df.to_csv(index=False),
        file_name="category_comparison.csv",
        mime="text/csv"
    )

    st.subheader("Scientific Interpretation")

    st.write("""
    CLIP achieved higher overall retrieval accuracy,
    but its performance varied across product categories.

    The results demonstrate the importance of
    category-specific evaluation when comparing
    pretrained image embedding models.

    Each category contains 20 test queries.
    Therefore, the results should be interpreted
    within the scope of the selected dataset.
    """)

    st.caption(
        "Related research: Govindappa (2026) "
        "and Hingu (2022)."
    )

else:
    st.warning("Category analysis is not available.")

# ==========================================
# 10. DATASET VALIDATION
# ==========================================

st.header("10. Dataset Validation")

validation_file = RESULTS / "dataset_validation.csv"

if validation_file.exists():

    validation = pd.read_csv(validation_file)

    if validation["count"].eq(0).all():
        st.success(
            "All seven basic dataset validation checks passed."
        )
    else:
        st.warning("Some validation checks require attention.")

    st.dataframe(
        validation,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Validation detects identical image content, "
        "but does not exclude all near-duplicate images."
    )


# ==========================================
# 11. REPEATED PERFORMANCE BENCHMARK
# ==========================================

st.header("11. Repeated Performance Benchmark")

benchmark_file = RESULTS / "benchmark_summary.csv"

if benchmark_file.exists():

    benchmark = pd.read_csv(benchmark_file)

    benchmark["model"] = benchmark["model"].replace({
        "resnet50": "ResNet50",
        "clip": "CLIP"
    })

    st.write("""
    Both models were evaluated across five repeated
    experiments using the same 100 test queries.

    A total of 1,000 timed searches were performed
    after model warm-up.
    """)

    st.dataframe(
        benchmark.round(4),
        width="stretch",
        hide_index=True
    )

    st.bar_chart(
        benchmark.set_index("model")[
            ["average_time_ms", "average_p95_ms"]
        ]
    )

    st.caption(
        "Search latency includes query embedding "
        "generation, index loading and retrieval."
    )

    st.download_button(
        "Download Benchmark Results",
        data=benchmark.to_csv(index=False),
        file_name="benchmark_summary.csv",
        mime="text/csv"
    )

# ==========================================
# 12. STATISTICAL ANALYSIS
# ==========================================

st.header("12. Statistical Significance")

stat_file = RESULTS / "statistical_comparison.csv"

if stat_file.exists():

    statistics = pd.read_csv(stat_file)

    st.write("""
    McNemar's exact test was applied to compare
    paired retrieval outcomes for both models.

    Bonferroni correction was used to account
    for the three hypothesis tests.

    Significance level: 0.05.
    """)

    st.dataframe(
        statistics.round(4),
        width="stretch",
        hide_index=True
    )

    st.bar_chart(
        statistics.set_index("metric")[
            ["p_value", "adjusted_p_value"]
        ]
    )

    if (statistics["adjusted_p_value"] >= 0.05).all():

        st.info("""
        No statistically significant differences
        were detected after Bonferroni correction.
        """)

    st.download_button(
        "Download Statistical Results",
        data=statistics.to_csv(index=False),
        file_name="statistical_comparison.csv",
        mime="text/csv"
    )

# ==========================================
# 13. NEAR-DUPLICATE VALIDATION
# ==========================================

st.header("13. Near-Duplicate Validation")

duplicate_file = RESULTS / "near_duplicate_report.csv"

if duplicate_file.exists():

    duplicates = pd.read_csv(duplicate_file)

    c1, c2 = st.columns(2)

    c1.metric("Image Comparisons", "50,000")
    c2.metric("Flagged Image Pairs", len(duplicates))

    if duplicates.empty:

        st.success("""
        No potential near-duplicate pairs were
        detected at the selected threshold.
        """)

    else:

        st.dataframe(duplicates, width="stretch")

    st.caption("""
    Perceptual hashing was performed using 64-bit
    hashes and a Hamming distance threshold of 5.
    This screening cannot exclude every possible
    form of image duplication.
    """)

# ==========================================
# 14. RESEARCH CONCLUSION
# ==========================================

st.header("14. Research Conclusion")

st.write("""
The comparative evaluation demonstrated that CLIP
achieved higher observed retrieval accuracy and
lower average search latency than ResNet50 on
the selected experimental dataset.

However, McNemar's exact test did not identify
statistically significant differences after
Bonferroni correction.

The findings suggest that CLIP is a promising
approach for visual product retrieval, although
additional experiments with larger datasets
are necessary to establish generalizability.

The methodology is informed by Govindappa (2026)
and the marketplace image retrieval research
conducted by Hingu (2022).
""")

st.divider()

st.subheader("Future Work")

st.markdown("""
- Expand the experimental dataset.
- Evaluate additional embedding models.
- Investigate unsuccessful retrieval cases.
- Evaluate real-world customer photographs.
- Explore approximate nearest-neighbor indexing.
- Compare computational and storage requirements.
""")
