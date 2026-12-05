
# Visual Product Search

## Comparative Evaluation of Image Embedding Models

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-AI-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red)
![Status](https://img.shields.io/badge/Status-Research_Prototype-green)

## Author

Fatemeh Ebrahimi

American University of Central Asia (AUCA)  
Software Engineering Department  
Senior Research Project

## 1. Project Overview

This project investigates the effectiveness of two
pretrained image embedding models for instance-level
visual product retrieval:

- ResNet50
- CLIP ViT-B/32

The application enables users to upload product images
and retrieve visually similar products using cosine
similarity.

An interactive research dashboard presents experimental
results, scientific visualizations, dataset validation,
performance benchmarks and statistical analysis.

## 2. Research Question

How do ResNet50 and CLIP differ in retrieval performance
and computational efficiency when evaluated under
identical experimental conditions?

## 3. Technologies

- Python 3.12
- PyTorch
- Torchvision
- Hugging Face Transformers
- Streamlit
- NumPy
- Pandas
- Matplotlib
- SciPy
- Pillow
- ImageHash
- Apple Metal Performance Shaders (MPS)

## 4. Dataset

The project uses a selected subset of the Amazon
Berkeley Objects (ABO) dataset.

| Dataset Component | Number |
|---|---:|
| Original extracted images | 398,210 |
| Experimental images | 600 |
| Reference images | 500 |
| Test queries | 100 |
| Product categories | 5 |

### Product Categories

- Cellular phone cases
- Grocery
- Home
- Home, bed and bath
- Shoes

Each category contains 100 reference images
and 20 test queries.

Dataset source:

https://amazon-berkeley-objects.s3.amazonaws.com/index.html

## 5. Research Methodology

The experimental methodology is informed by
Govindappa (2026) and Hingu (2022).

Both models are evaluated using:

- Pretrained model weights
- Identical reference and query sets
- Native image preprocessing
- L2-normalized image embeddings
- Cosine similarity
- Exact similarity search
- No additional fine-tuning

## 6. Experimental Results

| Metric | ResNet50 | CLIP |
|---|---:|---:|
| Recall@1 | 35% | 44% |
| Recall@5 | 48% | 53% |
| Recall@10 | 53% | 62% |
| MRR | 0.4127 | 0.4964 |
| Benchmark latency | 10.2817 ms | 8.7558 ms |
| Embedding dimensions | 2048 | 512 |

### Retrieval Accuracy

![Accuracy Comparison](results/accuracy_comparison.png)

### Mean Reciprocal Rank

![MRR Comparison](results/mrr_comparison.png)

### Initial Search Time Comparison

![Search Time](results/search_time_comparison.png)

## 7. Category-Specific Results

| Category | ResNet50 Recall@1 | CLIP Recall@1 |
|---|---:|---:|
| Cellular phone cases | 60% | 60% |
| Grocery | 50% | 50% |
| Home | 35% | 30% |
| Home, bed and bath | 0% | 15% |
| Shoes | 30% | 65% |

![Category Performance](results/category_recall_at_1.png)

## 8. Dataset Validation

The experimental dataset passed all seven
basic validation checks.

- Missing images: 0
- Corrupted images: 0
- Identical image content: 0
- Cross-split duplicate hashes: 0
- Unmatched test products: 0
- Repeated reference product IDs: 0
- Repeated image IDs: 0

Perceptual hashing was applied to 50,000
query-reference image pairs.

No potential near-duplicates were detected using
a 64-bit perceptual hash and a Hamming distance
threshold of 5.

This screening cannot guarantee the absence
of all near-duplicate images.

## 9. Performance Benchmark

Five repeated experiments were conducted using
100 test queries per model.

Total timed searches: 1,000.

| Metric | ResNet50 | CLIP |
|---|---:|---:|
| Mean latency | 10.2817 ms | 8.7558 ms |
| Average run median | 10.2374 ms | 8.4615 ms |
| Run mean standard deviation | 0.0623 ms | 0.2337 ms |
| Average P95 latency | 11.1243 ms | 9.6643 ms |

The measurements include query embedding generation,
index loading and similarity retrieval.

## 10. Statistical Analysis

McNemar's exact test was used to compare paired
retrieval outcomes.

Bonferroni correction was applied across three tests.

| Metric | P-value | Adjusted P-value |
|---|---:|---:|
| Recall@1 | 0.0636 | 0.1907 |
| Recall@5 | 0.3833 | 1.0000 |
| Recall@10 | 0.0931 | 0.2794 |

No statistically significant differences were
identified at the 0.05 significance level.

## 11. Installation

Clone the repository:

    git clone https://github.com/Ebrahimifatemeh/visual-product-search.git

    cd visual-product-search

Create a Python virtual environment:

    python3.12 -m venv .venv312

Activate the environment on macOS:

    source .venv312/bin/activate

Install dependencies:

    python -m pip install -r requirements.txt

## 12. Dataset Preparation

The raw dataset and generated image embeddings
are excluded from the GitHub repository.

Download the following archives from the
official ABO dataset website:

- abo-listings.tar
- abo-images-small.tar
- LICENSE-CC-BY-4.0.txt

Place them inside data/raw/.

Extract the archives:

    tar -xf data/raw/abo-listings.tar -C data/raw
    tar -xf data/raw/abo-images-small.tar -C data/raw

Prepare the experimental subset:

    python -m src.prepare_dataset

Compare the generated dataset manifest with the
original experimental manifest before evaluation.

## 13. Running the Experiments

Build the image embedding indexes:

    python -m src.search

Validate the dataset:

    python -m src.validate_dataset

Perform near-duplicate screening:

    python -m src.near_duplicate_check

Evaluate both models:

    python -m src.evaluation

Generate scientific graphs:

    python -m src.visualize_results

Run category analysis:

    python -m src.category_analysis

Run repeated performance benchmarking:

    python -m src.benchmark

Run statistical analysis:

    python -m src.statistical_analysis

## 14. Running the Application

    python -m streamlit run app.py

Open the application in your browser:

http://localhost:8501

The application contains:

- Visual Product Search
- Research and Evaluation Dashboard

## 15. Research Conclusion

CLIP demonstrated higher observed retrieval
performance and lower average search latency
than ResNet50 on the selected experimental dataset.

However, the differences in retrieval success
were not statistically significant after
Bonferroni correction.

Further research with larger datasets is required
to establish the generalizability of these findings.

## 16. Limitations

- Limited experimental dataset size
- Only two pretrained models evaluated
- No additional fine-tuning
- Catalog images rather than customer photographs
- Hardware-dependent search latency
- Potential limitations of perceptual hashing

## 17. Future Work

- Expand the experimental dataset
- Evaluate additional embedding models
- Analyze unsuccessful retrieval cases
- Evaluate real-world customer photographs
- Explore approximate nearest-neighbor search
- Investigate model fine-tuning

## 18. Academic References

1. Govindappa, K. S. (2026).
   Visual Product Search Benchmark.
   arXiv preprint, arXiv:2603.17186.
   https://arxiv.org/abs/2603.17186

2. Hingu, D. D. (2022).
   Image Based Search of Products on Marketplace
   using Real-World Images.
   Master's thesis, National College of Ireland.
   https://norma.ncirl.ie/6134/

3. He, K., Zhang, X., Ren, S., and Sun, J. (2016).
   Deep Residual Learning for Image Recognition.
   CVPR.
   https://arxiv.org/abs/1512.03385

4. Radford, A., et al. (2021).
   Learning Transferable Visual Models from
   Natural Language Supervision.
   ICML.
   https://proceedings.mlr.press/v139/radford21a.html

5. Collins, J., et al. (2022).
   ABO: Dataset and Benchmarks for Real-World
   3D Object Understanding.
   CVPR.
   https://doi.org/10.1109/CVPR52688.2022.02045

6. McNemar, Q. (1947).
   Note on the Sampling Error of the Difference
   Between Correlated Proportions or Percentages.
   Psychometrika, 12, 153-157.
   https://doi.org/10.1007/BF02295996

## 19. Dataset Attribution

The Amazon Berkeley Objects dataset is licensed
under Creative Commons Attribution 4.0 International.

The original dataset has been filtered and organized
into a smaller experimental subset for this project.

https://creativecommons.org/licenses/by/4.0/

## Acknowledgements

American University of Central Asia  
Software Engineering Department
