# Assignment 6 — k-means with Text Data

**Course:** CSE 416: Introduction to Machine Learning  
**Institution:** University of Washington  
**Language:** Python (Jupyter Notebook)

---

## Overview

Implements the k-means clustering algorithm from scratch and applies it to cluster Wikipedia articles about people. Covers TF-IDF feature extraction, vector normalization for cosine-distance equivalence, k-means++ smart initialization, and qualitative evaluation of cluster coherence across multiple values of k.

### Dataset

`people_wiki.csv` — 5,907 Wikipedia articles about notable individuals. Each article is converted to a TF-IDF vector (112,801 unique words) and L2-normalized so Euclidean distance approximates cosine distance.

### Tasks

1. **Feature extraction** — compute TF-IDF with `TfidfVectorizer` (max_df=0.95); store as a sparse matrix; normalize all vectors to unit length with `sklearn.preprocessing.normalize`.
2. **k-means implementation** — implement the two core steps from scratch:
   - `assign_clusters(data, centroids)` — assigns each point to the nearest centroid via `pairwise_distances` + `argmin`
   - `revise_centroids(data, k, cluster_assignment)` — recomputes each centroid as the mean of its assigned points
3. **Convergence** — implement `compute_heterogeneity` (sum of squared distances to assigned centroid); run until assignments stop changing or `max_iter` reached.
4. **k-means++** — implement `smart_initialize` to spread initial centroids proportional to squared distance from existing centroids; compare heterogeneity distribution vs. random initialization across 7 seeds.
5. **Multiple runs** — implement `kmeans_multiple_runs` to run k-means++ several times and return the result with lowest heterogeneity.
6. **Choosing k** — run for k ∈ {2, 10, 25, 50, 100}; inspect top TF-IDF words per centroid and nearest articles to assess cluster quality; k=10 yields interpretable groupings (baseball players, musicians, politicians, artists, etc.); k=100 over-splits.

### Key Classes / Functions

| Component | Role |
|-----------|------|
| `assign_clusters` | Step 1: nearest-centroid assignment using Euclidean distance |
| `revise_centroids` | Step 2: recompute centroids as cluster means |
| `compute_heterogeneity` | Total within-cluster sum of squared distances |
| `smart_initialize` | k-means++ initialization for lower heterogeneity |
| `kmeans_multiple_runs` | Run k-means from multiple seeds; return best result |

---

## Repository Structure

```
(6) k-means with Text Data/
├── README.md       ← you are here
└── src/            ← private submodule (notebook + dataset)
```

> **Academic integrity:** Source code is kept private to protect UW CSE 416 course materials. Contact me directly for access.
