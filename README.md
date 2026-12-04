# Customer Segmentation: KMeans vs DBSCAN

Unsupervised customer segmentation on income, spending score and age, comparing **KMeans** and **DBSCAN**. The experiments show the data holds **five** well-separated segments, even though the task brief suggested four.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Farouk41/Customer_Segmentation_Project/blob/main/Customer_Segmentation_Solution.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Type](https://img.shields.io/badge/ML-Unsupervised-blueviolet)

---

## Overview

Given 40 customers described by three numeric features, the goal is to discover natural customer groups **without any labels**, choose the number of clusters from evidence rather than assumption, and compare a centroid-based method (KMeans) with a density-based one (DBSCAN).

## Dataset

`Customer Segmentation Dataset.csv`: 40 customers, no missing values, no duplicates.

| Feature | Description |
|---|---|
| `Annual Income (k$)` | Annual income in thousands of dollars |
| `Spending Score (1-100)` | Spending score |
| `Age` | Age in years |

The saved row-index column (`Unnamed: 0`) is dropped because it carries no information.

## Methodology

**Part A: Preparation.** Inspection, missing/duplicate checks, `StandardScaler`, plus a small experiment proving why scaling matters: on *unscaled* data DBSCAN (`eps=0.5` or `1.0`, `min_samples=3`) finds **0 clusters and labels all 40 points as noise**, while on scaled data it finds 5 clusters and 0 noise.

**Part B: KMeans.** K=4 as required, then the **elbow method** (K = 1–10) and the **silhouette score** to pick K from the data. Final model, 2D and 3D visualizations.

**Part C: DBSCAN.** Nine `eps` / `min_samples` experiments, a k-distance plot, and 2D/3D plots for four contrasting parameter sets.

**Part D: Comparison.** Side-by-side metrics (ARI, silhouette) and a criteria table.

## Results

### Choosing K

| K | Inertia | Silhouette |
|---|---|---|
| 3 | 37.20 | 0.524 |
| 4 | 21.01 | 0.622 |
| **5** | **5.29** | **0.753** |
| 6 | 4.14 | 0.702 |

Inertia drops by **74.8%** from K=4 to K=5 and then flattens, and the silhouette peaks at K=5. With K=4, KMeans produces cluster sizes of 16 / 8 / 8 / 8, forcing two natural groups into one. The fifth group only becomes visible when **Age** is added in the 3D view.

### The five segments (K = 5, 8 customers each)

| Segment | Income | Spending | Age | Suggested name |
|---|---|---|---|---|
| A | Low (~22k$) | Low (~16) | Young (~25) | Budget-conscious young customers |
| B | Low (~21k$) | Low (~19) | Older (~50) | Low-income mature customers |
| C | High (~86k$) | Low (~17) | Older (~50) | Wealthy savers (high potential, under-spending) |
| D | High (~84k$) | High (~87) | Young (~26) | Premium young big-spenders (VIP) |
| E | Low (~21k$) | High (~87) | Young (~25) | Enthusiastic young spenders |

### DBSCAN parameter sensitivity (selected runs)

| `eps` | `min_samples` | Clusters | Noise points | Reading |
|---|---|---|---|---|
| 0.3 | 3 | 4 | 18 | Too strict: groups fragment into noise |
| 0.5 | 3 | 5 | 0 | Clean |
| 0.7 | 3 | 5 | 0 | Clean |
| 0.5 | 5 | 5 | 2 | Almost perfect; only edge points lost |
| 0.7 | 8 | 3 | 16 | `min_samples` equals group size, two groups lost |

### KMeans vs DBSCAN

With good parameters, **both algorithms produce identical groupings** (Adjusted Rand Index = **1.0**, silhouette 0.753 for both). The difference lies in how they get there: KMeans needs K up front, while DBSCAN needs `eps`/`min_samples` but discovers the cluster count and flags noise on its own.

## Repository Structure

```
Customer_Segmentation_Project/
├── Customer_Segmentation_Solution.ipynb   # Full solution
├── Customer Segmentation Task.ipynb       # Original task / requirements
├── Customer Segmentation Dataset.csv      # Dataset (40 customers)
└── README.md
```

## Run It

```bash
git clone https://github.com/Farouk41/Customer_Segmentation_Project.git
cd Customer_Segmentation_Project
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Customer_Segmentation_Solution.ipynb
```

## Tech Stack

Python · Pandas · NumPy · Matplotlib · scikit-learn (KMeans, DBSCAN, StandardScaler)

## Author

**Abdulrahman Farouk**, Machine Learning Engineer Trainee (DEPI · Microsoft ML track)
[LinkedIn](https://www.linkedin.com/in/abdulrahman-farouk-9b679a367/) · [Portfolio](https://my-portfolio-nine-blond-28.vercel.app/) · [GitHub](https://github.com/Farouk41)
