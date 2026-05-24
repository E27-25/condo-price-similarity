# 🏢 Thai Condo Price & Similarity Analysis

> **Internship Project** — Data Science Intern (Apprentice Program) at **KBTG (K-LAB)** · July – December 2024

Engineered a **"Condo Similarity Suggestion"** engine using Geospatial Data and Deep Learning to enhance property valuation accuracy in the Thai real estate market.

[![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch)](https://pytorch.org)
[![CatBoost](https://img.shields.io/badge/CatBoost-latest-yellow)](https://catboost.ai)
[![Lightning](https://img.shields.io/badge/Lightning-2.0+-792EE5?logo=lightning)](https://lightning.ai)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🏦 Background

During my internship at **KBTG K-LAB** (the innovation and technology lab of Kasikorn Bank), I was tasked with building a real estate intelligence system for the Thai condominium market. The goal was to automatically identify comparable properties ("comps") to improve automated valuation model (AVM) accuracy — a core challenge in real estate fintech.

I explored and compared two approaches:
1. **Deep Learning** — a multi-modal neural network that learns property embeddings
2. **Traditional ML** — a CatBoost price model combined with handcrafted similarity scoring

---

## 📌 Problem Statement

Given a Thai condominium listing, find the **top-5 most similar properties** in the database and use their prices to validate or estimate the target property's value.

**Pass criteria:** The similarity-weighted average price of the 5 recommended condos must be within **±20%** of the actual listing price.

---

## 🗂️ Repository Structure

```
condo-price-similarity/
├── deep-learning/              # Neural network approach (PyTorch Lightning)
│   ├── train.py                # Multi-modal NN training (MSE loss)
│   ├── train_contrastive.py    # Training with contrastive hard-mining loss
│   ├── eval.py                 # Embedding-based similarity evaluation
│   ├── data_processing.ipynb   # EDA and feature engineering
│   └── requirements.txt
│
├── traditional-ml/             # Classical ML approach (CatBoost)
│   ├── condo_similarity.py     # Similarity analyzer + Top-K evaluator
│   └── requirements.txt
│
└── data/                       # Place your data files here
    └── .gitkeep
```

---

## 🏗️ Approaches

### Approach 1 — Deep Learning

```
Input Features
    │
    ├── Numeric (15)      ──→ Linear layer
    ├── Categorical (8)   ──→ Learned Embeddings
    ├── Binary (16–25)    ──→ Direct
    ├── Shape (6)         ──→ Direct
    └── Text (2)          ──→ Embedding → Bidirectional GRU
                                              │
                               ┌──────────────┘
                               ▼
                     Dense 512 → 256 → 128
                     (BatchNorm + Dropout 0.3)
                               │
                       Price Prediction (log-scale)
```

**Two training variants:**

| File | Loss Function | Notes |
|------|--------------|-------|
| `train.py` | MSE only | Fast baseline |
| `train_contrastive.py` | MSE + Contrastive | Pre-computes K=10 geographic neighbors; pulls similar condos closer in embedding space and pushes dissimilar ones apart |

**Similarity at inference (`eval.py`):**
1. Extract 128-dim embeddings for all condos via trained network
2. Filter candidates: geodesic distance ≤ 5 km
3. Rank by cosine similarity ≥ 0.8
4. Compute similarity-weighted average price
5. **Pass** if weighted price is within ±20% of actual

### Approach 2 — Traditional ML

```
CatBoost Regressor → predicted_price per condo
         │
Weighted Similarity Score (0–1)
    ├── Price      40%  (actual + predicted blend)
    ├── Location   35%  (geodesic distance + zone flags)
    ├── Building   15%  (shape, rise type, scale)
    └── Facilities 10%  (pool, gym, club, etc.)
```

Weights are **learned from Spearman rank correlation** between each feature group and price ranking, with enforced minimums (price ≥ 35%, location ≥ 30%).

Evaluation uses **Precision@K**, **Recall@K**, and **NDCG@K** against a price+location ground-truth ranking.

---

## 📊 Feature Reference

| Group | Features | Count |
|-------|----------|-------|
| Numeric | Area, floor number, common fee, road width, lat/lon, CBD distance, occupancy rate | 15 |
| Categorical | Developer, province, district, sub-district, building type, rise code, road surface | 8 |
| Binary | Location flags (CBD, tourist zone, near river/sea/park), facility flags | 16–25 |
| Shape | Building footprint shape (I / L / LI / LL / T / U) | 6 |
| Text | Property name (`hs_nm`), street name (`str_nm`) | 2 |

---

## 🚀 Quick Start

### Deep Learning

```bash
cd deep-learning
pip install -r requirements.txt

# Place train_processed.parquet and validation_processed.parquet in ./data/processed/

# Train (MSE baseline)
python train.py

# Train with contrastive loss
python train_contrastive.py

# Evaluate a saved checkpoint
python eval.py
```

### Traditional ML

```bash
cd traditional-ml
pip install -r requirements.txt

# Place new_data.csv in ./data/
python condo_similarity.py
```

---

## 📁 Data Format

Your CSV/Parquet should include:

```
hs_nm            - Property name (unique identifier)
cnd_prc_sqrm     - Price per sqm (target variable)
price_log        - Log-transformed price (for DL training)
ltt, lgt         - Latitude, longitude
cnd_area_sqrm    - Unit area in sqm
dvlpr_nm         - Developer name
prov             - Province
fcs_pool_f       - Has pool (Y/N or 0/1)
... (see source files for full column list)
```

---

## 📈 Results

| Metric | Value |
|--------|-------|
| Properties evaluated | 4,114 |
| Pass rate (±20% price) | 34.03% |
| Mean error | 57.92% |
| Mean max error | 1,497.50% |

> These results are from a POC stage with a fixed 5-neighbor constraint. The high error rate is driven by geographic data sparsity in some regions. See Next Steps below.

---

## 🔭 Next Steps

- [ ] Replace Bi-GRU text encoder with a Thai-aware transformer (WangchanBERTa)
- [ ] Add cross-modal attention between location and price streams
- [ ] GPU-accelerated ANN search with FAISS for faster neighbor retrieval
- [ ] Integrate real-time market trend data
- [ ] Hyperparameter tuning with Optuna

---

## 📦 Dependencies

Key packages: `torch`, `pytorch-lightning`, `catboost`, `scikit-learn`, `geopy`, `pandas`, `seaborn`

---

## 👤 Author

**Data Science Intern — KBTG K-LAB Apprentice Program**
July 2024 – December 2024

*Built as part of the Real Estate Intelligence initiative at KBTG (Kasikorn Business-Technology Group).*
