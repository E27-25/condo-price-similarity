# 🏢 Thai Condo Price & Similarity Analysis

> A comparative study of **deep learning** vs **traditional ML** approaches for Thai condominium price prediction and property similarity matching.

[![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch)](https://pytorch.org)
[![CatBoost](https://img.shields.io/badge/CatBoost-latest-yellow)](https://catboost.ai)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📌 Problem Statement

Given a Thai condominium listing, find the **top-5 most similar properties** in the database and use their prices to validate/estimate the target property's price — useful for automated valuation models (AVM) in real estate fintech.

---

## 🗂️ Repository Structure

```
condo-price-similarity/
├── deep-learning/          # Neural network approach (PyTorch Lightning)
│   ├── train.py            # Multi-modal NN training (MSE loss only)
│   ├── train_contrastive.py# Training with contrastive hard-mining loss
│   ├── eval.py             # Embedding-based similarity evaluation
│   ├── data_processing.ipynb
│   └── requirements.txt
│
├── traditional-ml/         # Classical ML approach (CatBoost)
│   ├── condo_similarity.py # Similarity analyzer + evaluator
│   └── requirements.txt
│
└── data/                   # Place your data files here
    └── .gitkeep
```

---

## 🏗️ Approaches

### Approach 1 — Deep Learning

```
Input Features
    │
    ├── Numeric (15)      → Linear layer
    ├── Categorical (8)   → Learned Embeddings
    ├── Binary (16–25)    → Direct
    ├── Shape (6)         → Direct
    └── Text (2)          → Embedding → Bidirectional GRU
                                             │
                              ┌──────────────┘
                              ▼
                    Dense 512 → 256 → 128
                    (BatchNorm + Dropout 0.3)
                              │
                      Price Prediction (log)
```

**Two training variants:**

| File | Loss | Notes |
|------|------|-------|
| `train.py` | MSE only | Fast baseline |
| `train_contrastive.py` | MSE + Contrastive | Pre-computes K=10 geographic neighbors; pushes similar condos closer in embedding space |

**Similarity at inference (`eval.py`):**
1. Extract 128-dim embeddings for all condos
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
    ├── Location   35%  (geodesic + zone flags)
    ├── Building   15%  (shape, rise, type, scale)
    └── Facilities 10%  (pool, gym, club, etc.)
```

Weights are **learned from Spearman correlation** between each feature group and price ranking, then floor-adjusted (price ≥ 35%, location ≥ 30%).

Evaluation uses **Precision@K**, **Recall@K**, **NDCG@K** against a ground-truth ranking based on price + location similarity.

---

## 📊 Feature Reference

| Group | Features | Count |
|-------|----------|-------|
| Numeric | Area, floor, common fee, road width, lat/lon, CBD distance, occupancy rate | 15 |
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

# Train (MSE only)
python train.py

# Train with contrastive loss (slower — pre-computes all neighbor pairs)
python train_contrastive.py

# Evaluate a trained checkpoint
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

Your CSV/Parquet should contain these key columns:

```
hs_nm            - Property name (unique identifier)
cnd_prc_sqrm     - Price per sqm (target)
price_log        - Log-transformed price (for DL training)
ltt, lgt         - Latitude, longitude
cnd_area_sqrm    - Unit area in sqm
dvlpr_nm         - Developer name
prov             - Province
fcs_pool_f       - Has pool (Y/N or 0/1)
... (see code for full column list)
```

---

## 📈 Current Results

| Metric | Deep Learning | Traditional ML |
|--------|--------------|----------------|
| Evaluated | 4,114 condos | — |
| Pass rate | 34.03% | — |
| Mean error | 57.92% | — |
| Mean max error | 1,497.50% | — |

> Results reflect a POC stage. The high error rate is primarily driven by data sparsity in some geographic areas and the difficulty of the 5-neighbor constraint. See [Next Steps](#-next-steps) for planned improvements.

---

## 🔭 Next Steps

- [ ] Replace Bi-GRU with a Thai-aware transformer (e.g., WangchanBERTa)
- [ ] Add cross-modal attention between location and price streams
- [ ] Feature importance analysis to identify weakest signals
- [ ] Integrate real-time market trend data
- [ ] GPU-accelerated neighbor search (FAISS)
- [ ] Hyperparameter tuning with Optuna

---

## 📦 Dependencies

See `deep-learning/requirements.txt` and `traditional-ml/requirements.txt`.

Key packages: `torch`, `pytorch-lightning`, `catboost`, `scikit-learn`, `geopy`, `pandas`, `seaborn`

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/my-improvement`)
3. Commit your changes
4. Open a pull request

---

*Built as a POC for automated valuation in the Thai condominium market.*
