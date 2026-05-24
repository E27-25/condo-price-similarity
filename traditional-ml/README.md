# Traditional ML — Condo Similarity Analyzer

CatBoost-based price prediction combined with a handcrafted multi-component similarity score.

## How It Works

```
CatBoost (price prediction)
         │
         └── predicted_price per condo
                    │
         Similarity Score = weighted sum
              Price      40%
              Location   35%
              Building   15%
              Facilities 10%
```

Weights are computed from Spearman rank correlation of each feature group against actual price ranking, with enforced minimums (price ≥ 35%, location ≥ 30%).

## Usage

```bash
pip install -r requirements.txt

# Expects: ./data/new_data.csv
python condo_similarity.py
```

## Evaluation Metrics

The `TopKSimilarityEvaluator` compares the model's Top-5 recommendations against a ground-truth ranking (60% price + 40% location) and reports:

- **Precision@5** — fraction of model's top-5 that appear in ground truth top-5
- **Recall@5** — fraction of ground truth top-5 captured by the model
- **NDCG@5** — ranking quality score

Outputs: `all_condos_evaluation.txt`, `significant_price_diff.txt`, `false_positives.csv`, `confusion_matrix.png`
