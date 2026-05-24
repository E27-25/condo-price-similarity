# Deep Learning — Condo Price & Similarity

Multi-modal neural network (PyTorch Lightning) for Thai condo price prediction and embedding-based similarity search.

## Architecture

```
Numeric (15)  ──── Linear
Categorical(8) ─── Embeddings ─────┐
Binary (16–25) ─── Direct          ├── Cat ── Dense 512 ── 256 ── 128 ── Price
Shape (6)      ─── Direct          │
Text (2)       ─── Emb → BiGRU ───┘
```

## Files

| File | Purpose |
|------|---------|
| `train.py` | Baseline training — MSE loss on log-price |
| `train_contrastive.py` | Extended training — MSE + contrastive hard-mining loss |
| `eval.py` | Load checkpoint → extract embeddings → find top-5 similar condos |
| `data_processing.ipynb` | EDA and feature engineering notebook |

## Usage

```bash
pip install -r requirements.txt

# Expects: ./data/processed/train_processed.parquet
#          ./data/processed/validation_processed.parquet

python train.py               # basic training
python train_contrastive.py   # with contrastive loss (slower setup)
python eval.py                # evaluate saved checkpoint
```

## Key Design Choices

**Text processing:** Two text columns (`hs_nm`, `str_nm`) are independently embedded (50d) then passed through a shared bidirectional 2-layer GRU. The last forward and first backward hidden states are concatenated per column, giving 400d total text features.

**Contrastive loss:** For each training sample, the K=10 geographic nearest neighbors are pre-computed. Pairs within 5 km AND within 20% price difference are treated as positives (maximize cosine similarity); all others are negatives (margin-based penalty of 0.5). Loss weight = 0.1 relative to MSE.

**Similarity at inference:** Embeddings are L2-normalized. A learned linear projection (437→627) aligns the flat feature vector to the model's expected input. Cosine similarity is computed in a batched manner on GPU.
