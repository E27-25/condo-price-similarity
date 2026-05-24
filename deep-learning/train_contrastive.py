import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from collections import Counter
from geopy.distance import geodesic
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Constants remain the same
NUMERIC_COLS = [
    'cnd_area_sqrm', 'cnd_prc_sqrm', 'cnd_com_fee_amt', 
    'cnd_flr_no', 'cnd_nbr_bld', 'cnd_nbr_flr',
    'nbr_unit', 'road_wdth', 'road_dstn',
    'prj_land_area_rai', 'prj_land_area_ngan', 'prj_land_area_wa',
    'prj_ocpy_rate', 'ltt', 'lgt', 'cbd_distance'
]

CATEGORICAL_COLS = [
    'dvlpr_nm', 'cnd_tp', 'cnd_bld_tp_cd', 'cnd_rise_cd',
    'road_srfc_cd', 'subdstc', 'dstc', 'prov'
]

TEXT_COLS = ['hs_nm', 'str_nm']

BINARY_COLS = [
    'lo_park_f', 'lo_in_lda_f', 'lo_club_f', 'lo_river_f', 
    'lo_sea_f', 'lo_mntn_f', 'lo_crmty_f', 'lo_neg_fctr_f',
    'in_cbd_f', 'in_bmr_f', 'in_turst_zn_f', 'in_idtl_este_f',
    'fcs_grdn_f', 'fcs_pool_f', 'fcs_adl_fee_f', 'fcs_gym_f'
]

SHAPE_COLS = [
    'cnd_bld_shape_I', 'cnd_bld_shape_L', 'cnd_bld_shape_LI',
    'cnd_bld_shape_LL', 'cnd_bld_shape_T', 'cnd_bld_shape_U'
]

class TextVectorizer:
    def __init__(self, max_features=10000):
        self.max_features = max_features
        self.word_index = {}
        self.fitted = False

    def fit(self, texts):
        words = Counter()
        for text in texts:
            for word in str(text).lower().split():
                words[word] += 1
        
        vocab = ['<PAD>', '<UNK>'] + [w for w, _ in words.most_common(self.max_features-2)]
        self.word_index = {w: i for i, w in enumerate(vocab)}
        self.fitted = True
        
    def transform(self, texts, maxlen=50):
        if not self.fitted:
            raise ValueError("Vectorizer must be fitted before transform")
        
        sequences = []
        for text in texts:
            seq = [self.word_index.get(word, 1) for word in str(text).lower().split()][:maxlen]
            sequences.append(seq + [0] * (maxlen - len(seq)))
        return torch.tensor(sequences, dtype=torch.long)

class CondoDataset(Dataset):
    def __init__(self, df, vectorizer=None, fit_vectorizer=False, k_neighbors=10):
        self.df = df
        self.k_neighbors = k_neighbors
        
        # Process numeric features
        self.numeric = torch.FloatTensor(df[NUMERIC_COLS].fillna(0).values)
        
        # Process categorical features
        self.categorical_encoders = {}
        self.categorical = []
        for col in CATEGORICAL_COLS:
            unique_vals = df[col].fillna('missing').unique()
            encoder = {val: idx for idx, val in enumerate(unique_vals)}
            self.categorical_encoders[col] = encoder
            self.categorical.append(torch.tensor([encoder[val] for val in df[col].fillna('missing')]))
        self.categorical = torch.stack(self.categorical, dim=1)
        
        # Process binary features
        self.binary = torch.FloatTensor(df[BINARY_COLS].fillna(0).values)
        
        # Process shape features
        self.shape = torch.FloatTensor(df[SHAPE_COLS].fillna(0).values)
        
        # Process text features
        if vectorizer is None:
            self.vectorizer = TextVectorizer()
            if fit_vectorizer:
                all_text = []
                for col in TEXT_COLS:
                    all_text.extend(df[col].fillna('').values)
                self.vectorizer.fit(all_text)
        else:
            self.vectorizer = vectorizer
            
        self.text = torch.stack([
            self.vectorizer.transform(df[col].fillna('').values)
            for col in TEXT_COLS
        ], dim=1)
        
        # Process target
        self.target = torch.FloatTensor(df['price_log'].values)
        
        # Pre-compute neighbor indices for each point
        print("Computing nearest neighbors...")
        self.neighbor_data = self._precompute_neighbors()
        
    def _precompute_neighbors(self):
        coords = self.df[['ltt', 'lgt']].values
        prices = self.df['cnd_prc_sqrm'].values
        n_samples = len(coords)
        neighbors_data = []
        
        for i in tqdm(range(n_samples)):
            distances = []
            price_diffs = []
            
            for j in range(n_samples):
                if i != j:
                    dist = geodesic(coords[i], coords[j]).kilometers
                    price_diff = abs(prices[i] - prices[j]) / prices[i]
                    distances.append((j, dist, price_diff))
            
            # Sort by distance and get k nearest
            sorted_neighbors = sorted(distances, key=lambda x: x[1])[:self.k_neighbors]
            
            indices = [n[0] for n in sorted_neighbors]
            dists = [n[1] for n in sorted_neighbors]
            p_diffs = [n[2] for n in sorted_neighbors]
            
            neighbors_data.append({
                'indices': torch.LongTensor(indices),
                'distances': torch.FloatTensor(dists),
                'price_diffs': torch.FloatTensor(p_diffs)
            })
            
        return neighbors_data
        
    def __len__(self):
        return len(self.numeric)
    
    def __getitem__(self, idx):
        return {
            'numeric': self.numeric[idx],
            'categorical': self.categorical[idx],
            'binary': self.binary[idx],
            'shape': self.shape[idx],
            'text': self.text[idx],
            'target': self.target[idx],
            'neighbor_indices': self.neighbor_data[idx]['indices'],
            'neighbor_distances': self.neighbor_data[idx]['distances'],
            'neighbor_price_diffs': self.neighbor_data[idx]['price_diffs']
        }

class CondoPriceModel(pl.LightningModule):
    def __init__(self, numeric_dim, categorical_dims, binary_dim, shape_dim, text_vocab_size):
        super().__init__()
        
        # Embeddings for categorical features
        self.category_embeddings = nn.ModuleList([
            nn.Embedding(dim, min(50, (dim+1)//2)) for dim in categorical_dims
        ])
        
        # Text embeddings
        self.text_embedding = nn.Embedding(text_vocab_size, 100)
        self.text_encoder = nn.GRU(100, 100, batch_first=True, bidirectional=True)
        
        # Calculate input dimensions
        cat_embed_dim = sum(emb.embedding_dim for emb in self.category_embeddings)
        text_dim = 200  # bidirectional GRU output
        total_input_dim = numeric_dim + cat_embed_dim + binary_dim + shape_dim + text_dim
        
        # Main network
        self.network = nn.Sequential(
            nn.Linear(total_input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )
        
        # Price prediction head
        self.price_head = nn.Linear(128, 1)
        
        # Loss parameters
        self.distance_threshold = 5.0  # 5km
        self.price_threshold = 0.2  # 20%
        self.margin = 0.5
        self.contrastive_weight = 0.1
        
    def forward(self, x):
        # Process categorical features
        cat_embeddings = []
        for i, emb in enumerate(self.category_embeddings):
            cat_embeddings.append(emb(x['categorical'][:, i]))
        cat_features = torch.cat(cat_embeddings, dim=1)
        
        # Process text features
        text_embedded = self.text_embedding(x['text'].view(-1, x['text'].size(-1)))
        text_encoded, _ = self.text_encoder(text_embedded)
        text_features = text_encoded[:, -1]
        
        # Combine all features
        combined = torch.cat([
            x['numeric'],
            cat_features,
            x['binary'],
            x['shape'],
            text_features
        ], dim=1)
        
        # Get embeddings
        embeddings = self.network(combined)
        
        # Get price prediction
        price = self.price_head(embeddings)
        
        return embeddings, price
        
    def hard_mining_loss(self, embeddings, neighbor_indices, distances, price_diffs):
        batch_size = embeddings.size(0)
        loss = 0
        
        for i in range(batch_size):
            anchor = embeddings[i]
            neighbors = embeddings[neighbor_indices[i]]
            
            # Compute similarities
            similarities = torch.matmul(anchor.unsqueeze(0), neighbors.t())
            
            # Define positives and negatives
            positives = (distances[i] <= self.distance_threshold) & (price_diffs[i] <= self.price_threshold)
            negatives = ~positives
            
            if positives.sum() > 0:
                positive_loss = (positives * (1 - similarities)).mean()
            else:
                positive_loss = 0
                
            if negatives.sum() > 0:
                negative_loss = (negatives * torch.relu(similarities - self.margin)).mean()
            else:
                negative_loss = 0
                
            loss += positive_loss + negative_loss
            
        return loss / batch_size
        
    def training_step(self, batch, batch_idx):
        embeddings, price_pred = self(batch)
        
        # Price prediction loss
        price_loss = nn.functional.mse_loss(price_pred.squeeze(), batch['target'])
        
        # Hard mining contrastive loss
        cont_loss = self.hard_mining_loss(
            embeddings,
            batch['neighbor_indices'],
            batch['neighbor_distances'],
            batch['neighbor_price_diffs']
        )
        
        # Combined loss
        total_loss = price_loss + self.contrastive_weight * cont_loss
        
        self.log('train_loss', total_loss)
        self.log('price_loss', price_loss)
        self.log('contrastive_loss', cont_loss)
        
        return total_loss
        
    def validation_step(self, batch, batch_idx):
        embeddings, price_pred = self(batch)
        
        price_loss = nn.functional.mse_loss(price_pred.squeeze(), batch['target'])
        cont_loss = self.hard_mining_loss(
            embeddings,
            batch['neighbor_indices'],
            batch['neighbor_distances'],
            batch['neighbor_price_diffs']
        )
        
        total_loss = price_loss + self.contrastive_weight * cont_loss
        
        self.log('val_loss', total_loss)
        self.log('val_price_loss', price_loss)
        self.log('val_contrastive_loss', cont_loss)
        
        return total_loss
        
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=0.001)

def train_model():
    try:
        print("Loading data...")
        train_data = pd.read_parquet("./data/processed/train_processed.parquet")
        val_data = pd.read_parquet("./data/processed/validation_processed.parquet")
        
        print("Creating datasets...")
        train_dataset = CondoDataset(train_data, fit_vectorizer=True, k_neighbors=10)
        val_dataset = CondoDataset(val_data, vectorizer=train_dataset.vectorizer, k_neighbors=10)
        
        print("Creating dataloaders...")
        train_loader = DataLoader(
            train_dataset,
            batch_size=32,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        print("Initializing model...")
        model = CondoPriceModel(
            numeric_dim=len(NUMERIC_COLS),
            categorical_dims=[len(enc) for enc in train_dataset.categorical_encoders.values()],
            binary_dim=len(BINARY_COLS),
            shape_dim=len(SHAPE_COLS),
            text_vocab_size=len(train_dataset.vectorizer.word_index)
        )
        
        print("Setting up trainer...")
        trainer = pl.Trainer(
            max_epochs=50,
            accelerator='cuda' if torch.cuda.is_available() else 'cpu',
            devices=1,
            callbacks=[
                EarlyStopping(monitor='val_loss', patience=5, mode='min'),
                ModelCheckpoint(
                    dirpath='./checkpoints/',
                    filename='condo-{epoch:02d}-{val_loss:.3f}',
                    monitor='val_loss',
                    mode='min',
                    save_top_k=1
                )
            ],
            enable_progress_bar=True
        )
        
        print("Starting training...")
        trainer.fit(model, train_loader, val_loader)
        print("Training complete!")
        
        return model, trainer, train_dataset.vectorizer
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        import traceback
        print("\nFull traceback:")
        print(traceback.format_exc())
        raise

if __name__ == "__main__":
    model, trainer, vectorizer = train_model()