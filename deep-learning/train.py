import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from collections import Counter
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

# Column definitions remain the same
NUMERIC_COLS = [
    'cnd_area_sqrm', 'cnd_com_fee_amt', 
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
    'fcs_grdn_f', 'fcs_pool_f', 'fcs_adl_fee_f', 'fcs_gym_f',
    'fcs_plygrnd_f', 'fcs_tnns_f', 'fcs_bdmntn_f', 'fcs_golf_f',
    'fcs_club_f', 'fcs_admn_f', 'fcs_kycrd_f', 'fcs_taxi_f',
    'fcs_cvs_f'
]

SHAPE_COLS = [
    'cnd_bld_shape_I', 'cnd_bld_shape_L', 'cnd_bld_shape_LI',
    'cnd_bld_shape_LL', 'cnd_bld_shape_T', 'cnd_bld_shape_U'
]

class CondoPriceModel(pl.LightningModule):
    def __init__(self, numeric_dim, categorical_dims, binary_dim, shape_dim, text_vocab_size):
        super().__init__()
        self.save_hyperparameters()
        
        # Embeddings for categorical features
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings, min(50, (num_embeddings + 1) // 2))
            for num_embeddings in categorical_dims
        ])
        
        # Text processing
        self.text_embedding = nn.Embedding(text_vocab_size, 50, padding_idx=0)
        self.text_rnn = nn.GRU(
            input_size=50,
            hidden_size=100,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )
        
        # Calculate embedding dimension total
        self.categorical_dim = sum(min(50, (num_embeddings + 1) // 2) for num_embeddings in categorical_dims)
        
        # Calculate text output dimension (2 text columns * bidirectional GRU)
        self.text_dim = 2 * 100 * 2  # 2 directions * hidden_size * 2 text columns
        
        # Combined input dimension
        self.combined_dim = (
            numeric_dim +          # Numeric features
            self.categorical_dim + # Categorical embeddings
            binary_dim +          # Binary features
            shape_dim +           # Shape features
            self.text_dim         # Text features
        )
        
        # Dense layers with skip connections
        self.layer1 = nn.Linear(self.combined_dim, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.layer2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.layer3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.final = nn.Linear(128, 1)
        
        self.dropout = nn.Dropout(0.3)
        self.activation = nn.ReLU()
        
    def process_text(self, text):
        batch_size = text.size(0)
        num_texts = text.size(1)  # Number of text columns
        
        # Process each text column separately
        text_outputs = []
        for i in range(num_texts):
            # Get current text column
            current_text = text[:, i, :]  # [batch_size, seq_len]
            
            # Embed the text
            embedded = self.text_embedding(current_text)  # [batch_size, seq_len, embed_dim]
            
            # Pass through GRU
            output, _ = self.text_rnn(embedded)  # [batch_size, seq_len, 2*hidden_size]
            
            # Get the final hidden states from both directions
            last_hidden = torch.cat([output[:, -1, :100], output[:, 0, 100:]], dim=1)
            text_outputs.append(last_hidden)
        
        # Combine all text features
        return torch.cat(text_outputs, dim=1)
    
    def forward(self, numeric, categorical, binary, shape, text):
        # Process numeric features
        x_numeric = numeric
        
        # Process categorical features
        x_cat = []
        for i, embedding in enumerate(self.embeddings):
            x_cat.append(embedding(categorical[:, i]))
        x_cat = torch.cat(x_cat, dim=1)
        
        # Process text
        x_text = self.process_text(text)
        
        # Combine all features
        combined = torch.cat([
            x_numeric,
            x_cat,
            binary,
            shape,
            x_text
        ], dim=1)
        
        # Forward pass through dense layers with skip connections
        x1 = self.activation(self.bn1(self.layer1(combined)))
        x1 = self.dropout(x1)
        
        x2 = self.activation(self.bn2(self.layer2(x1)))
        x2 = self.dropout(x2)
        
        x3 = self.activation(self.bn3(self.layer3(x2)))
        x3 = self.dropout(x3)
        
        output = self.final(x3)
        
        return output
    
    def training_step(self, batch, batch_idx):
        y_hat = self(
            batch['numeric'],
            batch['categorical'],
            batch['binary'],
            batch['shape'],
            batch['text']
        )
        loss = nn.MSELoss()(y_hat, batch['target'].unsqueeze(1))
        self.log('train_loss', loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        y_hat = self(
            batch['numeric'],
            batch['categorical'],
            batch['binary'],
            batch['shape'],
            batch['text']
        )
        loss = nn.MSELoss()(y_hat, batch['target'].unsqueeze(1))
        self.log('val_loss', loss, prog_bar=True)
        return loss
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3, verbose=True
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            },
        }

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
        
        # Create vocabulary from most common words
        vocab = ['<PAD>', '<UNK>'] + [w for w, _ in words.most_common(self.max_features-2)]
        self.word_index = {w: i for i, w in enumerate(vocab)}
        self.fitted = True
        
    def transform(self, texts, maxlen=50):
        if not self.fitted:
            raise ValueError("Vectorizer must be fitted before transform")
        
        sequences = []
        for text in texts:
            seq = [self.word_index.get(word, 1) for word in str(text).lower().split()][:maxlen]
            sequences.append(seq + [0] * (maxlen - len(seq)))  # Padding
        return torch.tensor(sequences, dtype=torch.long)

class CondoDataset(Dataset):
    def __init__(self, df, vectorizer=None, fit_vectorizer=False):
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
        
        # Store dimensions for model initialization
        self.categorical_dims = [len(enc) for enc in self.categorical_encoders.values()]
        self.vocab_size = len(self.vectorizer.word_index)
        
    def __len__(self):
        return len(self.numeric)
    
    def __getitem__(self, idx):
        return {
            'numeric': self.numeric[idx],
            'categorical': self.categorical[idx],
            'binary': self.binary[idx],
            'shape': self.shape[idx],
            'text': self.text[idx],
            'target': self.target[idx]
        }

def train_model():
    try:
        print("Loading data...")
        train_data = pd.read_parquet("./data/processed/train_processed.parquet")
        val_data = pd.read_parquet("./data/processed/validation_processed.parquet")
        
        print("Creating datasets...")
        train_dataset = CondoDataset(train_data, fit_vectorizer=True)
        val_dataset = CondoDataset(val_data, vectorizer=train_dataset.vectorizer)
        
        print("Creating dataloaders...")
        train_loader = DataLoader(
            train_dataset,
            batch_size=32,
            shuffle=True,
            num_workers=0,  # Increase if needed
            pin_memory=torch.cuda.is_available()
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=0,  # Increase if needed
            pin_memory=torch.cuda.is_available()
        )
        
        print("Initializing model...")
        model = CondoPriceModel(
            numeric_dim=len(NUMERIC_COLS),
            categorical_dims=train_dataset.categorical_dims,
            binary_dim=len(BINARY_COLS),
            shape_dim=len(SHAPE_COLS),
            text_vocab_size=train_dataset.vocab_size
        )
        
        print("Setting up trainer...")
        trainer = pl.Trainer(
            max_epochs=50,
            accelerator='cuda' if torch.cuda.is_available() else 'cpu',
            devices=1,
            callbacks=[
                EarlyStopping(monitor='val_loss', patience=5, mode='min'),
                ModelCheckpoint(
                    dirpath='./model/',
                    filename='condo-price-{epoch:02d}-{val_loss:.3f}',
                    monitor='val_loss',
                    mode='min',
                    save_top_k=1
                )
            ],
            enable_progress_bar=True
        )
        
        print("Starting training...")
        trainer.fit(model, train_loader, val_loader)
        print("Training complete")
        
        return model, trainer, train_dataset.vectorizer
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        import traceback
        print("\nFull error traceback:")
        print(traceback.format_exc())
        raise

if __name__ == "__main__":
    model, trainer, vectorizer = train_model()