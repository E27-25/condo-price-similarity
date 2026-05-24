import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from geopy.distance import geodesic
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import warnings
import os
import torch.nn.functional as F
warnings.filterwarnings('ignore')

# Define constants (same as before)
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

class CondoPriceModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        
        # Change input dimension from 628 to 627
        self.layer1 = nn.Linear(627, 512)
        self.bn1 = nn.BatchNorm1d(512)
        
        self.layer2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        
        self.layer3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        
        self.final = nn.Linear(128, 1)
        
        self.dropout = nn.Dropout(0.3)
        self.activation = nn.ReLU()

    def forward(self, x):
        x = self.dropout(self.activation(self.bn1(self.layer1(x))))
        x = self.dropout(self.activation(self.bn2(self.layer2(x))))
        x = self.dropout(self.activation(self.bn3(self.layer3(x))))
        return self.final(x)
    
    def get_embeddings(self, x):
        x = self.dropout(self.activation(self.bn1(self.layer1(x))))
        x = self.dropout(self.activation(self.bn2(self.layer2(x))))
        return self.dropout(self.activation(self.bn3(self.layer3(x))))

class GPUCondoEvaluator:
    def __init__(self, data_path, model_path, max_distance_km=5, min_similarity=0.8, max_price_diff_pct=20):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.max_distance_km = max_distance_km
        self.min_similarity = min_similarity
        self.max_price_diff_pct = max_price_diff_pct
        
        print(f"Using device: {self.device}")
        
        # Load and preprocess data
        print("Loading data...")
        self.data = pd.read_parquet(data_path)

        
        # Requirement 1: Filter unique condos
        print("Processing unique condos...")
        self.unique_condos = self.data.drop_duplicates(
            subset=['hs_nm'], 
            keep='first'
        ).reset_index(drop=True)
        print(f"Found {len(self.unique_condos)} unique condos")
        
        print("Processing categorical encodings...")
        self.categorical_encoders = self._create_categorical_encoders()
        
        print("Loading model...")
        self.model = self._load_model(model_path)

    def _create_categorical_encoders(self):
        """Create encoders for categorical columns"""
        encoders = {}
        max_categories = 50  # Limit categories per column
        
        for col in CATEGORICAL_COLS:
            # Get value counts
            value_counts = self.unique_condos[col].fillna('missing').value_counts()
            
            # Keep only top categories, map others to 'other'
            top_categories = value_counts.nlargest(max_categories - 1).index
            
            # Create encoder dictionary
            encoders[col] = {val: idx + 1 for idx, val in enumerate(top_categories)}
            encoders[col]['missing'] = 0
            encoders[col]['other'] = max_categories - 1
            
        return encoders

    def _load_model(self, model_path):
        """Load the trained model"""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            model = CondoPriceModel().to(self.device)
            model.load_state_dict(checkpoint['state_dict'], strict=False)
            model.eval()
            return model
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            raise

    def _process_features(self, df):
        """Process features to match model input dimensions"""
        features = []
        
        # Process numeric features
        numeric_cols_without_price = [col for col in NUMERIC_COLS if col != 'cnd_prc_sqrm']
        numeric = torch.FloatTensor(df[numeric_cols_without_price].fillna(0).values).to(self.device)
        features.append(numeric)
        
        # Process categorical features
        for col in CATEGORICAL_COLS:
            encoded = df[col].fillna('missing').map(
                lambda x: self.categorical_encoders[col].get(x, self.categorical_encoders[col]['other'])
            )
            onehot = torch.eye(50, device=self.device)[encoded]
            features.append(onehot)
        
        # Process binary features
        binary = torch.FloatTensor(df[BINARY_COLS].fillna(0).values).to(self.device)
        features.append(binary)
        
        # Process shape features
        shape = torch.FloatTensor(df[SHAPE_COLS].fillna(0).values).to(self.device)
        features.append(shape)
        
        combined = torch.cat(features, dim=1)
        return combined

    def evaluate_recommendations(self, input_idx, embeddings, top_k=5):
        """
        Modified to evaluate ALL condos and handle tensor operations properly
        """
        input_price = self.unique_condos.iloc[input_idx]['cnd_prc_sqrm']
        input_coords = (
            self.unique_condos.iloc[input_idx]['ltt'],
            self.unique_condos.iloc[input_idx]['lgt']
        )
        
        # Get all indices except the input condo
        all_indices = np.arange(len(self.unique_condos))
        compare_indices = all_indices[all_indices != input_idx]
        
        # Calculate distances for all condos
        compare_coords = self.unique_condos.iloc[compare_indices][['ltt', 'lgt']].values
        distances = np.array([
            geodesic(input_coords, (lat, lon)).kilometers 
            for lat, lon in compare_coords
        ])
        
        # Get similarities for all condos - ensure proper tensor operations
        input_emb = embeddings[input_idx].unsqueeze(0)  # Add batch dimension
        compare_emb = embeddings[compare_indices]
        
        # Ensure tensors are on the correct device
        input_emb = input_emb.to(self.device)
        compare_emb = compare_emb.to(self.device)
        
        # Calculate similarities
        similarities = F.cosine_similarity(input_emb.unsqueeze(1), compare_emb.unsqueeze(0), dim=2).squeeze()
        
        # Convert to numpy for filtering
        similarities_np = similarities.cpu().numpy()
        
        # Apply filters for top-k selection
        valid_mask = (distances <= self.max_distance_km) & (similarities_np >= self.min_similarity)
        
        # If no valid neighbors found, return result with empty recommendations
        if not np.any(valid_mask):
            return {
                'input_condo': self.unique_condos.iloc[input_idx]['hs_nm'],
                'input_price': input_price,
                'top_k_condos': [],
                'top_k_prices': [],
                'top_k_distances': [],
                'similarity_scores': [],
                'weighted_price': 0.0,
                'price_diff_pct': 0.0,
                'passed': False,
                'reason': "No neighbors within criteria",
                'num_neighbors': 0
            }
        
        # Filter similarities and indices
        filtered_similarities = similarities[torch.tensor(valid_mask, device=self.device)]
        filtered_indices = compare_indices[valid_mask]
        filtered_distances = distances[valid_mask]
        
        # If not enough similar neighbors for top-k, use all available
        actual_k = min(top_k, len(filtered_similarities))
        
        # Get top k (or available) similar condos
        top_k_similarities, top_k_indices = torch.topk(filtered_similarities, k=actual_k)
        top_k_indices = top_k_indices.cpu().numpy()
        recommended_indices = filtered_indices[top_k_indices]
        recommended_distances = filtered_distances[top_k_indices]
        
        # Calculate weighted price
        recommended_prices = self.unique_condos.iloc[recommended_indices]['cnd_prc_sqrm'].values
        weights = top_k_similarities.cpu().numpy()
        weighted_price = np.average(recommended_prices, weights=weights)
        
        # Calculate price difference percentage
        price_diff_pct = abs(weighted_price - input_price) / input_price * 100
        passed = (price_diff_pct <= self.max_price_diff_pct) and (actual_k == top_k)
        
        reason = ""
        if actual_k < top_k:
            reason = f"Only found {actual_k} neighbors meeting criteria"
        elif price_diff_pct > self.max_price_diff_pct:
            reason = f"Price difference ({price_diff_pct:.2f}%) exceeds threshold"
        
        return {
            'input_condo': self.unique_condos.iloc[input_idx]['hs_nm'],
            'input_price': input_price,
            'top_k_condos': self.unique_condos.iloc[recommended_indices]['hs_nm'].tolist(),
            'top_k_prices': recommended_prices.tolist(),
            'top_k_distances': recommended_distances.tolist(),
            'similarity_scores': top_k_similarities.cpu().numpy().tolist(),
            'weighted_price': float(weighted_price),
            'price_diff_pct': float(price_diff_pct),
            'passed': passed,
            'reason': reason,
            'num_neighbors': actual_k
        }

    def evaluate_all(self, batch_size=128, top_k=5):
        print("\nStarting full evaluation...")
        
        # Process features and get embeddings
        print("Processing features...")
        features = self._process_features(self.unique_condos)
        
        # Change projection dimensions from (438, 628) to (437, 627)
        projection = nn.Linear(437, 627).to(self.device)
        
        print("Calculating embeddings...")
        all_embeddings = []
        with torch.no_grad():
            for i in tqdm(range(0, len(features), batch_size)):
                batch = features[i:i+batch_size]
                batch = projection(batch)
                emb = self.model.get_embeddings(batch)
                all_embeddings.append(emb)
        
        # Concatenate all embeddings
        embeddings = torch.cat(all_embeddings, dim=0)
        embeddings = F.normalize(embeddings, p=2, dim=1)
        
        # Initialize results storage
        results = []
        passed_details = []
        failed_details = []
        
        total_evaluated = 0
        passed_count = 0
        total_error = 0
        max_error = 0
        
        print("Evaluating condos...")
        for idx in tqdm(range(len(self.unique_condos))):
            try:
                result = self.evaluate_recommendations(idx, embeddings, top_k)
                
                # Always increment total_evaluated
                total_evaluated += 1
                
                if result['passed']:
                    passed_count += 1
                
                if result['price_diff_pct'] > 0:  # Only include error if price was calculated
                    error = result['price_diff_pct']
                    total_error += error
                    max_error = max(max_error, error)
                
                # Add to results list
                results.append({
                    'input_condo': result['input_condo'],
                    'input_price': result['input_price'],
                    'num_neighbors': result['num_neighbors'],
                    'weighted_price': result['weighted_price'],
                    'price_diff_pct': result['price_diff_pct'],
                    'passed': 'Yes' if result['passed'] else 'No',
                    'reason': result['reason']
                })
                
                # Add detailed results
                detail_record = self._format_detail_record(result)
                if result['passed']:
                    passed_details.append(detail_record)
                else:
                    failed_details.append(detail_record)
                
            except Exception as e:
                print(f"Error processing condo {idx}: {str(e)}")
                continue
        
        # Calculate final statistics
        mean_error = total_error / total_evaluated if total_evaluated > 0 else 0
        
        # Save all results
        if results:
            self._save_results(results, passed_details, failed_details)
        
        # Always return the results dictionary
        final_results = {
            'total_evaluated': total_evaluated,
            'passed_count': passed_count,
            'failed_count': total_evaluated - passed_count,
            'mean_max_error': max_error,
            'mean_error': mean_error
        }
        
        return final_results

    def _format_detail_record(self, result):
        """Format a detailed record for text file output"""
        record = f"Input Condo: {result['input_condo']}\n"
        record += f"Input Price: {result['input_price']:.2f}\n\n"
        record += "Top K Recommendations:\n"
        
        for condo, price, sim_score in zip(
            result['top_k_condos'],
            result['top_k_prices'],
            result['similarity_scores']
        ):
            record += f"- {condo}\n"
            record += f"  Price: {price:.2f}\n"
            record += f"  Similarity Score: {sim_score:.4f}\n"
        
        record += f"\nWeighted Price: {result['weighted_price']:.2f}\n"
        record += f"Price Difference: {result['price_diff_pct']:.2f}%\n"
        record += f"Passed: {result['passed']}\n"
        record += "-" * 50 + "\n\n"
        
        return record

    def _save_results(self, results, passed_details, failed_details):
        """Save all results to files"""
        # Save CSV results
        pd.DataFrame(results).to_csv('recommendation_results.csv', index=False)
        
        # Save detailed text results
        with open('passed_recommendations.txt', 'w', encoding='utf-8') as f:
            f.writelines(passed_details)
            
        with open('failed_recommendations.txt', 'w', encoding='utf-8') as f:
            f.writelines(failed_details)

def main():
    try:
        data_path = "./data/processed/validation_processed.parquet"
        # model_path = "./model/condo-price-epoch=16-val_loss=0.009.ckpt"
        model_path = "./model/condo-price-epoch=74-val_loss=0.076.ckpt"
        
        evaluator = GPUCondoEvaluator(
            data_path=data_path,
            model_path=model_path,
            max_distance_km=5,
            min_similarity=0.8,
            max_price_diff_pct=20
        )
        
        results = evaluator.evaluate_all(top_k=5)
        
        print("\nEvaluation Complete!")
        print(f"Total evaluated: {results['total_evaluated']}")
        print(f"Passed: {results['passed_count']}")
        print(f"Failed: {results['failed_count']}")
        print(f"Mean max error: {results['mean_max_error']:.2f}%")
        print(f"Mean error: {results['mean_error']:.2f}%")
        
        print("\nResults saved to:")
        print("- recommendation_results.csv")
        print("- passed_recommendations.txt")
        print("- failed_recommendations.txt")
        
    except Exception as e:
        print(f"Error during evaluation: {str(e)}")
        import traceback
        print("\nFull traceback:")
        print(traceback.format_exc())

if __name__ == "__main__":
    main()
