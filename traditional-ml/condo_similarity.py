import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from scipy.stats import spearmanr
from geopy.distance import geodesic
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import warnings
warnings.filterwarnings('ignore')


class EnhancedCondoSimilarityAnalyzer:
    """
    Analyzes and finds similar condominiums based on price, location,
    facilities, and building characteristics using a CatBoost price model.
    """

    def __init__(self):
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.feature_weights = None

        self.feature_config = {
            'numeric_features': [
                'sale_yr', 'nbr_unit', 'cnd_com_fee_amt', 'cnd_nbr_bld',
                'cnd_nbr_flr', 'ltt', 'lgt', 'road_wdth', 'road_dstn',
                'prj_land_area_rai', 'prj_land_area_ngan', 'prj_land_area_wa',
                'prj_ocpy_rate'
            ],
            'binary_features': [
                'in_cbd_f', 'in_bmr_f', 'in_turst_zn_f', 'fcs_grdn_f',
                'fcs_pool_f', 'fcs_gym_f', 'fcs_club_f', 'fcs_scr_f',
                'fcs_admn_f', 'fcs_kycrd_f', 'fcs_elev_f', 'fcs_lndry_f',
                'fcs_shtl_bus_f'
            ],
            'categorical_features': [
                'cnd_tp', 'cnd_rise_cd', 'cnd_bld_tp_cd', 'cnd_bld_shape'
            ]
        }

        self.similarity_thresholds = {
            'excellent': 0.85,
            'good': 0.75,
            'fair': 0.65,
            'minimum': 0.50
        }

    def prepare_data(self, df):
        """Preprocess data: scale numerics, encode binaries and categoricals."""
        try:
            df_processed = df.copy()

            for col in tqdm(self.feature_config['numeric_features'], desc="Numeric features"):
                if col in df_processed.columns:
                    df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce').fillna(0)

            for col in tqdm(self.feature_config['binary_features'], desc="Binary features"):
                if col in df_processed.columns:
                    df_processed[col] = df_processed[col].map(
                        lambda x: 1 if str(x).upper() in ['Y', '1', 'TRUE'] else 0
                    ).fillna(0)

            for col in tqdm(self.feature_config['categorical_features'], desc="Categorical features"):
                if col in df_processed.columns:
                    df_processed[col] = df_processed[col].fillna('unknown')
                    if col not in self.label_encoders:
                        self.label_encoders[col] = LabelEncoder()
                        self.label_encoders[col].fit(df_processed[col].astype(str))
                    df_processed[col] = self.label_encoders[col].transform(df_processed[col].astype(str))

            numeric_cols = self.feature_config['numeric_features']
            if self.scaler is None:
                self.scaler = StandardScaler()
                df_processed[numeric_cols] = self.scaler.fit_transform(df_processed[numeric_cols].astype(float))
            else:
                df_processed[numeric_cols] = self.scaler.transform(df_processed[numeric_cols].astype(float))

            return df_processed

        except Exception as e:
            print(f"Error in prepare_data: {e}")
            raise

    def train_model(self, df):
        """Train CatBoost price prediction model and compute feature weights."""
        try:
            train_data = self.prepare_data(df)
            features = (self.feature_config['numeric_features'] +
                        self.feature_config['binary_features'] +
                        self.feature_config['categorical_features'])

            X = train_data[features]
            y = df['cnd_prc_sqrm']

            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
            cat_features = [features.index(col) for col in self.feature_config['categorical_features']]

            print("Training CatBoost model...")
            self.model = CatBoostRegressor(
                iterations=500,
                learning_rate=0.1,
                depth=6,
                loss_function='RMSE',
                eval_metric='RMSE',
                random_seed=42,
                verbose=100
            )
            self.model.fit(X_train, y_train, eval_set=(X_val, y_val),
                           cat_features=cat_features, early_stopping_rounds=50)

            df['predicted_price'] = self.model.predict(X)
            self.calculate_feature_weights(df)
            return self.model

        except Exception as e:
            print(f"Error in model training: {e}")
            raise

    def calculate_feature_weights(self, df):
        """Compute Spearman-correlation-based weights per feature group."""
        try:
            price_series = pd.to_numeric(df['cnd_prc_sqrm'], errors='coerce')
            ground_truth_ranking = price_series.rank()

            feature_groups = {
                'location': {
                    'features': ['ltt', 'lgt', 'in_cbd_f', 'in_turst_zn_f', 'road_wdth'],
                    'conversion': lambda x: pd.to_numeric(x, errors='coerce').fillna(0)
                },
                'building': {
                    'features': ['cnd_nbr_bld', 'cnd_nbr_flr', 'nbr_unit'],
                    'conversion': lambda x: pd.to_numeric(x, errors='coerce').fillna(0)
                },
                'facilities': {
                    'features': [col for col in df.columns if col.startswith('fcs_')],
                    'conversion': lambda x: pd.Series(x).map(
                        lambda val: 1 if str(val).upper() in ['Y', '1', 'TRUE'] else 0
                    ).fillna(0)
                },
                'price': {
                    'features': ['cnd_prc_sqrm'],
                    'conversion': lambda x: pd.to_numeric(x, errors='coerce').fillna(0)
                }
            }

            correlations = {}
            for group_name, group_config in tqdm(feature_groups.items(), desc="Feature groups"):
                group_corr = []
                for feature in group_config['features']:
                    if feature in df.columns:
                        try:
                            feature_values = group_config['conversion'](df[feature])
                            valid_mask = ~(np.isnan(feature_values) | np.isnan(ground_truth_ranking))
                            if valid_mask.any():
                                clean_fv = feature_values[valid_mask].astype(float)
                                clean_rank = ground_truth_ranking[valid_mask].astype(float)
                                if len(clean_fv) > 1:
                                    corr = abs(spearmanr(clean_fv, clean_rank)[0])
                                    if not np.isnan(corr):
                                        group_corr.append(corr)
                        except Exception:
                            continue
                correlations[group_name] = np.mean(group_corr) if group_corr else 0

            total_correlation = sum(correlations.values())
            if total_correlation == 0:
                raise ValueError("No valid correlations calculated")

            weights = {k: v / total_correlation for k, v in correlations.items()}
            weights['price'] = max(weights['price'], 0.35)
            weights['location'] = max(weights['location'], 0.30)

            remaining = 1 - weights['price'] - weights['location']
            other_sum = weights['building'] + weights['facilities']
            if other_sum > 0:
                weights['building'] = weights['building'] / other_sum * remaining
                weights['facilities'] = weights['facilities'] / other_sum * remaining

            self.feature_weights = weights
            return weights

        except Exception as e:
            print(f"Error in calculate_feature_weights: {e}")
            self.feature_weights = {'price': 0.40, 'location': 0.35, 'building': 0.15, 'facilities': 0.10}
            return self.feature_weights

    def calculate_similarity_score(self, input_condo, compare_condo):
        """Weighted combination of price, location, building, and facility similarity."""
        if self.feature_weights is None:
            self.feature_weights = {'price': 0.40, 'location': 0.35, 'building': 0.15, 'facilities': 0.10}

        scores = {
            'price': self._calculate_price_similarity(input_condo, compare_condo),
            'location': self._calculate_location_similarity(input_condo, compare_condo),
            'building': self._calculate_building_similarity(input_condo, compare_condo),
            'facilities': self._calculate_facility_similarity(input_condo, compare_condo)
        }
        return np.clip(sum(scores[k] * self.feature_weights[k] for k in self.feature_weights), 0, 1)

    def _calculate_price_similarity(self, input_condo, compare_condo):
        try:
            if input_condo['cnd_prc_sqrm'] == 0 or compare_condo['cnd_prc_sqrm'] == 0:
                return 0
            actual_diff = abs(input_condo['cnd_prc_sqrm'] - compare_condo['cnd_prc_sqrm'])
            actual_sim = max(0, 1 - actual_diff / input_condo['cnd_prc_sqrm'])
            if 'predicted_price' in input_condo and 'predicted_price' in compare_condo:
                pred_diff = abs(input_condo['predicted_price'] - compare_condo['predicted_price'])
                pred_sim = max(0, 1 - pred_diff / input_condo['predicted_price'])
                return 0.6 * actual_sim + 0.4 * pred_sim
            return actual_sim
        except Exception:
            return 0

    def _calculate_location_similarity(self, input_condo, compare_condo):
        try:
            distance = geodesic(
                (input_condo['ltt'], input_condo['lgt']),
                (compare_condo['ltt'], compare_condo['lgt'])
            ).kilometers
            dist_sim = max(0, 1 - distance / 5)
            zone_factors = ['in_cbd_f', 'in_turst_zn_f', 'in_bmr_f']
            zone_matches = sum(1 for f in zone_factors if input_condo.get(f) == compare_condo.get(f))
            zone_sim = zone_matches / len(zone_factors)
            return 0.7 * dist_sim + 0.3 * zone_sim
        except Exception:
            return 0

    def _calculate_building_similarity(self, input_condo, compare_condo):
        try:
            physical_factors = {'cnd_bld_shape': 0.3, 'cnd_rise_cd': 0.3, 'cnd_bld_tp_cd': 0.4}
            similarity = sum(w for f, w in physical_factors.items()
                             if input_condo.get(f) == compare_condo.get(f))
            scale_diff = abs(input_condo['nbr_unit'] - compare_condo['nbr_unit'])
            scale_sim = max(0, 1 - scale_diff / 1000)
            return 0.7 * similarity + 0.3 * scale_sim
        except Exception:
            return 0

    def _calculate_facility_similarity(self, input_condo, compare_condo):
        try:
            facility_weights = {
                'fcs_pool_f': 0.15, 'fcs_gym_f': 0.15, 'fcs_club_f': 0.12,
                'fcs_scr_f': 0.12, 'fcs_elev_f': 0.10, 'fcs_shtl_bus_f': 0.10,
                'other': 0.26
            }
            similarity = 0
            other_total, other_matches = 0, 0
            for col in [c for c in input_condo.keys() if c.startswith('fcs_')]:
                if col in facility_weights:
                    if input_condo[col] == compare_condo[col]:
                        similarity += facility_weights[col]
                else:
                    other_total += 1
                    if input_condo[col] == compare_condo[col]:
                        other_matches += 1
            if other_total > 0:
                similarity += (other_matches / other_total) * facility_weights['other']
            return similarity
        except Exception:
            return 0

    def find_similar_condos(self, input_condo, df, top_n=5):
        """Return the top_n most similar condos with detailed score breakdown."""
        try:
            input_processed = self.prepare_data(pd.DataFrame([input_condo]))
            features = (self.feature_config['numeric_features'] +
                        self.feature_config['binary_features'] +
                        self.feature_config['categorical_features'])
            input_condo['predicted_price'] = self.model.predict(input_processed[features])[0]

            results = []
            for _, compare_condo in tqdm(df.iterrows(), total=len(df), desc="Comparing condos"):
                if compare_condo['hs_nm'] != input_condo['hs_nm']:
                    score = self.calculate_similarity_score(input_condo, compare_condo)
                    distance = geodesic(
                        (input_condo['ltt'], input_condo['lgt']),
                        (compare_condo['ltt'], compare_condo['lgt'])
                    ).kilometers
                    results.append({
                        'condo_name': compare_condo['hs_nm'],
                        'similarity_score': score,
                        'quality_rating': self._get_similarity_quality(score),
                        'actual_price': float(compare_condo['cnd_prc_sqrm']),
                        'predicted_price': float(compare_condo.get('predicted_price', 0)),
                        'distance': distance,
                        'details': {
                            'price': self._calculate_price_similarity(input_condo, compare_condo),
                            'location': self._calculate_location_similarity(input_condo, compare_condo),
                            'building': self._calculate_building_similarity(input_condo, compare_condo),
                            'facilities': self._calculate_facility_similarity(input_condo, compare_condo),
                        }
                    })
            return sorted(results, key=lambda x: x['similarity_score'], reverse=True)[:top_n]

        except Exception as e:
            print(f"Error in find_similar_condos: {e}")
            return []

    def _get_similarity_quality(self, score):
        if score >= self.similarity_thresholds['excellent']:
            return 'Excellent Match'
        elif score >= self.similarity_thresholds['good']:
            return 'Good Match'
        elif score >= self.similarity_thresholds['fair']:
            return 'Fair Match'
        elif score >= self.similarity_thresholds['minimum']:
            return 'Minimum Match'
        return 'Poor Match'


class TopKSimilarityEvaluator:
    """Evaluates similarity model performance using Top-K metrics."""

    def __init__(self, analyzer, k=5):
        self.analyzer = analyzer
        self.k = k
        self.similarity_thresholds = {'high': 0.8, 'medium': 0.6, 'low': 0.4}

    def evaluate_model(self, df):
        """Run full evaluation: compute Precision@K, Recall@K, NDCG@K."""
        print(f"\nStarting Top-{self.k} model evaluation...")
        evaluation_results = []
        metrics = {'precision': [], 'recall': [], 'ndcg': []}

        for idx in tqdm(range(len(df)), desc="Evaluating"):
            try:
                query = df.iloc[idx]
                predicted = self._get_model_topk(query, df)
                ground_truth = self._get_ground_truth_topk(query, df)

                p = self._calculate_precision(predicted, ground_truth)
                r = self._calculate_recall(predicted, ground_truth)
                n = self._calculate_ndcg(predicted, ground_truth)

                metrics['precision'].append(p)
                metrics['recall'].append(r)
                metrics['ndcg'].append(n)

                evaluation_results.append({
                    'query_condo': query['hs_nm'],
                    'query_condo_full': query,
                    'predicted_topk': predicted,
                    'true_topk': ground_truth,
                    'precision': p, 'recall': r, 'ndcg': n
                })
            except Exception as e:
                print(f"Error at index {idx}: {e}")
                continue

        if evaluation_results:
            self._create_topk_confusion_matrix(evaluation_results)
            self._print_evaluation_summary(metrics)
            self.analyze_false_positives_with_topk(evaluation_results, df)

        return evaluation_results

    def analyze_false_positives_with_topk(self, results, df, num_examples=3):
        """Print detailed examples of false positive cases (predicted high, actually not similar)."""
        print("\nAnalyzing False Positive Cases...")
        false_positive_cases = []

        for result in results:
            query_condo = result['query_condo_full']
            fp_predictions = []

            for pred in result['predicted_topk']:
                pred_class = self._get_similarity_class(pred['score'])
                true_score = next(
                    (item['score'] for item in result['true_topk']
                     if item['condo_name'] == pred['condo_name']), 0
                )
                if pred_class == 'high' and self._get_similarity_class(true_score) == 'not_similar':
                    fp_predictions.append({
                        'condo_name': pred['condo_name'],
                        'pred_score': pred['score'],
                        'true_score': true_score
                    })

            if fp_predictions:
                false_positive_cases.append({
                    'query_condo': query_condo,
                    'predicted_topk': result['predicted_topk'],
                    'true_topk': result['true_topk'],
                    'false_positives': fp_predictions
                })
                if len(false_positive_cases) >= num_examples:
                    break

        if not false_positive_cases:
            print("No false positive cases found.")
            return

        for i, case in enumerate(false_positive_cases, 1):
            q = case['query_condo']
            print(f"\n{'='*100}\nFalse Positive Case #{i}\n{'='*100}")
            print(f"\nINPUT CONDO: {q['hs_nm']}  |  Price: {q['cnd_prc_sqrm']:,.0f}/sqm  "
                  f"|  Location: ({q['ltt']:.4f}, {q['lgt']:.4f})")

            for label, topk in [("PREDICTED", case['predicted_topk']), ("GROUND TRUTH", case['true_topk'])]:
                print(f"\n{label} TOP-{self.k}:")
                print(f"{'Name':<40} {'Score':<8} {'Dist(km)':<12} {'Price':<12} {'Class'}")
                print('-' * 85)
                for item in topk:
                    row = df[df['hs_nm'] == item['condo_name']].iloc[0]
                    dist = geodesic((q['ltt'], q['lgt']), (row['ltt'], row['lgt'])).kilometers
                    print(f"{item['condo_name']:<40} {item['score']:.3f}   {dist:>8.2f}   "
                          f"{row['cnd_prc_sqrm']:>10,.0f}   {self._get_similarity_class(item['score'])}")

            print(f"\nFALSE POSITIVES:")
            print(f"{'Name':<40} {'Pred':<10} {'True':<10} {'Diff'}")
            print('-' * 70)
            for fp in case['false_positives']:
                print(f"{fp['condo_name']:<40} {fp['pred_score']:.3f}     {fp['true_score']:.3f}     "
                      f"{fp['pred_score'] - fp['true_score']:.3f}")

    def analyze_false_positives(self, results):
        """Aggregate all false positive cases and save to CSV."""
        false_positives = []
        for result in results:
            for pred in result['predicted_topk']:
                true_score = next(
                    (item['score'] for item in result['true_topk']
                     if item['condo_name'] == pred['condo_name']), 0
                )
                if (self._get_similarity_class(pred['score']) == 'high' and
                        self._get_similarity_class(true_score) == 'not_similar'):
                    false_positives.append({
                        'query_condo': result['query_condo'],
                        'compared_condo': pred['condo_name'],
                        'predicted_score': pred['score'],
                        'true_score': true_score
                    })

        if false_positives:
            fp_df = pd.DataFrame(false_positives)
            print(f"\nFound {len(false_positives)} false positive cases")
            print(fp_df.head(10).to_string(index=False))
            fp_df.to_csv('false_positives.csv', index=False)
            print("Saved to false_positives.csv")
        else:
            print("No false positive cases found.")

    def detailed_similarity_analysis(self, query_condo_dict, compared_condo_dict):
        """Break down similarity score into its four components."""
        return {
            'price': self.analyzer._calculate_price_similarity(query_condo_dict, compared_condo_dict),
            'location': self.analyzer._calculate_location_similarity(query_condo_dict, compared_condo_dict),
            'building': self.analyzer._calculate_building_similarity(query_condo_dict, compared_condo_dict),
            'facilities': self.analyzer._calculate_facility_similarity(query_condo_dict, compared_condo_dict),
        }

    def generate_evaluation_reports(self, results, df):
        """Write all_condos_evaluation.txt and significant_price_diff.txt."""
        try:
            features = (self.analyzer.feature_config['numeric_features'] +
                        self.analyzer.feature_config['binary_features'] +
                        self.analyzer.feature_config['categorical_features'])
            significant_diff_cases = []

            with open('all_condos_evaluation.txt', 'w', encoding='utf-8') as f:
                for result in results:
                    q = result['query_condo_full']
                    q_pred = float(self.analyzer.model.predict(
                        self.analyzer.prepare_data(pd.DataFrame([q]))[features]
                    )[0])

                    f.write(f"\n{'='*100}\n")
                    f.write(f"Query: {q['hs_nm']}  |  Actual: {q['cnd_prc_sqrm']:,.0f}  "
                            f"|  Predicted: {q_pred:,.0f}/sqm\n")
                    f.write(f"{'='*100}\n")
                    f.write(f"{'Name':<40} {'Score':<8} {'Dist(km)':<12} {'Price':<12} "
                            f"{'Pred Price':<12} {'Class':<12} {'Diff%'}\n")
                    f.write(f"{'-'*110}\n")

                    for pred in result['predicted_topk']:
                        c = df[df['hs_nm'] == pred['condo_name']].iloc[0]
                        dist = geodesic((q['ltt'], q['lgt']), (c['ltt'], c['lgt'])).kilometers
                        c_pred = float(self.analyzer.model.predict(
                            self.analyzer.prepare_data(pd.DataFrame([c]))[features]
                        )[0])
                        diff_pct = abs(q_pred - c_pred) / q_pred * 100
                        f.write(f"{pred['condo_name']:<40} {pred['score']:.3f}   {dist:>8.2f}   "
                                f"{c['cnd_prc_sqrm']:>10,.0f}   {c_pred:>10,.0f}   "
                                f"{self._get_similarity_class(pred['score']):<12} {diff_pct:>6.1f}%\n")
                        if diff_pct >= 20:
                            significant_diff_cases.append({
                                'query': q['hs_nm'], 'query_price': q['cnd_prc_sqrm'],
                                'query_pred': q_pred, 'compared': pred['condo_name'],
                                'compared_price': c['cnd_prc_sqrm'], 'compared_pred': c_pred,
                                'diff_pct': diff_pct, 'score': pred['score'], 'distance': dist
                            })

            with open('significant_price_diff.txt', 'w', encoding='utf-8') as f:
                f.write("Cases with ≥20% Predicted Price Difference\n")
                f.write(f"{'='*100}\n\n")
                for case in significant_diff_cases:
                    f.write(f"Query: {case['query']}  Actual: {case['query_price']:,.0f}  "
                            f"Pred: {case['query_pred']:,.0f}\n")
                    f.write(f"  vs {case['compared']}  Actual: {case['compared_price']:,.0f}  "
                            f"Pred: {case['compared_pred']:,.0f}\n")
                    f.write(f"  Diff: {case['diff_pct']:.1f}%  Score: {case['score']:.3f}  "
                            f"Distance: {case['distance']:.2f}km\n")
                    f.write(f"{'-'*100}\n")

            print("Reports saved: all_condos_evaluation.txt, significant_price_diff.txt")

        except Exception as e:
            print(f"Error generating reports: {e}")

    def _get_model_topk(self, query_condo, df):
        similarities = []
        for idx in range(len(df)):
            candidate = df.iloc[idx]
            if candidate['hs_nm'] != query_condo['hs_nm']:
                try:
                    score = self.analyzer.calculate_similarity_score(
                        query_condo.to_dict(), candidate.to_dict()
                    )
                    similarities.append({'condo_name': candidate['hs_nm'], 'score': score})
                except Exception:
                    continue
        return sorted(similarities, key=lambda x: x['score'], reverse=True)[:self.k]

    def _get_ground_truth_topk(self, query_condo, df):
        similarities = []
        for idx in range(len(df)):
            candidate = df.iloc[idx]
            if candidate['hs_nm'] != query_condo['hs_nm']:
                try:
                    price_sim = self._calculate_price_similarity(
                        query_condo['cnd_prc_sqrm'], candidate['cnd_prc_sqrm']
                    )
                    distance = geodesic(
                        (query_condo['ltt'], query_condo['lgt']),
                        (candidate['ltt'], candidate['lgt'])
                    ).kilometers
                    score = 0.6 * price_sim + 0.4 * max(0, 1 - distance / 5)
                    similarities.append({'condo_name': candidate['hs_nm'], 'score': score})
                except Exception:
                    continue
        return sorted(similarities, key=lambda x: x['score'], reverse=True)[:self.k]

    def _calculate_price_similarity(self, price1, price2):
        try:
            diff = abs(float(price1) - float(price2))
            return max(0, 1 - diff / max(float(price1), float(price2)))
        except Exception:
            return 0

    def _calculate_precision(self, predicted, true):
        pred_set = {item['condo_name'] for item in predicted}
        true_set = {item['condo_name'] for item in true}
        return len(pred_set & true_set) / self.k

    def _calculate_recall(self, predicted, true):
        pred_set = {item['condo_name'] for item in predicted}
        true_set = {item['condo_name'] for item in true}
        return len(pred_set & true_set) / len(true_set) if true_set else 0

    def _calculate_ndcg(self, predicted, true):
        try:
            if not true:
                return 0.0
            pred_scores = np.sort([item['score'] for item in predicted])[::-1]
            true_scores = np.sort([item['score'] for item in true])[::-1]
            dcg = np.sum(pred_scores / np.log2(np.arange(2, len(pred_scores) + 2)))
            idcg = np.sum(true_scores / np.log2(np.arange(2, len(true_scores) + 2)))
            return dcg / idcg if idcg > 0 else 0.0
        except Exception:
            return 0

    def _create_topk_confusion_matrix(self, results):
        try:
            y_true, y_pred = [], []
            for result in results:
                for pred in result['predicted_topk']:
                    true_score = next(
                        (item['score'] for item in result['true_topk']
                         if item['condo_name'] == pred['condo_name']), 0
                    )
                    y_true.append(self._get_similarity_class(true_score))
                    y_pred.append(self._get_similarity_class(pred['score']))

            labels = ['high', 'medium', 'low', 'not_similar']
            cm = confusion_matrix(y_true, y_pred, labels=labels)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels)
            plt.title(f'Top-{self.k} Similarity Confusion Matrix')
            plt.xlabel('Predicted')
            plt.ylabel('True')
            plt.tight_layout()
            plt.savefig('confusion_matrix.png', dpi=150)
            plt.show()
            print("\nClassification Report:")
            print(classification_report(y_true, y_pred, labels=labels))
        except Exception as e:
            print(f"Error creating confusion matrix: {e}")

    def _get_similarity_class(self, score):
        try:
            score = float(score)
            if score >= self.similarity_thresholds['high']:
                return 'high'
            elif score >= self.similarity_thresholds['medium']:
                return 'medium'
            elif score >= self.similarity_thresholds['low']:
                return 'low'
            return 'not_similar'
        except Exception:
            return 'not_similar'

    def _print_evaluation_summary(self, metrics):
        print(f"\nEvaluation Summary:")
        print(f"  Precision@{self.k}: {np.mean(metrics['precision']):.3f}")
        print(f"  Recall@{self.k}:    {np.mean(metrics['recall']):.3f}")
        print(f"  NDCG@{self.k}:      {np.mean(metrics['ndcg']):.3f}")

    def _analyze_similarity_distribution(self, results):
        scores = [item['score'] for r in results for item in r['predicted_topk']]
        plt.figure(figsize=(10, 6))
        sns.histplot(scores, bins=50, kde=True)
        plt.title(f'Similarity Score Distribution (Top-{self.k})')
        plt.xlabel('Score')
        plt.ylabel('Count')
        for label, threshold in self.similarity_thresholds.items():
            plt.axvline(x=threshold, linestyle='--', alpha=0.6, label=f'{label} ({threshold})')
        plt.legend()
        plt.tight_layout()
        plt.show()


def evaluate_similarity_model(df, analyzer, k=5):
    """Run Top-K evaluation pipeline and return results."""
    try:
        evaluator = TopKSimilarityEvaluator(analyzer, k)
        return evaluator.evaluate_model(df)
    except Exception as e:
        print(f"Error in evaluation: {e}")
        return None


def main():
    try:
        print("Loading condo database...")
        df = pd.read_csv('data/new_data.csv')
        print(f"Loaded {len(df)} records")

        analyzer = EnhancedCondoSimilarityAnalyzer()
        analyzer.train_model(df)

        print("\nEvaluating model performance...")
        evaluate_similarity_model(df, analyzer, k=5)

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
