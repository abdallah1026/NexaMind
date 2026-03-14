# app/ml/anomaly/ensemble/anomaly_ensemble.py
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from datetime import datetime

from app.ml.anomaly.methods.statistical import StatisticalAnomalyDetector
from app.ml.anomaly.methods.ml_based import MLAnomalyDetector
from app.ml.anomaly.methods.pattern_based import PatternAnomalyDetector

class EnsembleAnomalyDetector:
    """
    Ensemble anomaly detector combining multiple methods
    """
    
    def __init__(self, weights: Dict[str, float] = None):
        self.statistical = StatisticalAnomalyDetector()
        self.ml_based = MLAnomalyDetector()
        self.pattern_based = PatternAnomalyDetector()
        
        # Default weights for different methods
        self.weights = weights or {
            'statistical': 0.3,
            'ml': 0.4,
            'pattern': 0.3
        }
        
        self.is_trained = False
    
    def train(self, df: pd.DataFrame, feature_columns: List[str] = None) -> Dict:
        """
        Train the ensemble (primarily for ML methods)
        """
        print("🧠 Training ensemble anomaly detector...")
        
        # Prepare features for ML
        if feature_columns is None:
            # Use numeric columns
            feature_columns = df.select_dtypes(include=[np.number]).columns.tolist()
            # Remove ID columns
            feature_columns = [col for col in feature_columns if 'id' not in col.lower()]
        
        X = self.ml_based.prepare_features(df, feature_columns)
        
        # Train Isolation Forest
        ml_results = self.ml_based.train_isolation_forest(X)
        
        self.is_trained = True
        self.feature_columns = feature_columns
        
        return {
            'ml_training': ml_results['metadata'],
            'feature_columns': feature_columns,
            'train_samples': len(df)
        }
    
    def detect_anomalies(self, df: pd.DataFrame, 
                         amount_col: str = 'amount',
                         date_col: str = 'date',
                         vendor_col: str = None,
                         transaction_id_col: str = None) -> pd.DataFrame:
        """
        Run full anomaly detection pipeline
        """
        print("🔍 Running ensemble anomaly detection...")
        
        result_df = df.copy()
        result_df['anomaly_score'] = 0.0
        result_df['anomaly_details'] = ''
        all_scores = []
        
        # 1. Statistical methods on amounts
        if amount_col in df.columns:
            print("   📊 Running statistical detection...")
            amount_df = self.statistical.detect_amount_anomalies(
                df, 
                amount_column=amount_col,
                group_by=[vendor_col] if vendor_col else None
            )
            result_df['statistical_score'] = amount_df['anomaly_score']
            all_scores.append(('statistical', amount_df['anomaly_score'].values))
        
        # 2. Pattern-based detection
        print("   🔍 Running pattern-based detection...")
        
        # Duplicate detection
        if vendor_col:
            duplicate_df = self.pattern_based.detect_duplicate_transactions(
                df, 
                amount_col=amount_col,
                date_col=date_col,
                vendor_col=vendor_col
            )
            result_df['duplicate_score'] = duplicate_df['duplicate_score']
            all_scores.append(('duplicate', duplicate_df['duplicate_score'].values))
        
        # Round number detection
        round_df = self.pattern_based.detect_round_number_anomalies(df, amount_col=amount_col)
        result_df['round_score'] = round_df['round_number_score']
        all_scores.append(('round', round_df['round_number_score'].values))
        
        # Timing anomalies
        timing_df = self.pattern_based.detect_timing_anomalies(df, date_col=date_col)
        result_df['timing_score'] = timing_df['timing_score']
        all_scores.append(('timing', timing_df['timing_score'].values))
        
        # Vendor pattern anomalies
        if vendor_col:
            vendor_df = self.pattern_based.detect_vendor_pattern_anomalies(
                df, 
                vendor_col=vendor_col,
                amount_col=amount_col,
                date_col=date_col
            )
            result_df['vendor_pattern_score'] = vendor_df['vendor_pattern_score']
            all_scores.append(('vendor_pattern', vendor_df['vendor_pattern_score'].values))
        
        # 3. ML-based detection (if trained)
        if self.is_trained:
            print("   🤖 Running ML-based detection...")
            
            if hasattr(self, 'feature_columns') and self.feature_columns:
                cols_to_use = self.feature_columns
            else:
                # Get numeric features fallback
                cols_to_use = df.select_dtypes(include=[np.number]).columns.tolist()
                cols_to_use = [col for col in cols_to_use if 'id' not in col.lower()]
            
            # Check if all columns exist
            missing = [col for col in cols_to_use if col not in df.columns]
            if missing:
                print(f"   ⚠️ Warning: Missing features for ML model: {missing}")
            else:
                if len(cols_to_use) > 0:
                    X = self.ml_based.prepare_features(df, cols_to_use)
                    ml_results = self.ml_based.detect_with_isolation_forest(X)
                    result_df['ml_score'] = ml_results['scores']
                    all_scores.append(('ml', ml_results['scores']))
        
        # Combine all scores with weights
        print("   ⚖️ Combining scores with ensemble weights...")
        
        # Normalize weights to sum to 1
        total_weight = sum(self.weights.values())
        normalized_weights = {k: v/total_weight for k, v in self.weights.items()}
        
        # Map method names to score columns
        method_to_col = {
            'statistical': 'statistical_score',
            'ml': 'ml_score',
            'pattern': None  # Will combine pattern scores
        }
        
        # Combine pattern scores first
        pattern_cols = ['duplicate_score', 'round_score', 'timing_score', 'vendor_pattern_score']
        pattern_cols = [col for col in pattern_cols if col in result_df.columns]
        
        if pattern_cols:
            result_df['pattern_combined'] = result_df[pattern_cols].mean(axis=1)
            all_pattern_scores = result_df['pattern_combined'].values
        else:
            all_pattern_scores = np.zeros(len(result_df))
        
        # Calculate final ensemble score
        final_score = np.zeros(len(result_df))
        
        if 'statistical_score' in result_df.columns:
            final_score += normalized_weights.get('statistical', 0) * result_df['statistical_score'].values
        
        final_score += normalized_weights.get('pattern', 0) * all_pattern_scores
        
        if 'ml_score' in result_df.columns:
            final_score += normalized_weights.get('ml', 0) * result_df['ml_score'].values
        
        result_df['anomaly_score'] = final_score
        
        # Classify anomalies (score > 0.7 = high, > 0.5 = medium, > 0.3 = low)
        result_df['anomaly_level'] = 'normal'
        result_df.loc[result_df['anomaly_score'] > 0.3, 'anomaly_level'] = 'low'
        result_df.loc[result_df['anomaly_score'] > 0.5, 'anomaly_level'] = 'medium'
        result_df.loc[result_df['anomaly_score'] > 0.7, 'anomaly_level'] = 'high'
        
        # Generate explanation for top anomalies
        print("   📝 Generating explanations...")
        result_df = self._generate_explanations(result_df)
        
        print(f"✅ Detection complete. Found {sum(result_df['anomaly_level'] != 'normal')} anomalies")
        
        return result_df
    
    def _generate_explanations(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate human-readable explanations for anomalies"""
        df = df.copy()
        df['explanation'] = ''
        
        for idx, row in df.iterrows():
            if row['anomaly_level'] == 'normal':
                continue
            
            reasons = []
            
            # Statistical reasons
            if 'statistical_score' in df.columns and row['statistical_score'] > 0.5:
                reasons.append(f"amount is unusual (score: {row['statistical_score']:.2f})")
            
            # Pattern reasons
            if 'duplicate_score' in df.columns and row['duplicate_score'] > 0.5:
                reasons.append("potential duplicate")
            
            if 'round_score' in df.columns and row['round_score'] > 0.5:
                reasons.append("suspicious round number")
            
            if 'timing_score' in df.columns and row['timing_score'] > 0.5:
                reasons.append(f"unusual timing ({row.get('timing_reasons', '')})")
            
            if 'vendor_pattern_score' in df.columns and row['vendor_pattern_score'] > 0.5:
                reasons.append("unusual for this vendor")
            
            # ML reasons
            if 'ml_score' in df.columns and row['ml_score'] > 0.7:
                reasons.append("AI-detected anomaly")
            
            if reasons:
                df.loc[idx, 'explanation'] = f"Anomaly detected: {', '.join(reasons)}"
        
        return df
    
    def get_top_anomalies(self, df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
        """Return top N anomalies by score"""
        if 'anomaly_score' not in df.columns:
            df = self.detect_anomalies(df)
        
        return df.nlargest(n, 'anomaly_score')
    
    def save_model(self, path: str):
        """Save ensemble model"""
        import joblib
        import os
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Save ML model separately
        ml_path = path.replace('.joblib', '_ml.joblib')
        self.ml_based.save_model(ml_path)
        
        # Save ensemble config
        ensemble_data = {
            'weights': self.weights,
            'is_trained': self.is_trained,
            'feature_columns': getattr(self, 'feature_columns', None)
        }
        joblib.dump(ensemble_data, path)
        
        print(f"✅ Ensemble model saved to {path}")
    
    def load_model(self, path: str):
        """Load ensemble model"""
        import joblib
        
        # Load ML model
        ml_path = path.replace('.joblib', '_ml.joblib')
        self.ml_based.load_model(ml_path)
        
        # Load ensemble config
        ensemble_data = joblib.load(path)
        self.weights = ensemble_data['weights']
        self.is_trained = ensemble_data['is_trained']
        if 'feature_columns' in ensemble_data:
            self.feature_columns = ensemble_data['feature_columns']
        
        print(f"✅ Ensemble model loaded from {path}")