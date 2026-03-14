# app/ml/anomaly/methods/ml_based.py
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from typing import Dict, List, Tuple, Optional
import joblib
import os

class MLAnomalyDetector:
    """Machine Learning methods for anomaly detection"""
    
    def __init__(self, contamination: float = 0.1, random_state: int = 42):
        self.contamination = contamination
        self.random_state = random_state
        self.models = {}
        self.scalers = {}
        self.is_trained = False
    
    def prepare_features(self, df: pd.DataFrame, feature_columns: List[str]) -> np.ndarray:
        """Prepare features for ML models"""
        return df[feature_columns].values
    
    def train_isolation_forest(self, X: np.ndarray, model_name: str = 'isolation_forest') -> Dict:
        """
        Train Isolation Forest for anomaly detection
        """
        model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=100,
            max_samples='auto'
        )
        
        model.fit(X)
        self.models[model_name] = model
        
        # Get anomaly scores (-1 for anomalies, 1 for normal)
        predictions = model.predict(X)
        scores = model.score_samples(X)
        
        # Normalize scores to 0-1 (higher = more anomalous)
        normalized_scores = 1 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)
        
        metadata = {
            'model_name': model_name,
            'contamination': self.contamination,
            'n_estimators': 100,
            'anomaly_count': int(np.sum(predictions == -1)),
            'anomaly_rate': float(np.mean(predictions == -1))
        }
        
        self.is_trained = True
        return {
            'predictions': predictions,
            'scores': normalized_scores,
            'metadata': metadata
        }
    
    def detect_with_isolation_forest(self, X: np.ndarray, model_name: str = 'isolation_forest') -> Dict:
        """
        Use trained Isolation Forest for detection
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        model = self.models[model_name]
        
        predictions = model.predict(X)
        scores = model.score_samples(X)
        
        # Normalize scores
        normalized_scores = 1 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)
        
        return {
            'predictions': predictions,
            'scores': normalized_scores,
            'metadata': {
                'model_name': model_name,
                'anomaly_count': int(np.sum(predictions == -1))
            }
        }
    
    def create_autoencoder_features(self, df: pd.DataFrame, 
                                    categorical_columns: List[str] = None,
                                    numerical_columns: List[str] = None) -> np.ndarray:
        """
        Create features for autoencoder (simplified - just return numerical features)
        In production, you'd use a proper autoencoder with TensorFlow/PyTorch
        """
        if numerical_columns:
            return df[numerical_columns].values
        else:
            # Use all numeric columns
            numeric_df = df.select_dtypes(include=[np.number])
            return numeric_df.values
    
    def save_model(self, path: str):
        """Save trained models"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model_data = {
            'models': self.models,
            'scalers': self.scalers,
            'contamination': self.contamination,
            'random_state': self.random_state,
            'is_trained': self.is_trained
        }
        joblib.dump(model_data, path)
        print(f"✅ ML Anomaly Detector saved to {path}")
    
    def load_model(self, path: str):
        """Load trained models"""
        model_data = joblib.load(path)
        self.models = model_data['models']
        self.scalers = model_data['scalers']
        self.contamination = model_data['contamination']
        self.random_state = model_data['random_state']
        self.is_trained = model_data['is_trained']
        print(f"✅ ML Anomaly Detector loaded from {path}")