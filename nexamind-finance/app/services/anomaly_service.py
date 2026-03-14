# app/services/anomaly_service.py
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from datetime import datetime
import joblib
import os
import sys
from pathlib import Path

# Add project root to path so we can import 'app' module
base_dir = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(base_dir))

from app.ml.anomaly.ensemble.anomaly_ensemble import EnsembleAnomalyDetector

class AnomalyDetectionService:
    """Service for anomaly detection"""
    
    def __init__(self, model_path: str = None):
        self.detector = EnsembleAnomalyDetector()
        self.model_path = model_path
        self.is_loaded = False
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def train(self, df: pd.DataFrame, feature_columns: List[str] = None, save_path: str = None):
        """Train the anomaly detector"""
        print("🎯 Training anomaly detection model...")
        
        results = self.detector.train(df, feature_columns)
        
        if save_path:
            self.detector.save_model(save_path)
            self.model_path = save_path
        
        self.is_loaded = True
        
        return results
    
    def detect(self, df: pd.DataFrame, 
               amount_col: str = 'amount',
               date_col: str = 'date',
               vendor_col: str = None,
               return_top_k: int = None) -> Dict[str, Any]:
        """
        Detect anomalies in transactions
        
        Args:
            df: DataFrame with transactions
            amount_col: Column name for amount
            date_col: Column name for date
            vendor_col: Column name for vendor
            return_top_k: Return only top K anomalies
            
        Returns:
            Dictionary with anomalies and metadata
        """
        print("🔍 Running anomaly detection...")
        
        # Run detection
        results_df = self.detector.detect_anomalies(
            df, 
            amount_col=amount_col,
            date_col=date_col,
            vendor_col=vendor_col
        )
        
        # Filter anomalies
        anomalies = results_df[results_df['anomaly_level'] != 'normal']
        
        if return_top_k:
            anomalies = anomalies.nlargest(return_top_k, 'anomaly_score')
        
        # Convert to dict for JSON response
        anomalies_list = []
        for _, row in anomalies.iterrows():
            anomaly_dict = row.to_dict()
            # Convert numpy types to Python types
            for key, value in anomaly_dict.items():
                if isinstance(value, (np.integer, np.floating)):
                    anomaly_dict[key] = float(value) if isinstance(value, np.floating) else int(value)
                elif isinstance(value, pd.Timestamp):
                    anomaly_dict[key] = value.isoformat()
            anomalies_list.append(anomaly_dict)
        
        # Summary statistics
        summary = {
            'total_transactions': len(df),
            'total_anomalies': len(anomalies),
            'anomaly_rate': float(len(anomalies) / len(df)) if len(df) > 0 else 0,
            'by_level': {
                'high': int(sum(anomalies['anomaly_level'] == 'high')),
                'medium': int(sum(anomalies['anomaly_level'] == 'medium')),
                'low': int(sum(anomalies['anomaly_level'] == 'low'))
            }
        }
        
        return {
            'anomalies': anomalies_list,
            'summary': summary,
            'detection_time': datetime.now().isoformat()
        }
    
    def detect_single_transaction(self, transaction: Dict, historical_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Detect if a single transaction is anomalous
        
        Args:
            transaction: Single transaction dict
            historical_df: Historical transactions for context
            
        Returns:
            Anomaly score and explanation
        """
        # Add transaction to historical data
        combined_df = pd.concat([historical_df, pd.DataFrame([transaction])], ignore_index=True)
        
        # Run detection
        results_df = self.detector.detect_anomalies(combined_df)
        
        # Get the last row (the new transaction)
        last_row = results_df.iloc[-1]
        
        return {
            'is_anomaly': last_row['anomaly_level'] != 'normal',
            'anomaly_level': last_row['anomaly_level'],
            'anomaly_score': float(last_row['anomaly_score']),
            'explanation': last_row['explanation'] if 'explanation' in last_row else '',
            'details': {
                'statistical_score': float(last_row.get('statistical_score', 0)),
                'pattern_scores': {
                    'duplicate': float(last_row.get('duplicate_score', 0)),
                    'round': float(last_row.get('round_score', 0)),
                    'timing': float(last_row.get('timing_score', 0)),
                    'vendor_pattern': float(last_row.get('vendor_pattern_score', 0))
                },
                'ml_score': float(last_row.get('ml_score', 0))
            }
        }
    
    def save_model(self, path: str):
        """Save model"""
        self.detector.save_model(path)
        self.model_path = path
    
    def load_model(self, path: str):
        """Load model"""
        self.detector.load_model(path)
        self.is_loaded = True