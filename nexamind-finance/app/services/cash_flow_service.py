# app/services/cash_flow_service.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import joblib
from typing import Dict, Any, List
import os
from pathlib import Path
import sys

# Add project root to path so we can import 'app' module for unpickling
base_dir = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(base_dir))

class CashFlowPredictionService:
    """Service for cash flow predictions"""
    
    def __init__(self, model_path: str = None, engineer_path: str = None):
        """Initialize with trained model"""
        if model_path is None:
            # Find latest model
            base_dir = Path(__file__).resolve().parent.parent.parent
            model_dir = base_dir / "models" / "saved"
            
            if not model_dir.exists():
                raise FileNotFoundError(f"Model directory not found: {model_dir}")
                
            model_files = [f for f in os.listdir(model_dir) if f.endswith('.joblib') and 'engineer' not in f]
            if not model_files:
                raise FileNotFoundError("No trained model found. Train a model first.")
            
            # Get latest model
            latest_model = sorted(model_files)[-1]
            model_path = str(model_dir / latest_model)
            
            # Corresponding engineer
            engineer_path = model_path.replace('.joblib', '_engineer.joblib')
        
        print(f"📂 Loading model from {model_path}")
        self.model_data = joblib.load(model_path)
        self.model = self.model_data['model']
        self.model_type = self.model_data['model_type']
        self.feature_columns = self.model_data['feature_columns']
        
        print(f"📂 Loading feature engineer from {engineer_path}")
        self.engineer = joblib.load(engineer_path)
    
    def prepare_prediction_data(self, historical_df: pd.DataFrame) -> pd.DataFrame:
        """Prepare data for prediction"""
        # Engineer features
        X, _ = self.engineer.prepare_features(historical_df)
        
        # Ensure we have the right columns
        missing_cols = set(self.feature_columns) - set(X.columns)
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        # Select only the columns the model expects
        X = X[self.feature_columns]
        
        return X
    
    def predict_future(self, historical_df: pd.DataFrame, days_ahead: List[int] = [30, 60, 90]) -> Dict[str, Any]:
        """
        Predict cash flow for multiple horizons
        
        Args:
            historical_df: Historical data
            days_ahead: List of forecast horizons
            
        Returns:
            Dictionary with predictions
        """
        results = {}
        
        for horizon in days_ahead:
            # Prepare features for this horizon
            X, y = self.engineer.prepare_features(
                historical_df, 
                forecast_horizon=horizon
            )
            
            # Make predictions
            if self.model_type == 'ensemble':
                predictions = self._predict_ensemble(X)
            elif self.model_type == 'prophet':
                # Prophet needs special handling
                predictions = self.model.predict(horizon)
            else:
                pred = self.model.predict(X[self.feature_columns])
                
                # Simple confidence intervals
                std_pred = np.std(pred) * 0.15
                
                predictions = {
                    'predictions': pred.tolist(),
                    'lower_bound': (pred - 1.96 * std_pred).tolist(),
                    'upper_bound': (pred + 1.96 * std_pred).tolist()
                }
            
            # Get the last prediction (most recent)
            if len(predictions['predictions']) > 0:
                last_idx = -1
                results[f'{horizon}_days'] = {
                    'predicted_cash': predictions['predictions'][last_idx],
                    'lower_bound': predictions['lower_bound'][last_idx],
                    'upper_bound': predictions['upper_bound'][last_idx],
                    'confidence_interval': (
                        predictions['upper_bound'][last_idx] - predictions['lower_bound'][last_idx]
                    ) / 2
                }
        
        # Add metadata
        results['metadata'] = {
            'model_type': self.model_type,
            'prediction_date': datetime.now().isoformat(),
            'historical_data_end': historical_df['date'].max() if 'date' in historical_df else None
        }
        
        return results
    
    def _predict_ensemble(self, X):
        """Ensemble prediction"""
        predictions = []
        for name, model in self.model.items():
            pred = model.predict(X[self.feature_columns])
            predictions.append(pred)
        
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        return {
            'predictions': mean_pred.tolist(),
            'lower_bound': (mean_pred - 1.96 * std_pred).tolist(),
            'upper_bound': (mean_pred + 1.96 * std_pred).tolist()
        }

# Test the service
if __name__ == "__main__":
    # Load some test data (relative to this file)
    base_dir = Path(__file__).resolve().parent.parent.parent
    data_path = base_dir / "app" / "data" / "raw" / "company_a.csv"
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found at: {data_path}")
        
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    
    # Initialize service
    service = CashFlowPredictionService()
    
    # Make predictions
    predictions = service.predict_future(df, days_ahead=[30, 60, 90])
    
    print("\n💰 CASH FLOW PREDICTIONS:")
    print("=" * 50)
    for horizon, pred in predictions.items():
        if horizon != 'metadata':
            print(f"\n📅 {horizon.upper()}:")
            print(f"   Predicted: ${pred['predicted_cash']:,.2f}")
            print(f"   Range: ${pred['lower_bound']:,.2f} - ${pred['upper_bound']:,.2f}")
            print(f"   ±${pred['confidence_interval']:,.2f}")
    
    print(f"\n📊 Model: {predictions['metadata']['model_type']}")
    print(f"📅 Prediction date: {predictions['metadata']['prediction_date']}")