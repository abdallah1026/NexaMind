# app/ml/models/cash_flow_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
from datetime import datetime
from prophet import Prophet
from typing import Dict, Tuple, Any, Optional

class CashFlowForecastModel:
    """Cash Flow Forecasting Model"""
    
    def __init__(self, model_type: str = 'ensemble'):
        """
        Initialize the model
        
        Args:
            model_type: 'prophet', 'random_forest', 'gradient_boosting', 'ensemble'
        """
        self.model_type = model_type
        self.model = None
        self.feature_engineer = None
        self.feature_columns = None
        self.training_date = None
        self.metrics = {}
        
    def _create_model(self):
        """Create the underlying ML model"""
        if self.model_type == 'random_forest':
            return RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == 'gradient_boosting':
            return GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        elif self.model_type == 'linear':
            return LinearRegression()
        elif self.model_type == 'ensemble':
            # We'll handle ensemble separately
            return None
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X: pd.DataFrame, y: pd.Series, validation_split: float = 0.2) -> Dict[str, float]:
        """
        Train the model
        
        Args:
            X: Feature matrix
            y: Target values
            validation_split: Portion of data to use for validation
            
        Returns:
            Dictionary of metrics
        """
        # Store feature columns
        self.feature_columns = X.columns.tolist()
        
        if self.model_type == 'prophet':
            return self._train_prophet(X, y)
        elif self.model_type == 'ensemble':
            return self._train_ensemble(X, y, validation_split)
        else:
            return self._train_sklearn(X, y, validation_split)
    
    def _train_sklearn(self, X: pd.DataFrame, y: pd.Series, validation_split: float) -> Dict[str, float]:
        """Train sklearn-based models"""
        # Split data (time-series aware)
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
        
        # Create and train model
        self.model = self._create_model()
        self.model.fit(X_train, y_train)
        
        # Predictions
        y_pred_train = self.model.predict(X_train)
        y_pred_val = self.model.predict(X_val)
        
        # Calculate metrics
        self.metrics = {
            'train_mae': mean_absolute_error(y_train, y_pred_train),
            'val_mae': mean_absolute_error(y_val, y_pred_val),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred_val)),
            'train_r2': r2_score(y_train, y_pred_train),
            'val_r2': r2_score(y_val, y_pred_val),
            'train_samples': len(X_train),
            'val_samples': len(X_val)
        }
        
        self.training_date = datetime.now()
        return self.metrics
    
    def _train_ensemble(self, X: pd.DataFrame, y: pd.Series, validation_split: float) -> Dict[str, float]:
        """Train ensemble of models"""
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
        
        # Train multiple models
        models = {
            'random_forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
            'gradient_boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
            'linear': LinearRegression()
        }
        
        self.model = {}
        predictions_val = []
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            self.model[name] = model
            pred_val = model.predict(X_val)
            predictions_val.append(pred_val)
        
        # Average predictions
        y_pred_val = np.mean(predictions_val, axis=0)
        
        # Calculate metrics
        self.metrics = {
            'val_mae': mean_absolute_error(y_val, y_pred_val),
            'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred_val)),
            'val_r2': r2_score(y_val, y_pred_val),
            'train_samples': len(X_train),
            'val_samples': len(X_val)
        }
        
        self.training_date = datetime.now()
        return self.metrics
    
    def _train_prophet(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Train Prophet model (needs different data format)"""
        # Prophet requires ds and y columns
        prophet_df = pd.DataFrame({
            'ds': X.index if isinstance(X.index, pd.DatetimeIndex) else range(len(X)),
            'y': y.values
        })
        
        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            changepoint_prior_scale=0.05
        )
        
        self.model.fit(prophet_df)
        
        # Make future predictions for validation
        future = self.model.make_future_dataframe(periods=30)
        forecast = self.model.predict(future)
        
        self.metrics = {
            'train_samples': len(X),
            'model_type': 'prophet'
        }
        
        self.training_date = datetime.now()
        return self.metrics
    
    def predict(self, X: pd.DataFrame, horizon_days: int = 30) -> Dict[str, Any]:
        """
        Make predictions
        
        Args:
            X: Feature matrix for prediction
            horizon_days: Not used for sklearn models, kept for API consistency
            
        Returns:
            Dictionary with predictions and metadata
        """
        if self.model_type == 'prophet':
            return self._predict_prophet(horizon_days)
        elif self.model_type == 'ensemble':
            return self._predict_ensemble(X)
        else:
            return self._predict_sklearn(X)
    
    def _predict_sklearn(self, X: pd.DataFrame) -> Dict[str, Any]:
        """Predict with sklearn model"""
        predictions = self.model.predict(X)
        
        # Calculate confidence intervals (simplified)
        # In production, you'd use more sophisticated methods
        std_pred = np.std(predictions) * 0.1  # Simplified
        
        return {
            'predictions': predictions.tolist(),
            'lower_bound': (predictions - 1.96 * std_pred).tolist(),
            'upper_bound': (predictions + 1.96 * std_pred).tolist(),
            'model_type': self.model_type,
            'features_used': self.feature_columns
        }
    
    def _predict_ensemble(self, X: pd.DataFrame) -> Dict[str, Any]:
        """Predict with ensemble"""
        predictions = []
        for name, model in self.model.items():
            pred = model.predict(X)
            predictions.append(pred)
        
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        return {
            'predictions': mean_pred.tolist(),
            'lower_bound': (mean_pred - 1.96 * std_pred).tolist(),
            'upper_bound': (mean_pred + 1.96 * std_pred).tolist(),
            'individual_predictions': {
                name: pred.tolist() for name, pred in zip(self.model.keys(), predictions)
            },
            'model_type': 'ensemble',
            'features_used': self.feature_columns
        }
    
    def _predict_prophet(self, horizon_days: int) -> Dict[str, Any]:
        """Predict with Prophet"""
        future = self.model.make_future_dataframe(periods=horizon_days)
        forecast = self.model.predict(future)
        
        # Get the forecast for the future period only
        future_forecast = forecast.tail(horizon_days)
        
        return {
            'predictions': future_forecast['yhat'].tolist(),
            'lower_bound': future_forecast['yhat_lower'].tolist(),
            'upper_bound': future_forecast['yhat_upper'].tolist(),
            'dates': future_forecast['ds'].dt.strftime('%Y-%m-%d').tolist(),
            'model_type': 'prophet'
        }
    
    def save(self, filepath: str):
        """Save model to disk"""
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'feature_columns': self.feature_columns,
            'metrics': self.metrics,
            'training_date': self.training_date
        }
        
        joblib.dump(model_data, filepath)
        print(f"✅ Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load model from disk"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.model_type = model_data['model_type']
        self.feature_columns = model_data['feature_columns']
        self.metrics = model_data['metrics']
        self.training_date = model_data['training_date']
        print(f"✅ Model loaded from {filepath}")