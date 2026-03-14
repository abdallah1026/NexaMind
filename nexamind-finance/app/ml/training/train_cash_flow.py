# app/ml/training/train_cash_flow.py
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from app.ml.features.cash_flow_features import CashFlowFeatureEngineer
from app.ml.models.cash_flow_model import CashFlowForecastModel
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

def load_and_prepare_data(filepath: str) -> pd.DataFrame:
    """Load and prepare data for training"""
    print(f"📂 Loading data from {filepath}")
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    
    print(f"   Data shape: {df.shape}")
    print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
    
    return df

def train_cash_flow_model(data_file: str, model_type: str = 'ensemble', 
                          forecast_horizon: int = 30, save_path: str = None):
    """
    Train cash flow forecast model
    
    Args:
        data_file: Path to CSV data file
        model_type: Type of model to train
        forecast_horizon: Days ahead to predict
        save_path: Where to save the model
    """
    print("=" * 60)
    print("💰 CASH FLOW FORECAST MODEL TRAINING")
    print("=" * 60)
    
    # Load data
    df = load_and_prepare_data(data_file)
    
    # Prepare features
    print("\n🔧 Engineering features...")
    engineer = CashFlowFeatureEngineer()
    X, y = engineer.prepare_features(
        df, 
        target_column='cash_balance',
        forecast_horizon=forecast_horizon
    )
    
    print(f"   Features created: {X.shape[1]}")
    print(f"   Training samples: {X.shape[0]}")
    print(f"   Feature examples: {X.columns[:5].tolist()}...")
    
    # Create and train model
    print(f"\n🤖 Training {model_type} model...")
    model = CashFlowForecastModel(model_type=model_type)
    metrics = model.train(X, y, validation_split=0.2)
    
    # Print metrics
    print("\n📊 Training Metrics:")
    for key, value in metrics.items():
        print(f"   {key}: {value:.4f}" if isinstance(value, float) else f"   {key}: {value}")
    
    # Feature importance (if available)
    if model_type in ['random_forest', 'gradient_boosting'] and hasattr(model.model, 'feature_importances_'):
        print("\n🔍 Top 10 Feature Importances:")
        importances = model.model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]
        for i, idx in enumerate(indices):
            print(f"   {i+1}. {X.columns[idx]}: {importances[idx]:.4f}")
    
    # Save model
    if save_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = f"models/saved/cash_flow_{model_type}_{timestamp}.joblib"
    
    model.save(save_path)
    
    # Also save the feature engineer
    engineer_path = save_path.replace('.joblib', '_engineer.joblib')
    import joblib
    joblib.dump(engineer, engineer_path)
    print(f"✅ Feature engineer saved to {engineer_path}")
    
    print("\n✅ Training complete!")
    return model, engineer

def plot_predictions(model, engineer, df, forecast_horizon=30):
    """Plot actual vs predicted values"""
    # Prepare features
    X, y = engineer.prepare_features(df, forecast_horizon=forecast_horizon)
    
    # Make predictions
    if model.model_type == 'prophet':
        # Prophet handles differently
        print("Prophet plotting not implemented in this example")
        return
    
    predictions = model.predict(X)
    
    # Plot
    plt.figure(figsize=(12, 6))
    
    # Use last 200 days for clarity
    plot_days = min(200, len(y))
    
    actual = y.values[-plot_days:]
    pred = np.array(predictions['predictions'])[-plot_days:]
    lower = np.array(predictions['lower_bound'])[-plot_days:]
    upper = np.array(predictions['upper_bound'])[-plot_days:]
    
    plt.plot(range(plot_days), actual, label='Actual', color='blue', linewidth=2)
    plt.plot(range(plot_days), pred, label='Predicted', color='red', linestyle='--', linewidth=2)
    plt.fill_between(range(plot_days), lower, upper, color='red', alpha=0.2, label='95% Confidence')
    
    plt.xlabel('Days')
    plt.ylabel('Cash Balance ($)')
    plt.title(f'Cash Flow Forecast - {model.model_type.upper()} Model')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save plot
    plt.savefig('models/saved/predictions_plot.png')
    print("✅ Plot saved to models/saved/predictions_plot.png")
    plt.show()

if __name__ == "__main__":
    # Path to your synthetic data
    data_path = "app/data/raw/company_a.csv"
    
    # Train model
    model, engineer = train_cash_flow_model(
        data_file=data_path,
        model_type='ensemble',  # Try 'random_forest', 'gradient_boosting', 'prophet', or 'ensemble'
        forecast_horizon=30
    )
    
    # Load data for plotting
    df = load_and_prepare_data(data_path)
    
    # Plot predictions
    plot_predictions(model, engineer, df, forecast_horizon=30)