# app/ml/features/cash_flow_features.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Tuple, Dict, List

class CashFlowFeatureEngineer:
    """Prepare features for cash flow forecasting"""
    
    def __init__(self):
        self.feature_columns = None
    
    def create_lag_features(self, df: pd.DataFrame, columns: List[str], lags: List[int]) -> pd.DataFrame:
        """Create lag features for time series"""
        df = df.copy()
        for col in columns:
            for lag in lags:
                df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        return df
    
    def create_rolling_features(self, df: pd.DataFrame, columns: List[str], windows: List[int]) -> pd.DataFrame:
        """Create rolling statistics"""
        df = df.copy()
        for col in columns:
            for window in windows:
                df[f'{col}_rolling_mean_{window}'] = df[col].rolling(window=window).mean()
                df[f'{col}_rolling_std_{window}'] = df[col].rolling(window=window).std()
                df[f'{col}_rolling_min_{window}'] = df[col].rolling(window=window).min()
                df[f'{col}_rolling_max_{window}'] = df[col].rolling(window=window).max()
        return df
    
    def create_date_features(self, df: pd.DataFrame, date_column: str = 'date') -> pd.DataFrame:
        """Extract date-based features"""
        df = df.copy()
        df['day_of_week'] = pd.to_datetime(df[date_column]).dt.dayofweek
        df['day_of_month'] = pd.to_datetime(df[date_column]).dt.day
        df['month'] = pd.to_datetime(df[date_column]).dt.month
        df['quarter'] = pd.to_datetime(df[date_column]).dt.quarter
        df['year'] = pd.to_datetime(df[date_column]).dt.year
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_month_end'] = pd.to_datetime(df[date_column]).dt.is_month_end.astype(int)
        df['is_quarter_end'] = pd.to_datetime(df[date_column]).dt.is_quarter_end.astype(int)
        df['is_year_end'] = pd.to_datetime(df[date_column]).dt.is_year_end.astype(int)
        return df
    
    def create_ratio_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create financial ratios"""
        df = df.copy()
        # Avoid division by zero
        df['revenue_to_expense'] = df['revenue'] / (df['expenses'] + 1e-6)
        df['cash_to_revenue'] = df['cash_balance'] / (df['revenue'] + 1e-6)
        df['ar_to_revenue'] = df['accounts_receivable'] / (df['revenue'].rolling(30).mean() + 1e-6)
        df['ap_to_expense'] = df['accounts_payable'] / (df['expenses'].rolling(30).mean() + 1e-6)
        return df
    
    def prepare_features(self, df: pd.DataFrame, target_column: str = 'cash_balance', 
                         forecast_horizon: int = 30) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features for training
        
        Args:
            df: DataFrame with columns: date, cash_balance, revenue, expenses, 
                accounts_receivable, accounts_payable
            target_column: Column to predict
            forecast_horizon: Days ahead to predict
            
        Returns:
            X: Feature matrix
            y: Target values (cash_balance shifted forward)
        """
        df = df.copy()
        df = df.sort_values('date')
        
        # Create date features
        df = self.create_date_features(df)
        
        # Create lag features for important columns
        lag_cols = ['cash_balance', 'revenue', 'expenses', 'accounts_receivable', 'accounts_payable']
        df = self.create_lag_features(df, lag_cols, [1, 2, 3, 7, 14, 30])
        
        # Create rolling features
        df = self.create_rolling_features(df, lag_cols, [7, 14, 30])
        
        # Create ratio features
        df = self.create_ratio_features(df)
        
        # Create target (shift forward)
        df['target'] = df[target_column].shift(-forecast_horizon)
        
        # Remove rows with NaN (from lags and shifting)
        df_clean = df.dropna()
        
        # Define feature columns (exclude non-features)
        exclude_cols = ['date', target_column, 'target']
        feature_cols = [col for col in df_clean.columns if col not in exclude_cols]
        self.feature_columns = feature_cols
        
        X = df_clean[feature_cols]
        y = df_clean['target']
        
        return X, y
    
    def get_feature_names(self) -> List[str]:
        """Return feature names used in training"""
        return self.feature_columns