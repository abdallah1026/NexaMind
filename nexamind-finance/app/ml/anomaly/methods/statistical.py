# app/ml/anomaly/methods/statistical.py
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from scipy import stats

class StatisticalAnomalyDetector:
    """Statistical methods for anomaly detection"""
    
    def __init__(self, threshold: float = 3.0):
        self.threshold = threshold
        self.stats = {}
    
    def z_score_method(self, data: np.ndarray, column_name: str = None) -> Tuple[np.ndarray, Dict]:
        """
        Detect anomalies using Z-Score method
        Returns: (anomaly_scores, metadata)
        """
        mean = np.mean(data)
        std = np.std(data)
        
        if std == 0:
            z_scores = np.zeros_like(data)
        else:
            z_scores = np.abs((data - mean) / std)
        
        anomalies = z_scores > self.threshold
        
        metadata = {
            'method': 'z_score',
            'mean': float(mean),
            'std': float(std),
            'threshold': self.threshold,
            'anomaly_count': int(np.sum(anomalies)),
            'max_z_score': float(np.max(z_scores))
        }
        
        if column_name:
            metadata['column'] = column_name
        
        return anomalies, metadata
    
    def iqr_method(self, data: np.ndarray, column_name: str = None, multiplier: float = 1.5) -> Tuple[np.ndarray, Dict]:
        """
        Detect anomalies using Interquartile Range (IQR) method
        """
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        
        lower_bound = q1 - multiplier * iqr
        upper_bound = q3 + multiplier * iqr
        
        anomalies = (data < lower_bound) | (data > upper_bound)
        
        # Calculate anomaly score (0-1) based on distance from bounds
        scores = np.zeros_like(data, dtype=float)
        for i, val in enumerate(data):
            if val < lower_bound:
                scores[i] = min(1.0, (lower_bound - val) / (iqr + 1e-6))
            elif val > upper_bound:
                scores[i] = min(1.0, (val - upper_bound) / (iqr + 1e-6))
        
        metadata = {
            'method': 'iqr',
            'q1': float(q1),
            'q3': float(q3),
            'iqr': float(iqr),
            'lower_bound': float(lower_bound),
            'upper_bound': float(upper_bound),
            'multiplier': multiplier,
            'anomaly_count': int(np.sum(anomalies))
        }
        
        if column_name:
            metadata['column'] = column_name
        
        return scores, metadata
    
    def mad_method(self, data: np.ndarray, column_name: str = None, threshold: float = 3.5) -> Tuple[np.ndarray, Dict]:
        """
        Detect anomalies using Median Absolute Deviation (MAD) method
        More robust than Z-Score for non-normal distributions
        """
        median = np.median(data)
        mad = np.median(np.abs(data - median))
        
        if mad == 0:
            modified_z_scores = np.zeros_like(data)
        else:
            modified_z_scores = 0.6745 * (data - median) / mad
        
        anomalies = np.abs(modified_z_scores) > threshold
        
        metadata = {
            'method': 'mad',
            'median': float(median),
            'mad': float(mad),
            'threshold': threshold,
            'anomaly_count': int(np.sum(anomalies))
        }
        
        if column_name:
            metadata['column'] = column_name
        
        return anomalies, metadata
    
    def detect_amount_anomalies(self, df: pd.DataFrame, amount_column: str = 'amount', 
                                 group_by: List[str] = None) -> pd.DataFrame:
        """
        Detect anomalies in transaction amounts, optionally grouped
        """
        result_df = df.copy()
        result_df['anomaly_score'] = 0.0
        result_df['anomaly_methods'] = ''
        
        if group_by:
            # Detect anomalies within each group
            for name, group in df.groupby(group_by):
                if len(group) > 5:  # Need enough data
                    amounts = group[amount_column].values
                    
                    # Apply multiple methods
                    z_anomalies, z_meta = self.z_score_method(amounts)
                    iqr_scores, iqr_meta = self.iqr_method(amounts)
                    
                    # Combine scores
                    indices = group.index
                    result_df.loc[indices, 'anomaly_score'] += iqr_scores * 0.7  # Weight IQR more
                    result_df.loc[indices, 'anomaly_score'] += z_anomalies.astype(float) * 0.3
                    
                    # Mark which methods flagged
                    for idx, (z_flag, iqr_score) in enumerate(zip(z_anomalies, iqr_scores)):
                        methods = []
                        if z_flag:
                            methods.append('z_score')
                        if iqr_score > 0.5:
                            methods.append('iqr')
                        result_df.loc[indices[idx], 'anomaly_methods'] = ','.join(methods)
        else:
            # Global detection
            amounts = df[amount_column].values
            z_anomalies, z_meta = self.z_score_method(amounts)
            iqr_scores, iqr_meta = self.iqr_method(amounts)
            
            result_df['anomaly_score'] = iqr_scores * 0.7 + z_anomalies.astype(float) * 0.3
            
            for idx, (z_flag, iqr_score) in enumerate(zip(z_anomalies, iqr_scores)):
                methods = []
                if z_flag:
                    methods.append('z_score')
                if iqr_score > 0.5:
                    methods.append('iqr')
                result_df.loc[df.index[idx], 'anomaly_methods'] = ','.join(methods)
        
        return result_df