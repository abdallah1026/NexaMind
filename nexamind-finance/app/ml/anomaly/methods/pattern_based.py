# app/ml/anomaly/methods/pattern_based.py
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from datetime import datetime, timedelta

class PatternAnomalyDetector:
    """Pattern-based anomaly detection (duplicates, round numbers, etc.)"""
    
    def __init__(self):
        self.patterns = {}
    
    def detect_duplicate_transactions(self, df: pd.DataFrame, 
                                       amount_col: str = 'amount',
                                       date_col: str = 'date',
                                       vendor_col: str = None,
                                       desc_col: str = None,
                                       time_window_days: int = 7) -> pd.DataFrame:
        """
        Detect potential duplicate transactions
        
        Looks for transactions with same amount, similar vendor, within time window
        """
        result_df = df.copy()
        result_df['duplicate_score'] = 0.0
        result_df['duplicate_group'] = None
        result_df['duplicate_reason'] = ''
        
        # Sort by date
        df_sorted = df.sort_values(date_col)
        
        duplicate_count = 0
        
        for i, row in df_sorted.iterrows():
            # Find potential duplicates within time window
            current_date = row[date_col]
            window_start = current_date - timedelta(days=time_window_days)
            
            # Filter potential duplicates
            potential = df_sorted[
                (df_sorted.index != i) &
                (df_sorted[date_col] >= window_start) &
                (df_sorted[date_col] <= current_date) &
                (df_sorted[amount_col] == row[amount_col])  # Same amount
            ]
            
            # Add vendor match if available
            if vendor_col and vendor_col in df.columns:
                potential = potential[potential[vendor_col] == row[vendor_col]]
            
            # Add description similarity if available
            if desc_col and desc_col in df.columns and len(potential) > 0:
                # Simple text similarity
                desc_similar = []
                for _, pot_row in potential.iterrows():
                    # Check if descriptions are similar (simplified)
                    if self._text_similarity(row[desc_col], pot_row[desc_col]) > 0.8:
                        desc_similar.append(True)
                    else:
                        desc_similar.append(False)
                
                if any(desc_similar):
                    potential = potential[desc_similar]
            
            if len(potential) > 0:
                duplicate_count += 1
                result_df.loc[i, 'duplicate_score'] = min(1.0, len(potential) * 0.5)
                result_df.loc[i, 'duplicate_group'] = f"dup_{duplicate_count}"
                result_df.loc[i, 'duplicate_reason'] = f"Same amount (${row[amount_col]}) within {time_window_days} days"
        
        return result_df
    
    def _text_similarity(self, text1: str, text2: str) -> float:
        """Simple text similarity (can be enhanced with NLP later)"""
        if not text1 or not text2:
            return 0.0
        
        # Convert to lowercase and split
        words1 = set(str(text1).lower().split())
        words2 = set(str(text2).lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        # Jaccard similarity
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0
    
    def detect_round_number_anomalies(self, df: pd.DataFrame, 
                                       amount_col: str = 'amount',
                                       threshold: float = 0.9) -> pd.DataFrame:
        """
        Detect transactions with suspiciously round numbers
        (potential fraud indicator)
        """
        result_df = df.copy()
        result_df['round_number_score'] = 0.0
        
        amounts = df[amount_col].values
        
        for i, amount in enumerate(amounts):
            score = 0.0
            
            # Check if amount is a round number (multiple of 100, 500, 1000)
            if amount % 1000 == 0:
                score = 1.0
            elif amount % 500 == 0:
                score = 0.8
            elif amount % 100 == 0:
                score = 0.6
            elif amount % 50 == 0:
                score = 0.4
            elif amount % 10 == 0:
                score = 0.2
            
            # Check if just below a round number (e.g., $999.99)
            if abs(amount - round(amount, -2)) < 0.01:
                # Already handled
                pass
            elif abs(amount - round(amount, -2) + 0.01) < 0.001:
                score = max(score, 0.5)  # Just below round number
            
            result_df.loc[df.index[i], 'round_number_score'] = score
        
        return result_df
    
    def detect_timing_anomalies(self, df: pd.DataFrame,
                                 date_col: str = 'date',
                                 hour_col: str = None,
                                 is_weekend: bool = True,
                                 is_after_hours: bool = True) -> pd.DataFrame:
        """
        Detect transactions at unusual times (weekends, after hours)
        """
        result_df = df.copy()
        result_df['timing_score'] = 0.0
        
        for i, row in df.iterrows():
            score = 0.0
            reasons = []
            
            # Check if weekend
            if pd.to_datetime(row[date_col]).weekday() >= 5:  # Saturday or Sunday
                score += 0.6
                reasons.append('weekend')
            
            # Check if after hours (if hour column available)
            if hour_col and hour_col in df.columns:
                hour = row[hour_col]
                if hour < 9 or hour > 17:  # Before 9 AM or after 5 PM
                    score += 0.4
                    reasons.append('after_hours')
            
            result_df.loc[df.index[i], 'timing_score'] = min(score, 1.0)
            result_df.loc[df.index[i], 'timing_reasons'] = ','.join(reasons) if reasons else ''
        
        return result_df
    
    def detect_vendor_pattern_anomalies(self, df: pd.DataFrame,
                                         vendor_col: str = 'vendor',
                                         amount_col: str = 'amount',
                                         date_col: str = 'date') -> pd.DataFrame:
        """
        Detect unusual patterns per vendor
        """
        result_df = df.copy()
        result_df['vendor_pattern_score'] = 0.0
        
        if vendor_col not in df.columns:
            return result_df
        
        # Calculate vendor statistics
        vendor_stats = {}
        for vendor in df[vendor_col].unique():
            vendor_data = df[df[vendor_col] == vendor]
            if len(vendor_data) > 5:
                mean_amount = vendor_data[amount_col].mean()
                std_amount = vendor_data[amount_col].std()
                vendor_stats[vendor] = {
                    'mean': mean_amount,
                    'std': std_amount,
                    'count': len(vendor_data),
                    'typical_days': vendor_data[date_col].dt.dayofweek.value_counts().to_dict()
                }
        
        # Score each transaction
        for i, row in df.iterrows():
            vendor = row[vendor_col]
            if vendor in vendor_stats:
                stats = vendor_stats[vendor]
                
                # Amount deviation
                if stats['std'] > 0:
                    z_score = abs(row[amount_col] - stats['mean']) / stats['std']
                    if z_score > 3:
                        result_df.loc[df.index[i], 'vendor_pattern_score'] = min(1.0, z_score / 5)
        
        return result_df