# app/ml/budget/analysis/root_cause.py
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime, timedelta

class RootCauseAnalyzer:
    """Analyze root causes of budget variances"""
    
    def __init__(self):
        self.cause_patterns = {
            'seasonal': {
                'keywords': ['holiday', 'summer', 'winter', 'season', 'q4', 'q1'],
                'weight': 0.7
            },
            'one_time': {
                'keywords': ['one-time', 'special', 'event', 'project', 'emergency'],
                'weight': 0.8
            },
            'volume': {
                'keywords': ['volume', 'quantity', 'units', 'sales volume'],
                'weight': 0.6
            },
            'price': {
                'keywords': ['price', 'rate', 'cost increase', 'inflation'],
                'weight': 0.6
            },
            'timing': {
                'keywords': ['timing', 'delay', 'early', 'late', 'accelerated'],
                'weight': 0.5
            }
        }
    
    def analyze_variance(self, account_name: str, variance_amount: float,
                         variance_percentage: float, historical_data: pd.DataFrame = None,
                         transaction_details: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Analyze root cause of variance
        
        Args:
            account_name: Name of the account
            variance_amount: Amount of variance
            variance_percentage: Percentage variance
            historical_data: Historical actuals for comparison
            transaction_details: Detailed transactions for analysis
            
        Returns:
            Dictionary with root cause analysis
        """
        causes = []
        confidence_scores = []
        
        # 1. Check if it's a one-time event
        one_time_score = self._check_one_time_event(variance_percentage, variance_amount)
        if one_time_score > 0.5:
            causes.append({
                'cause': 'one_time_event',
                'description': 'Likely a one-time or non-recurring event',
                'confidence': one_time_score
            })
        
        # 2. Check seasonal pattern
        if historical_data is not None:
            seasonal_score = self._check_seasonality(account_name, historical_data)
            if seasonal_score > 0.5:
                causes.append({
                    'cause': 'seasonal',
                    'description': 'Seasonal variation consistent with historical patterns',
                    'confidence': seasonal_score
                })
        
        # 3. Check volume vs price (if transaction details available)
        if transaction_details is not None:
            volume_price = self._analyze_volume_price(transaction_details)
            if volume_price:
                causes.append(volume_price)
        
        # 4. Check for timing differences
        timing_score = self._check_timing(variance_percentage, variance_amount)
        if timing_score > 0.5:
            causes.append({
                'cause': 'timing_difference',
                'description': 'May be timing difference - check if transaction posted in wrong period',
                'confidence': timing_score
            })
        
        # 5. Check description for keywords (if available)
        if account_name:
            keyword_causes = self._check_keywords(account_name)
            causes.extend(keyword_causes)
        
        # Rank causes by confidence
        causes = sorted(causes, key=lambda x: x['confidence'], reverse=True)
        
        # Generate summary
        summary = self._generate_summary(causes, variance_amount, variance_percentage)
        
        return {
            'primary_cause': causes[0] if causes else None,
            'all_causes': causes,
            'summary': summary,
            'requires_investigation': len(causes) == 0 or causes[0]['confidence'] < 0.6
        }
    
    def _check_one_time_event(self, variance_percentage: float, 
                               variance_amount: float) -> float:
        """Check if variance looks like one-time event"""
        score = 0.0
        
        # Large percentage variance suggests one-time
        if abs(variance_percentage) > 50:
            score += 0.4
        elif abs(variance_percentage) > 30:
            score += 0.2
        
        # Large absolute amount suggests one-time
        if abs(variance_amount) > 100000:
            score += 0.3
        elif abs(variance_amount) > 50000:
            score += 0.15
        
        return min(score, 1.0)
    
    def _check_seasonality(self, account_name: str, 
                           historical_data: pd.DataFrame) -> float:
        """Check if variance matches seasonal pattern"""
        # Simplified - in production, use time series decomposition
        score = 0.0
        
        seasonal_keywords = ['holiday', 'summer', 'winter', 'q4', 'christmas']
        for keyword in seasonal_keywords:
            if keyword.lower() in account_name.lower():
                score += 0.3
        
        return min(score, 1.0)
    
    def _analyze_volume_price(self, transactions: pd.DataFrame) -> Optional[Dict]:
        """Analyze if variance is due to volume or price"""
        if 'quantity' not in transactions.columns or 'unit_price' not in transactions.columns:
            return None
        
        # Calculate average quantity and price
        avg_quantity = transactions['quantity'].mean()
        avg_price = transactions['unit_price'].mean()
        
        # Compare with historical (simplified)
        quantity_score = 0.5  # Placeholder
        price_score = 0.5     # Placeholder
        
        if quantity_score > price_score:
            return {
                'cause': 'volume_driven',
                'description': 'Variance primarily driven by change in transaction volume',
                'confidence': quantity_score
            }
        else:
            return {
                'cause': 'price_driven',
                'description': 'Variance primarily driven by change in unit price',
                'confidence': price_score
            }
    
    def _check_timing(self, variance_percentage: float, 
                      variance_amount: float) -> float:
        """Check if variance might be timing-related"""
        score = 0.0
        
        # Moderate variances often timing
        if 10 < abs(variance_percentage) < 30:
            score += 0.4
        
        # If variance reverses next month, likely timing
        # Would need sequential data to check this
        
        return score
    
    def _check_keywords(self, text: str) -> List[Dict]:
        """Check text for cause-related keywords"""
        causes = []
        text_lower = text.lower()
        
        for cause, pattern in self.cause_patterns.items():
            for keyword in pattern['keywords']:
                if keyword in text_lower:
                    causes.append({
                        'cause': cause,
                        'description': f"Keyword '{keyword}' suggests {cause} cause",
                        'confidence': pattern['weight']
                    })
                    break
        
        return causes
    
    def _generate_summary(self, causes: List[Dict], variance_amount: float,
                          variance_percentage: float) -> str:
        """Generate human-readable summary"""
        if not causes:
            return f"Variance of {variance_percentage:.1f}% (${variance_amount:,.2f}) requires investigation - no clear cause identified."
        
        primary = causes[0]
        direction = "higher" if variance_amount > 0 else "lower"
        
        if primary['confidence'] > 0.7:
            return f"Variance of {variance_percentage:.1f}% (${variance_amount:,.2f}) is {direction} than budget, primarily due to {primary['cause'].replace('_', ' ')}."
        else:
            return f"Variance of {variance_percentage:.1f}% (${variance_amount:,.2f}) is {direction} than budget. Possible causes: {', '.join([c['cause'] for c in causes[:2]])}. Further investigation recommended."