# app/ml/budget/calculators/variance_calculator.py
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime, timedelta
from enum import Enum

class VarianceType(Enum):
    """Types of variances"""
    FAVORABLE = "favorable"
    UNFAVORABLE = "unfavorable"
    NEUTRAL = "neutral"

class VarianceSeverity(Enum):
    """Severity levels"""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NORMAL = "normal"

class BudgetVarianceCalculator:
    """Calculate budget variances"""
    
    def __init__(self, revenue_account_types: List[str] = None, 
                 expense_account_types: List[str] = None):
        self.revenue_account_types = revenue_account_types or ['Revenue', 'Income']
        self.expense_account_types = expense_account_types or ['Expense', 'Cost']
        
        # Default thresholds
        self.thresholds = {
            'critical': {'percentage': 20, 'amount': 100000},
            'high': {'percentage': 15, 'amount': 50000},
            'medium': {'percentage': 10, 'amount': 25000},
            'low': {'percentage': 5, 'amount': 10000}
        }
    
    def calculate_variance(self, budget_amount: float, actual_amount: float, 
                          account_type: str = None) -> Dict[str, Any]:
        """
        Calculate variance between budget and actual
        
        Args:
            budget_amount: Budgeted amount
            actual_amount: Actual amount
            account_type: Type of account (for determining favorable/unfavorable)
            
        Returns:
            Dictionary with variance details
        """
        variance_amount = actual_amount - budget_amount
        
        # Avoid division by zero
        if budget_amount == 0:
            variance_percentage = 100 if actual_amount != 0 else 0
        else:
            variance_percentage = (variance_amount / abs(budget_amount)) * 100
        
        # Determine if variance is favorable or unfavorable
        variance_type = self._determine_variance_type(
            variance_amount, account_type
        )
        
        # Determine severity
        severity = self._determine_severity(
            abs(variance_amount), abs(variance_percentage)
        )
        
        return {
            'budget_amount': budget_amount,
            'actual_amount': actual_amount,
            'variance_amount': variance_amount,
            'variance_percentage': variance_percentage,
            'variance_type': variance_type.value,
            'severity': severity.value if severity != VarianceSeverity.NORMAL else 'normal',
            'is_significant': severity != VarianceSeverity.NORMAL
        }
    
    def _determine_variance_type(self, variance_amount: float, 
                                 account_type: str = None) -> VarianceType:
        """
        Determine if variance is favorable or unfavorable
        
        For revenue accounts: positive variance = favorable
        For expense accounts: negative variance = favorable
        """
        if variance_amount == 0:
            return VarianceType.NEUTRAL
        
        if account_type in self.revenue_account_types:
            # Revenue: more is better
            return VarianceType.FAVORABLE if variance_amount > 0 else VarianceType.UNFAVORABLE
        elif account_type in self.expense_account_types:
            # Expense: less is better
            return VarianceType.FAVORABLE if variance_amount < 0 else VarianceType.UNFAVORABLE
        else:
            # Default: treat positive as unfavorable (conservative)
            return VarianceType.UNFAVORABLE if variance_amount > 0 else VarianceType.FAVORABLE
    
    def _determine_severity(self, abs_amount: float, abs_percentage: float) -> VarianceSeverity:
        """Determine severity based on thresholds"""
        
        if abs_percentage >= self.thresholds['critical']['percentage'] or \
           abs_amount >= self.thresholds['critical']['amount']:
            return VarianceSeverity.CRITICAL
        elif abs_percentage >= self.thresholds['high']['percentage'] or \
             abs_amount >= self.thresholds['high']['amount']:
            return VarianceSeverity.HIGH
        elif abs_percentage >= self.thresholds['medium']['percentage'] or \
             abs_amount >= self.thresholds['medium']['amount']:
            return VarianceSeverity.MEDIUM
        elif abs_percentage >= self.thresholds['low']['percentage'] or \
             abs_amount >= self.thresholds['low']['amount']:
            return VarianceSeverity.LOW
        else:
            return VarianceSeverity.NORMAL
    
    def set_thresholds(self, severity_level: str, percentage: float = None, 
                       amount: float = None):
        """Customize threshold values"""
        if severity_level in self.thresholds:
            if percentage is not None:
                self.thresholds[severity_level]['percentage'] = percentage
            if amount is not None:
                self.thresholds[severity_level]['amount'] = amount
    
    def calculate_period_variances(self, budget_df: pd.DataFrame, 
                                   actual_df: pd.DataFrame,
                                   group_by: List[str] = None) -> pd.DataFrame:
        """
        Calculate variances for a period, optionally grouped
        
        Args:
            budget_df: DataFrame with budget data (columns: period_date, account, amount)
            actual_df: DataFrame with actual data (columns: period_date, account, amount)
            group_by: Columns to group by (e.g., ['account_id', 'cost_center_id'])
            
        Returns:
            DataFrame with variances
        """
        if group_by:
            # Group and aggregate
            budget_grouped = budget_df.groupby(group_by + ['period_date'])['budget_amount'].sum().reset_index()
            actual_grouped = actual_df.groupby(group_by + ['period_date'])['actual_amount'].sum().reset_index()
        else:
            budget_grouped = budget_df
            actual_grouped = actual_df
        
        # Merge budget and actual
        merged = pd.merge(
            budget_grouped,
            actual_grouped,
            on=group_by + ['period_date'] if group_by else ['period_date'],
            how='outer'
        ).fillna(0)
        
        # Calculate variances
        variances = []
        for _, row in merged.iterrows():
            variance = self.calculate_variance(
                row.get('budget_amount', 0),
                row.get('actual_amount', 0),
                row.get('account_type', None)
            )
            
            result = row.to_dict()
            result.update(variance)
            variances.append(result)
        
        return pd.DataFrame(variances)
    
    def calculate_ytd_variances(self, budget_df: pd.DataFrame,
                                 actual_df: pd.DataFrame,
                                 current_date: datetime,
                                 group_by: List[str] = None) -> pd.DataFrame:
        """
        Calculate Year-to-Date variances
        """
        # Filter for YTD
        year_start = datetime(current_date.year, 1, 1)
        
        budget_ytd = budget_df[budget_df['period_date'] <= current_date]
        actual_ytd = actual_df[actual_df['period_date'] <= current_date]
        
        if group_by:
            # Aggregate YTD
            budget_agg = budget_ytd.groupby(group_by)['budget_amount'].sum().reset_index()
            actual_agg = actual_ytd.groupby(group_by)['actual_amount'].sum().reset_index()
        else:
            budget_agg = pd.DataFrame({'budget_amount': [budget_ytd['budget_amount'].sum()]})
            actual_agg = pd.DataFrame({'actual_amount': [actual_ytd['actual_amount'].sum()]})
        
        # Merge and calculate
        merged = pd.merge(budget_agg, actual_agg, on=group_by, how='outer').fillna(0)
        
        variances = []
        for _, row in merged.iterrows():
            variance = self.calculate_variance(
                row['budget_amount'],
                row['actual_amount']
            )
            
            result = row.to_dict()
            result.update(variance)
            result['period'] = 'YTD'
            result['as_of_date'] = current_date
            variances.append(result)
        
        return pd.DataFrame(variances)