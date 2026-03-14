# app/services/budget_variance_service.py
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from sqlalchemy.orm import Session

from app.ml.budget.calculators.variance_calculator import BudgetVarianceCalculator
from app.ml.budget.analysis.root_cause import RootCauseAnalyzer
from app.ml.budget.alerts.alert_generator import BudgetAlertGenerator

class BudgetVarianceService:
    """Service for budget variance analysis and alerts"""
    
    def __init__(self):
        self.calculator = BudgetVarianceCalculator()
        self.analyzer = RootCauseAnalyzer()
        self.alert_generator = BudgetAlertGenerator()
    
    def analyze_period(self, budget_data: pd.DataFrame, actual_data: pd.DataFrame,
                       period_date: datetime, group_by: List[str] = None,
                       account_types: Dict[str, str] = None) -> Dict[str, Any]:
        """
        Analyze variances for a specific period
        
        Args:
            budget_data: Budget data (columns: account_id, amount, period_date)
            actual_data: Actual data (columns: account_id, amount, period_date)
            period_date: Period to analyze
            group_by: Grouping columns (e.g., ['cost_center_id'])
            account_types: Dict mapping account_id to account_type
            
        Returns:
            Comprehensive variance analysis
        """
        print(f"📊 Analyzing budget variances for {period_date.strftime('%B %Y')}")
        
        # Filter for period
        budget_period = budget_data[budget_data['period_date'] == period_date]
        actual_period = actual_data[actual_data['period_date'] == period_date]
        
        # Calculate variances
        variances = self.calculator.calculate_period_variances(
            budget_period, actual_period, group_by
        )
        
        # Add account types if available
        if account_types:
            variances['account_type'] = variances['account_id'].map(account_types)
        
        # Calculate summary statistics
        summary = self._calculate_summary(variances)
        
        # Identify significant variances
        significant = variances[variances['is_significant'] == True]
        
        # Analyze root causes for significant variances
        root_causes = []
        for _, row in significant.iterrows():
            cause = self.analyzer.analyze_variance(
                account_name=row.get('account_name', 'Unknown'),
                variance_amount=row['variance_amount'],
                variance_percentage=row['variance_percentage']
            )
            root_causes.append({
                'account': row.get('account_name', 'Unknown'),
                'variance': {
                    'amount': float(row['variance_amount']),
                    'percentage': float(row['variance_percentage']),
                    'type': row['variance_type']
                },
                'analysis': cause
            })
        
        # Generate alerts
        alerts = self.alert_generator.generate_alerts(significant)
        
        return {
            'period': period_date.isoformat(),
            'summary': summary,
            'significant_variances': significant.to_dict('records') if not significant.empty else [],
            'root_causes': root_causes,
            'alerts': alerts,
            'analysis_timestamp': datetime.now().isoformat()
        }
    
    def analyze_range(self, budget_data: pd.DataFrame, actual_data: pd.DataFrame,
                      start_date: datetime, end_date: datetime,
                      group_by: List[str] = None) -> Dict[str, Any]:
        """
        Analyze variances over a date range
        """
        print(f"📊 Analyzing budget variances from {start_date.date()} to {end_date.date()}")
        
        # Filter date range
        budget_range = budget_data[
            (budget_data['period_date'] >= start_date) &
            (budget_data['period_date'] <= end_date)
        ]
        actual_range = actual_data[
            (actual_data['period_date'] >= start_date) &
            (actual_data['period_date'] <= end_date)
        ]
        
        # Calculate variances by period
        period_variances = []
        current_date = start_date
        while current_date <= end_date:
            budget_period = budget_range[budget_range['period_date'] == current_date]
            actual_period = actual_range[actual_range['period_date'] == current_date]
            
            if not budget_period.empty or not actual_period.empty:
                variances = self.calculator.calculate_period_variances(
                    budget_period, actual_period, group_by
                )
                
                # Add summary for this period
                period_summary = self._calculate_summary(variances)
                period_summary['period'] = current_date.isoformat()
                period_variances.append(period_summary)
            
            # Move to next month
            if current_date.month == 12:
                current_date = datetime(current_date.year + 1, 1, 1)
            else:
                current_date = datetime(current_date.year, current_date.month + 1, 1)
        
        # Overall summary
        total_variances = self.calculator.calculate_period_variances(
            budget_range, actual_range, group_by
        )
        total_summary = self._calculate_summary(total_variances)
        
        return {
            'date_range': {
                'start': start_date.isoformat(),
                'end': end_date.isoformat()
            },
            'period_variances': period_variances,
            'total_summary': total_summary,
            'analysis_timestamp': datetime.now().isoformat()
        }
    
    def _calculate_summary(self, variances_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate summary statistics"""
        if variances_df.empty:
            return {
                'total_budget': 0,
                'total_actual': 0,
                'total_variance': 0,
                'total_variance_percentage': 0,
                'significant_count': 0,
                'favorable_count': 0,
                'unfavorable_count': 0
            }
        
        total_budget = variances_df['budget_amount'].sum()
        total_actual = variances_df['actual_amount'].sum()
        total_variance = total_actual - total_budget
        
        if total_budget != 0:
            total_variance_percentage = (total_variance / abs(total_budget)) * 100
        else:
            total_variance_percentage = 100 if total_actual != 0 else 0
        
        significant = variances_df[variances_df['is_significant'] == True]
        favorable = variances_df[variances_df['variance_type'] == 'favorable']
        unfavorable = variances_df[variances_df['variance_type'] == 'unfavorable']
        
        return {
            'total_budget': float(total_budget),
            'total_actual': float(total_actual),
            'total_variance': float(total_variance),
            'total_variance_percentage': float(total_variance_percentage),
            'significant_count': len(significant),
            'favorable_count': len(favorable),
            'unfavorable_count': len(unfavorable),
            'total_accounts': len(variances_df)
        }
    
    def create_budget_report(self, analysis_result: Dict[str, Any]) -> str:
        """Create human-readable budget report"""
        summary = analysis_result['summary']
        
        report = f"""
╔════════════════════════════════════════════════════════════╗
║                 BUDGET VARIANCE REPORT                      ║
╚════════════════════════════════════════════════════════════╝

📅 Period: {analysis_result.get('period', 'Multiple Periods')}

📊 SUMMARY
──────────
Total Budget:  ${summary['total_budget']:,.2f}
Total Actual:  ${summary['total_actual']:,.2f}
Variance:      ${summary['total_variance']:,.2f} ({summary['total_variance_percentage']:.1f}%)

📈 ACCOUNTS
──────────
Total Accounts:     {summary['total_accounts']}
Significant Variances: {summary['significant_count']}
  • Favorable:   {summary['favorable_count']}
  • Unfavorable: {summary['unfavorable_count']}
"""
        
        if analysis_result.get('significant_variances'):
            report += "\n⚠️ SIGNIFICANT VARIANCES\n"
            report += "─" * 50 + "\n"
            
            for var in analysis_result['significant_variances'][:5]:
                direction = "▲" if var['variance_amount'] > 0 else "▼"
                report += f"{direction} {var.get('account_name', 'Unknown')}: "
                report += f"${var['actual_amount']:,.2f} vs ${var['budget_amount']:,.2f} "
                report += f"({var['variance_percentage']:+.1f}%) - {var['severity'].upper()}\n"
        
        if analysis_result.get('root_causes'):
            report += "\n🔍 ROOT CAUSE ANALYSIS\n"
            report += "─" * 50 + "\n"
            
            for cause in analysis_result['root_causes']:
                report += f"• {cause['account']}:\n"
                report += f"  {cause['analysis']['summary']}\n"
        
        if analysis_result.get('alerts'):
            report += "\n🚨 ACTIVE ALERTS\n"
            report += "─" * 50 + "\n"
            
            for alert in analysis_result['alerts']:
                report += f"[{alert['priority'].upper()}] {alert['message']}\n"
        
        return report