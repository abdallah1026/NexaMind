# app/ml/training/demo_budget_variance.py
import pandas as pd
import numpy as np
import sys
from pathlib import Path
from datetime import datetime, timedelta

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from app.services.budget_variance_service import BudgetVarianceService

def generate_sample_budget_data(years: int = 1) -> pd.DataFrame:
    """Generate sample budget data"""
    np.random.seed(42)
    
    data = []
    start_date = datetime(2024, 1, 1)
    
    accounts = [
        {'id': 'acc_001', 'name': 'Revenue - Product A', 'type': 'Revenue', 'base': 500000},
        {'id': 'acc_002', 'name': 'Revenue - Product B', 'type': 'Revenue', 'base': 300000},
        {'id': 'acc_003', 'name': 'Cost of Goods Sold', 'type': 'Expense', 'base': 400000},
        {'id': 'acc_004', 'name': 'Salaries & Wages', 'type': 'Expense', 'base': 250000},
        {'id': 'acc_005', 'name': 'Marketing Expense', 'type': 'Expense', 'base': 80000},
        {'id': 'acc_006', 'name': 'Rent & Utilities', 'type': 'Expense', 'base': 60000},
        {'id': 'acc_007', 'name': 'Professional Fees', 'type': 'Expense', 'base': 30000},
        {'id': 'acc_008', 'name': 'Travel & Entertainment', 'type': 'Expense', 'base': 20000},
    ]
    
    for year_idx in range(years):
        for month_idx in range(1, 13):
            current_date = datetime(2024 + year_idx, month_idx, 1)
            
            for account in accounts:
                # Seasonal factor
                seasonal = 1.0
                if account['type'] == 'Revenue':
                    # Higher in Q4
                    if current_date.month in [10, 11, 12]:
                        seasonal = 1.2
                elif account['type'] == 'Expense':
                    # Higher in Q1 (new year spending)
                    if current_date.month in [1, 2, 3]:
                        seasonal = 1.1
                
                # Monthly budget (annual / 12 * seasonal)
                monthly_budget = (account['base'] / 12) * seasonal
                
                data.append({
                    'account_id': account['id'],
                    'account_name': account['name'],
                    'account_type': account['type'],
                    'period_date': current_date,
                    'budget_amount': monthly_budget
                })
    
    return pd.DataFrame(data)

def generate_sample_actual_data(budget_df: pd.DataFrame, 
                                variance_level: str = 'normal') -> pd.DataFrame:
    """Generate sample actual data with some variances"""
    np.random.seed(43)
    
    data = []
    
    for _, row in budget_df.iterrows():
        # Base actual (usually close to budget)
        if variance_level == 'normal':
            # Random variation around budget
            multiplier = np.random.normal(1.0, 0.03)  # 3% std dev
        elif variance_level == 'high':
            # More variation
            multiplier = np.random.normal(1.0, 0.10)  # 10% std dev
        else:
            # Mix of normal and some anomalies
            if np.random.random() < 0.1:  # 10% chance of anomaly
                multiplier = np.random.uniform(0.7, 1.5)  # Big variation
            else:
                multiplier = np.random.normal(1.0, 0.03)
        
        actual = row['budget_amount'] * multiplier
        
        data.append({
            'account_id': row['account_id'],
            'account_name': row['account_name'],
            'period_date': row['period_date'],
            'actual_amount': actual
        })
    
    return pd.DataFrame(data)

def run_budget_variance_demo():
    """Run budget variance demonstration"""
    print("=" * 70)
    print("💰 BUDGET VARIANCE ANALYSIS DEMO")
    print("=" * 70)
    
    # Generate sample data
    print("\n📊 Generating sample data...")
    budget_df = generate_sample_budget_data(years=1)
    actual_df = generate_sample_actual_data(budget_df, variance_level='mixed')
    
    print(f"   Budget entries: {len(budget_df)}")
    print(f"   Actual entries: {len(actual_df)}")
    
    # Create account type mapping
    account_types = budget_df[['account_id', 'account_type']].drop_duplicates()
    account_types_dict = dict(zip(account_types['account_id'], account_types['account_type']))
    
    # Initialize service
    service = BudgetVarianceService()
    
    # Analyze current month
    current_month = datetime(2024, 6, 1)  # June 2024
    
    print(f"\n🔍 Analyzing variances for {current_month.strftime('%B %Y')}...")
    
    analysis = service.analyze_period(
        budget_data=budget_df,
        actual_data=actual_df,
        period_date=current_month,
        group_by=['account_id', 'account_name'],
        account_types=account_types_dict
    )
    
    # Print summary
    print("\n📈 VARIANCE SUMMARY")
    print("-" * 50)
    summary = analysis['summary']
    print(f"Total Budget:  ${summary['total_budget']:,.2f}")
    print(f"Total Actual:  ${summary['total_actual']:,.2f}")
    print(f"Variance:      ${summary['total_variance']:,.2f} ({summary['total_variance_percentage']:+.1f}%)")
    print(f"\nSignificant Variances: {summary['significant_count']}")
    print(f"Favorable:   {summary['favorable_count']}")
    print(f"Unfavorable: {summary['unfavorable_count']}")
    
    # Show significant variances
    if analysis['significant_variances']:
        print("\n⚠️ SIGNIFICANT VARIANCES")
        print("-" * 50)
        for var in analysis['significant_variances'][:5]:
            direction = "▲" if var['variance_amount'] > 0 else "▼"
            print(f"{direction} {var['account_name']}")
            print(f"   Budget: ${var['budget_amount']:,.2f}")
            print(f"   Actual: ${var['actual_amount']:,.2f}")
            print(f"   Variance: ${var['variance_amount']:,.2f} ({var['variance_percentage']:+.1f}%)")
            print(f"   Severity: {var['severity'].upper()}")
            print()
    
    # Show root causes
    if analysis['root_causes']:
        print("\n🔍 ROOT CAUSE ANALYSIS")
        print("-" * 50)
        for cause in analysis['root_causes']:
            print(f"• {cause['account']}:")
            print(f"  {cause['analysis']['summary']}")
            print()
    
    # Show alerts
    if analysis['alerts']:
        print("\n🚨 ALERTS GENERATED")
        print("-" * 50)
        for alert in analysis['alerts']:
            print(f"[{alert['priority'].upper()}] {alert['message']}")
    
    # Generate report
    print("\n📄 GENERATING REPORT")
    print("-" * 50)
    report = service.create_budget_report(analysis)
    print(report)
    
    # Analyze range
    print("\n📊 ANALYZING Q2 2024 (April-June)")
    print("-" * 50)
    
    range_analysis = service.analyze_range(
        budget_data=budget_df,
        actual_data=actual_df,
        start_date=datetime(2024, 4, 1),
        end_date=datetime(2024, 6, 30)
    )
    
    print(f"Q2 Total Variance: ${range_analysis['total_summary']['total_variance']:,.2f}")
    print(f"Q2 Variance %: {range_analysis['total_summary']['total_variance_percentage']:+.1f}%")
    print(f"Significant Variances in Q2: {range_analysis['total_summary']['significant_count']}")
    
    print("\n✅ Budget Variance Demo Complete!")

if __name__ == "__main__":
    run_budget_variance_demo()