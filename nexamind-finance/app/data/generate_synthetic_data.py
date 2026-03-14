# generate_synthetic_data_fixed.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os


def ensure_dir(directory):
    """Create directory if it doesn't exist"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"📁 Created directory: {directory}")


def generate_company_data(
        company_name: str,
        start_date: str,
        end_date: str,
        base_revenue: float = 50000,
        growth_rate: float = 0.05,  # Annual growth
        seasonality: bool = True
) -> pd.DataFrame:
    """
    Generate synthetic daily financial data for a company
    """
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")

    dates = []
    revenues = []
    expenses = []
    cash_balances = []
    receivables = []
    payables = []

    current_date = start
    cash = 100000  # Starting cash
    ar = 50000  # Accounts Receivable
    ap = 30000  # Accounts Payable

    while current_date <= end:
        # Day of week factor (lower on weekends)
        dow_factor = 0.3 if current_date.weekday() >= 5 else 1.0

        # Seasonality (higher in Q4)
        month = current_date.month
        seasonal_factor = 1.2 if month in [10, 11, 12] else 1.0

        # Growth factor
        days_since_start = (current_date - start).days
        growth_factor = 1 + (growth_rate * days_since_start / 365)

        # Generate revenue
        base = base_revenue * dow_factor * seasonal_factor * growth_factor
        daily_revenue = max(0, np.random.normal(base, base * 0.15))

        # Generate expenses (typically 70-90% of revenue)
        expense_ratio = np.random.normal(0.8, 0.05)
        daily_expense = daily_revenue * expense_ratio

        # Collections (AR turns over in ~45 days)
        collections = ar * 0.022  # ~1/45th per day
        ar = ar + daily_revenue - collections

        # Payments (AP turns over in ~30 days)
        payments = ap * 0.033  # ~1/30th per day
        ap = ap + daily_expense * 0.5 - payments  # Not all expenses are on credit

        # Cash flow
        cash += collections - payments - (daily_expense * 0.5)  # Cash expenses

        # Add some randomness/events
        if random.random() < 0.01:  # 1% chance of unusual event
            if random.random() < 0.5:
                cash += random.uniform(10000, 50000)  # Large receipt
                ar -= random.uniform(10000, 50000)
            else:
                cash -= random.uniform(5000, 20000)  # Large payment
                ap -= random.uniform(5000, 20000)

        dates.append(current_date)
        revenues.append(daily_revenue)
        expenses.append(daily_expense)
        cash_balances.append(cash)
        receivables.append(ar)
        payables.append(ap)

        current_date += timedelta(days=1)

    # Create DataFrame
    df = pd.DataFrame({
        'date': dates,
        'revenue': revenues,
        'expenses': expenses,
        'cash_balance': cash_balances,
        'accounts_receivable': receivables,
        'accounts_payable': payables
    })

    # Add derived metrics
    df['net_income'] = df['revenue'] - df['expenses']
    df['working_capital'] = df['accounts_receivable'] + df['cash_balance'] - df['accounts_payable']
    df['dso'] = (df['accounts_receivable'] / df['revenue'].rolling(30, min_periods=1).mean()) * 30
    df['dpo'] = (df['accounts_payable'] / df['expenses'].rolling(30, min_periods=1).mean()) * 30

    return df


# Create necessary directories
print("📁 Ensuring directories exist...")
ensure_dir('data/raw')
ensure_dir('data/processed')
ensure_dir('data/models')

# Generate data for 3 different companies
print("\n📊 Generating synthetic data...")

company_a = generate_company_data(
    "Manufacturing Co",
    "2022-01-01",
    "2024-12-31",
    base_revenue=80000,
    growth_rate=0.08
)

company_b = generate_company_data(
    "Retail Inc",
    "2022-01-01",
    "2024-12-31",
    base_revenue=30000,
    growth_rate=0.03,
    seasonality=True
)

company_c = generate_company_data(
    "Services LLC",
    "2022-01-01",
    "2024-12-31",
    base_revenue=20000,
    growth_rate=0.12
)

# Save to CSV
print("\n💾 Saving data...")

company_a.to_csv('data/raw/company_a.csv', index=False)
print("✅ Saved: data/raw/company_a.csv")

company_b.to_csv('data/raw/company_b.csv', index=False)
print("✅ Saved: data/raw/company_b.csv")

company_c.to_csv('data/raw/company_c.csv', index=False)
print("✅ Saved: data/raw/company_c.csv")

print(f"\n📈 Summary:")
print(f"   Company A: {len(company_a)} days")
print(f"   Company B: {len(company_b)} days")
print(f"   Company C: {len(company_c)} days")

# Show sample
print("\n📋 Sample data (Company A - first 5 rows):")
print(company_a.head())

print("\n✅ Data generation complete!")