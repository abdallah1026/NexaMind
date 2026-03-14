# app/models/finance_models.py
from sqlalchemy import Column, String, Float, Date, Boolean, Text, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from app.core.database import Base
import uuid
from datetime import datetime
from pathlib import Path
import sys

# Add parent directory to path (optional, but helpful)
sys.path.append(str(Path(__file__).parent.parent))


class Account(Base):
    __tablename__ = "nex_accounts"

    account_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    account_code = Column(String(20), nullable=False)
    account_name = Column(String(200), nullable=False)
    account_type = Column(String(50), nullable=False)
    normal_balance = Column(String(3), nullable=False)
    xbrl_taxonomy = Column(String(100), nullable=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(Date, default=datetime.utcnow)


class JournalEntry(Base):
    __tablename__ = "nex_journal_entries"

    entry_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    entry_number = Column(String(50), nullable=False)
    entry_date = Column(Date, nullable=False, index=True)
    description = Column(Text, nullable=True)
    source_system = Column(String(50), nullable=True)
    external_id = Column(String(200), nullable=True)
    posted = Column(Boolean, default=False)
    created_at = Column(Date, default=datetime.utcnow)


class JournalLine(Base):
    __tablename__ = "nex_journal_lines"

    line_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    entry_id = Column(UUID(as_uuid=True), ForeignKey("nex_journal_entries.entry_id"))
    account_id = Column(UUID(as_uuid=True), ForeignKey("nex_accounts.account_id"))
    amount = Column(Float, nullable=False)
    debit_credit = Column(String(1), nullable=False)  # 'D' or 'C'
    description = Column(Text, nullable=True)
    cost_center_id = Column(UUID(as_uuid=True), ForeignKey("nex_cost_centers.cost_center_id"), nullable=True)
    party_id = Column(UUID(as_uuid=True), ForeignKey("nex_parties.party_id"), nullable=True)


class CostCenter(Base):
    __tablename__ = "nex_cost_centers"

    cost_center_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    code = Column(String(20), nullable=False)
    name = Column(String(200), nullable=False)
    manager_name = Column(String(200), nullable=True)
    budget_amount = Column(Float, nullable=True)
    is_active = Column(Boolean, default=True)


class Party(Base):
    __tablename__ = "nex_parties"

    party_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    party_type = Column(String(10), nullable=False)  # 'Customer', 'Vendor', 'Both'
    name = Column(String(200), nullable=False)
    tax_id = Column(String(50), nullable=True)
    payment_terms = Column(String(100), nullable=True)
    credit_limit = Column(Float, nullable=True)
    is_active = Column(Boolean, default=True)


class Transaction(Base):
    __tablename__ = "nex_transactions"

    transaction_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    transaction_date = Column(Date, nullable=False, index=True)
    transaction_type = Column(String(50), nullable=False)  # Invoice, Bill, Payment, etc.
    party_id = Column(UUID(as_uuid=True), ForeignKey("nex_parties.party_id"))
    amount = Column(Float, nullable=False)
    currency = Column(String(3), default="USD")
    due_date = Column(Date, nullable=True)
    status = Column(String(20), nullable=True)  # Open, Paid, Overdue, etc.
    description = Column(Text, nullable=True)


class DailyMetric(Base):
    __tablename__ = "nex_daily_metrics"

    metric_date = Column(Date, primary_key=True)
    cash_balance = Column(Float)
    accounts_receivable = Column(Float)
    accounts_payable = Column(Float)
    revenue_day = Column(Float)
    expense_day = Column(Float)
    gross_profit = Column(Float)
    days_sales_outstanding = Column(Float)
    days_payable_outstanding = Column(Float)
    created_at = Column(Date, default=datetime.utcnow)


class Forecast(Base):
    __tablename__ = "nex_forecasts"

    forecast_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    forecast_date = Column(Date, nullable=False)
    target_date = Column(Date, nullable=False)
    metric_type = Column(String(50), nullable=False)  # cash_balance, revenue, etc.
    predicted_value = Column(Float, nullable=False)
    confidence_interval_lower = Column(Float)
    confidence_interval_upper = Column(Float)
    model_version = Column(String(50))
    created_at = Column(Date, default=datetime.utcnow)


class Anomaly(Base):
    __tablename__ = "nex_anomalies"

    anomaly_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    detection_date = Column(Date, nullable=False)
    transaction_id = Column(UUID(as_uuid=True), ForeignKey("nex_transactions.transaction_id"), nullable=True)
    anomaly_score = Column(Float)
    anomaly_type = Column(String(50))
    description = Column(Text)
    reviewed = Column(Boolean, default=False)
    created_at = Column(Date, default=datetime.utcnow)