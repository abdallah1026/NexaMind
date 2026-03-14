# app/models/budget_models.py
from sqlalchemy import Column, String, Float, Date, Boolean, Text, ForeignKey, Integer
from sqlalchemy.dialects.postgresql import UUID
from app.core.database import Base
import uuid
from datetime import datetime

class Budget(Base):
    """Budget master table"""
    __tablename__ = "nex_budgets"
    
    budget_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    budget_name = Column(String(200), nullable=False)
    fiscal_year = Column(Integer, nullable=False)
    period_type = Column(String(20), nullable=False)  # 'monthly', 'quarterly', 'yearly'
    status = Column(String(20), default='draft')  # 'draft', 'approved', 'archived'
    created_by = Column(String(100), nullable=True)
    approved_by = Column(String(100), nullable=True)
    approved_date = Column(Date, nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(Date, default=datetime.utcnow)

class BudgetLine(Base):
    """Budget line items"""
    __tablename__ = "nex_budget_lines"
    
    line_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    budget_id = Column(UUID(as_uuid=True), ForeignKey("nex_budgets.budget_id"))
    account_id = Column(UUID(as_uuid=True), ForeignKey("nex_accounts.account_id"))
    cost_center_id = Column(UUID(as_uuid=True), ForeignKey("nex_cost_centers.cost_center_id"), nullable=True)
    project_id = Column(UUID(as_uuid=True), nullable=True)
    
    # Period amounts
    period_date = Column(Date, nullable=False)  # First day of period
    budget_amount = Column(Float, nullable=False)
    
    # For tracking
    notes = Column(Text, nullable=True)
    created_at = Column(Date, default=datetime.utcnow)

class BudgetActual(Base):
    """Actual amounts for comparison (can be pre-aggregated)"""
    __tablename__ = "nex_budget_actuals"
    
    actual_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    budget_id = Column(UUID(as_uuid=True), ForeignKey("nex_budgets.budget_id"))
    account_id = Column(UUID(as_uuid=True), ForeignKey("nex_accounts.account_id"))
    cost_center_id = Column(UUID(as_uuid=True), ForeignKey("nex_cost_centers.cost_center_id"), nullable=True)
    
    period_date = Column(Date, nullable=False)
    actual_amount = Column(Float, nullable=False)
    source = Column(String(50), default='general_ledger')  # Where actual came from
    calculated_at = Column(Date, default=datetime.utcnow)

class BudgetVarianceAlert(Base):
    """Alerts generated for budget variances"""
    __tablename__ = "nex_budget_variance_alerts"
    
    alert_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    budget_id = Column(UUID(as_uuid=True), ForeignKey("nex_budgets.budget_id"))
    account_id = Column(UUID(as_uuid=True), ForeignKey("nex_accounts.account_id"))
    cost_center_id = Column(UUID(as_uuid=True), ForeignKey("nex_cost_centers.cost_center_id"), nullable=True)
    
    period_date = Column(Date, nullable=False)
    budget_amount = Column(Float)
    actual_amount = Column(Float)
    variance_amount = Column(Float)
    variance_percentage = Column(Float)
    
    severity = Column(String(20))  # 'low', 'medium', 'high', 'critical'
    threshold_exceeded = Column(Float)  # Which threshold was exceeded
    
    root_cause = Column(Text, nullable=True)
    recommendation = Column(Text, nullable=True)
    
    status = Column(String(20), default='new')  # 'new', 'acknowledged', 'resolved', 'dismissed'
    assigned_to = Column(String(100), nullable=True)
    resolved_at = Column(Date, nullable=True)
    
    created_at = Column(Date, default=datetime.utcnow)