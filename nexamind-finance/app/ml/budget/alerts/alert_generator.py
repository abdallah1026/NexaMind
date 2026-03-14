# app/ml/budget/alerts/alert_generator.py
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime, timedelta
from enum import Enum

class AlertPriority(Enum):
    """Alert priority levels"""
    URGENT = "urgent"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"

class BudgetAlertGenerator:
    """Generate alerts based on budget variances"""
    
    def __init__(self):
        self.alert_rules = {
            'critical_variance': {
                'severity': 'critical',
                'priority': AlertPriority.URGENT,
                'message': "Critical variance detected: {account} is {variance_percentage:.1f}% ({direction}) vs budget",
                'channels': ['email', 'dashboard', 'sms']
            },
            'high_variance': {
                'severity': 'high',
                'priority': AlertPriority.HIGH,
                'message': "High variance: {account} is {variance_percentage:.1f}% ({direction}) vs budget",
                'channels': ['email', 'dashboard']
            },
            'trend_warning': {
                'severity': None,  # Special type
                'priority': AlertPriority.MEDIUM,
                'message': "Consistent trend detected: {account} has been {direction} than budget for {periods} consecutive periods",
                'channels': ['dashboard']
            },
            'threshold_exceeded': {
                'severity': None,
                'priority': AlertPriority.MEDIUM,
                'message': "Account {account} has exceeded {threshold_type} threshold ({threshold_value})",
                'channels': ['email', 'dashboard']
            }
        }
    
    def generate_alerts(self, variances_df: pd.DataFrame, 
                        lookback_periods: int = 3) -> List[Dict]:
        """
        Generate alerts from variance data
        
        Args:
            variances_df: DataFrame with variance calculations
            lookback_periods: Number of periods to look back for trends
            
        Returns:
            List of alert dictionaries
        """
        alerts = []
        
        for _, row in variances_df.iterrows():
            # 1. Check for critical/high variances
            severity = row.get('severity', 'normal')
            if severity in ['critical', 'high']:
                alert = self._create_variance_alert(row, severity)
                alerts.append(alert)
            
            # 2. Check for consecutive variances (trends)
            trend_alert = self._check_trend(row, lookback_periods)
            if trend_alert:
                alerts.append(trend_alert)
        
        return alerts
    
    def _create_variance_alert(self, variance_row: pd.Series, 
                                severity: str) -> Dict:
        """Create alert for variance"""
        rule = self.alert_rules[f'{severity}_variance']
        
        direction = "higher" if variance_row['variance_amount'] > 0 else "lower"
        
        message = rule['message'].format(
            account=variance_row.get('account_name', 'Unknown'),
            variance_percentage=abs(variance_row['variance_percentage']),
            direction=direction
        )
        
        return {
            'alert_id': f"var_{datetime.now().timestamp()}",
            'type': f'{severity}_variance',
            'priority': rule['priority'].value,
            'severity': severity,
            'message': message,
            'channels': rule['channels'],
            'data': {
                'account': variance_row.get('account_name'),
                'account_id': variance_row.get('account_id'),
                'period': variance_row.get('period_date'),
                'budget_amount': float(variance_row['budget_amount']),
                'actual_amount': float(variance_row['actual_amount']),
                'variance_amount': float(variance_row['variance_amount']),
                'variance_percentage': float(variance_row['variance_percentage'])
            },
            'created_at': datetime.now().isoformat(),
            'acknowledged': False,
            'resolved': False
        }
    
    def _check_trend(self, variance_row: pd.Series, 
                     lookback_periods: int) -> Optional[Dict]:
        """Check for concerning trends"""
        # This would need historical data
        # Simplified version
        return None
    
    def create_threshold_alert(self, account: str, threshold_type: str,
                               threshold_value: float, current_value: float) -> Dict:
        """Create alert for threshold exceeded"""
        rule = self.alert_rules['threshold_exceeded']
        
        message = rule['message'].format(
            account=account,
            threshold_type=threshold_type,
            threshold_value=threshold_value
        )
        
        return {
            'alert_id': f"thr_{datetime.now().timestamp()}",
            'type': 'threshold_exceeded',
            'priority': rule['priority'].value,
            'message': message,
            'channels': rule['channels'],
            'data': {
                'account': account,
                'threshold_type': threshold_type,
                'threshold_value': threshold_value,
                'current_value': current_value
            },
            'created_at': datetime.now().isoformat()
        }
    
    def send_alerts(self, alerts: List[Dict], channels: Dict):
        """
        Send alerts through configured channels
        This would integrate with email, Slack, etc.
        """
        for alert in alerts:
            for channel in alert['channels']:
                if channel in channels:
                    # Send through appropriate channel
                    if channel == 'email':
                        self._send_email(channels['email'], alert)
                    elif channel == 'sms':
                        self._send_sms(channels['sms'], alert)
                    elif channel == 'slack':
                        self._send_slack(channels['slack'], alert)
        
        return len(alerts)
    
    def _send_email(self, email_config: Dict, alert: Dict):
        """Send email alert"""
        print(f"📧 [EMAIL] To: {email_config.get('to')}, Subject: Budget Alert - {alert['message']}")
    
    def _send_sms(self, sms_config: Dict, alert: Dict):
        """Send SMS alert"""
        print(f"📱 [SMS] To: {sms_config.get('phone')}, Message: {alert['message']}")
    
    def _send_slack(self, slack_config: Dict, alert: Dict):
        """Send Slack alert"""
        print(f"💬 [SLACK] Channel: {slack_config.get('channel')}, Message: {alert['message']}")