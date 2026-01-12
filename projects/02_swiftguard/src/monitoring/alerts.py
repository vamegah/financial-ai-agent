"""
Alerting system
"""

from typing import Dict, List, Any, Optional, Callable
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from dataclasses import dataclass


class AlertSeverity(Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class AlertType(Enum):
    FRAUD_DETECTED = "FRAUD_DETECTED"
    SANCTIONS_HIT = "SANCTIONS_HIT"
    COMPLIANCE_VIOLATION = "COMPLIANCE_VIOLATION"
    SYSTEM_ERROR = "SYSTEM_ERROR"
    PERFORMANCE_DEGRADATION = "PERFORMANCE_DEGRADATION"
    CONFIGURATION_ERROR = "CONFIGURATION_ERROR"
    SECURITY_BREACH = "SECURITY_BREACH"
    DATA_QUALITY_ISSUE = "DATA_QUALITY_ISSUE"


@dataclass
class Alert:
    """Alert data structure"""

    alert_id: str
    type: AlertType
    severity: AlertSeverity
    title: str
    description: str
    timestamp: datetime
    source: str
    data: Dict[str, Any]
    status: str = "ACTIVE"
    acknowledged_by: Optional[str] = None
    acknowledged_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    resolution_notes: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert alert to dictionary"""
        return {
            "alert_id": self.alert_id,
            "type": self.type.value,
            "severity": self.severity.value,
            "title": self.title,
            "description": self.description,
            "timestamp": self.timestamp.isoformat(),
            "source": self.source,
            "data": self.data,
            "status": self.status,
            "acknowledged_by": self.acknowledged_by,
            "acknowledged_at": (
                self.acknowledged_at.isoformat() if self.acknowledged_at else None
            ),
            "resolved_at": self.resolved_at.isoformat() if self.resolved_at else None,
            "resolution_notes": self.resolution_notes,
        }


class AlertRule:
    """Alert rule definition"""

    def __init__(
        self,
        name: str,
        condition: Callable,
        alert_type: AlertType,
        severity: AlertSeverity,
        description: str,
        cooldown_seconds: int = 300,
    ):
        self.name = name
        self.condition = condition
        self.alert_type = alert_type
        self.severity = severity
        self.description = description
        self.cooldown_seconds = cooldown_seconds
        self.last_triggered: Optional[datetime] = None

    def should_trigger(self, data: Dict[str, Any]) -> bool:
        """Check if rule should trigger"""
        if self.last_triggered:
            cooldown_end = self.last_triggered + timedelta(
                seconds=self.cooldown_seconds
            )
            if datetime.now() < cooldown_end:
                return False

        try:
            return self.condition(data)
        except Exception as e:
            print(f"Error evaluating alert rule {self.name}: {e}")
            return False

    def trigger(self, data: Dict[str, Any]) -> Alert:
        """Trigger alert"""
        self.last_triggered = datetime.now()

        return Alert(
            alert_id=f"ALERT-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{self.name}",
            type=self.alert_type,
            severity=self.severity,
            title=self.description,
            description=f"Alert rule '{self.name}' triggered",
            timestamp=datetime.now(),
            source="alert_system",
            data=data,
        )


class AlertManager:
    """Manage alert rules and notifications"""

    def __init__(self):
        self.alerts: List[Alert] = []
        self.rules: List[AlertRule] = []
        self.subscribers: List[Callable] = []
        self._initialize_rules()

    def _initialize_rules(self):
        """Initialize alert rules"""

        # Rule 1: High fraud score
        def high_fraud_rule(data: Dict[str, Any]) -> bool:
            fraud_score = data.get("fraud_score", 0)
            return fraud_score > 0.8

        self.rules.append(
            AlertRule(
                name="high_fraud_score",
                condition=high_fraud_rule,
                alert_type=AlertType.FRAUD_DETECTED,
                severity=AlertSeverity.HIGH,
                description="High fraud score detected (>0.8)",
            )
        )

        # Rule 2: Sanctions match
        def sanctions_rule(data: Dict[str, Any]) -> bool:
            sanctions_matches = data.get("sanctions_matches", [])
            return len(sanctions_matches) > 0

        self.rules.append(
            AlertRule(
                name="sanctions_match",
                condition=sanctions_rule,
                alert_type=AlertType.SANCTIONS_HIT,
                severity=AlertSeverity.CRITICAL,
                description="Sanctions list match detected",
            )
        )

        # Rule 3: High processing time
        def performance_rule(data: Dict[str, Any]) -> bool:
            processing_time = data.get("processing_time", 0)
            return processing_time > 5.0  # seconds

        self.rules.append(
            AlertRule(
                name="high_processing_time",
                condition=performance_rule,
                alert_type=AlertType.PERFORMANCE_DEGRADATION,
                severity=AlertSeverity.MEDIUM,
                description="Processing time exceeded threshold (>5s)",
            )
        )

        # Rule 4: Multiple compliance violations
        def compliance_rule(data: Dict[str, Any]) -> bool:
            violations = data.get("compliance_violations", [])
            return len(violations) >= 3

        self.rules.append(
            AlertRule(
                name="multiple_compliance_violations",
                condition=compliance_rule,
                alert_type=AlertType.COMPLIANCE_VIOLATION,
                severity=AlertSeverity.HIGH,
                description="Multiple compliance violations detected",
            )
        )

    def evaluate(self, data: Dict[str, Any]) -> List[Alert]:
        """Evaluate data against all rules"""
        triggered_alerts = []

        for rule in self.rules:
            if rule.should_trigger(data):
                alert = rule.trigger(data)
                triggered_alerts.append(alert)
                self.alerts.append(alert)

                # Notify subscribers
                self._notify_subscribers(alert)

        return triggered_alerts

    def subscribe(self, callback: Callable):
        """Subscribe to alert notifications"""
        self.subscribers.append(callback)

    def _notify_subscribers(self, alert: Alert):
        """Notify all subscribers"""
        for subscriber in self.subscribers:
            try:
                subscriber(alert)
            except Exception as e:
                print(f"Error notifying subscriber: {e}")

    def get_alerts(
        self,
        severity: Optional[AlertSeverity] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[Alert]:
        """Get alerts with filters"""
        filtered = self.alerts

        if severity:
            filtered = [a for a in filtered if a.severity == severity]

        if status:
            filtered = [a for a in filtered if a.status == status]

        return filtered[-limit:]  # Return most recent

    def acknowledge_alert(self, alert_id: str, user: str) -> bool:
        """Acknowledge an alert"""
        for alert in self.alerts:
            if alert.alert_id == alert_id and alert.status == "ACTIVE":
                alert.status = "ACKNOWLEDGED"
                alert.acknowledged_by = user
                alert.acknowledged_at = datetime.now()
                return True
        return False

    def resolve_alert(self, alert_id: str, notes: Optional[str] = None) -> bool:
        """Resolve an alert"""
        for alert in self.alerts:
            if alert.alert_id == alert_id and alert.status in [
                "ACTIVE",
                "ACKNOWLEDGED",
            ]:
                alert.status = "RESOLVED"
                alert.resolved_at = datetime.now()
                alert.resolution_notes = notes
                return True
        return False

    def get_stats(self) -> Dict[str, Any]:
        """Get alert statistics"""
        now = datetime.now()
        last_24h = now - timedelta(hours=24)

        recent_alerts = [a for a in self.alerts if a.timestamp >= last_24h]

        return {
            "total_alerts": len(self.alerts),
            "alerts_last_24h": len(recent_alerts),
            "active_alerts": sum(1 for a in self.alerts if a.status == "ACTIVE"),
            "acknowledged_alerts": sum(
                1 for a in self.alerts if a.status == "ACKNOWLEDGED"
            ),
            "resolved_alerts": sum(1 for a in self.alerts if a.status == "RESOLVED"),
            "by_severity": {
                severity.value: sum(1 for a in self.alerts if a.severity == severity)
                for severity in AlertSeverity
            },
            "by_type": {
                alert_type.value: sum(1 for a in self.alerts if a.type == alert_type)
                for alert_type in AlertType
            },
        }


# Global alert manager instance
alert_manager = AlertManager()


# Example notification handlers
async def send_email_notification(alert: Alert):
    """Send email notification"""
    # In production, integrate with email service
    print(f"Email alert: {alert.title} - {alert.description}")


async def send_slack_notification(alert: Alert):
    """Send Slack notification"""
    # In production, integrate with Slack webhook
    print(f"Slack alert: {alert.title} - {alert.description}")


async def log_alert(alert: Alert):
    """Log alert to file/database"""
    # In production, log to centralized logging system
    print(f"Alert logged: {alert.alert_id} - {alert.title}")


# Subscribe notification handlers
alert_manager.subscribe(log_alert)
# alert_manager.subscribe(send_email_notification)  # Enable in production
# alert_manager.subscribe(send_slack_notification)   # Enable in production
