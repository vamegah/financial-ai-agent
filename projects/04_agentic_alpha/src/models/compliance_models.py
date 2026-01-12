# src/models/compliance_models.py
"""
Compliance and regulatory models for trading system.
"""

from datetime import datetime, date
from typing import Dict, List, Optional, Any, Set
from decimal import Decimal
from enum import Enum
from pydantic import BaseModel, Field, ConfigDict, validator
import uuid


class RuleType(str, Enum):
    """Compliance rule types."""

    POSITION_LIMIT = "position_limit"
    CONCENTRATION_LIMIT = "concentration_limit"
    LEVERAGE_LIMIT = "leverage_limit"
    SHORT_SELLING = "short_selling"
    INSIDER_TRADING = "insider_trading"
    MARKET_MANIPULATION = "market_manipulation"
    WASH_SALE = "wash_sale"
    REPORTING = "reporting"
    KYC = "kyc"
    AML = "aml"


class RuleStatus(str, Enum):
    """Rule status."""

    ACTIVE = "active"
    INACTIVE = "inactive"
    PENDING = "pending"
    EXPIRED = "expired"


class ComplianceStatus(str, Enum):
    """Compliance check status."""

    PASSED = "passed"
    FAILED = "failed"
    WARNING = "warning"
    EXCEPTION = "exception"
    MANUAL_REVIEW = "manual_review"


class RegulatoryRule(BaseModel):
    """Regulatory compliance rule."""

    rule_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    description: str
    rule_type: RuleType

    # Regulatory framework
    regulation: str  # e.g., "MiFID II", "Dodd-Frank", "SEC Rule 10b-5"
    jurisdiction: str = Field(default="US")

    # Rule logic
    condition: Dict[str, Any] = Field(default_factory=dict)
    threshold: Optional[Decimal] = None
    time_window: Optional[str] = None  # e.g., "daily", "weekly", "monthly"

    # Enforcement
    severity: str = Field(default="high", description="high, medium, low")
    action_on_violation: str = Field(
        default="block_and_alert",
        description="block, alert, require_approval, log_only",
    )
    escalation_path: List[str] = Field(default_factory=list)

    # Status
    status: RuleStatus = Field(default=RuleStatus.ACTIVE)
    effective_date: date = Field(default_factory=date.today)
    expiry_date: Optional[date] = None

    # Metadata
    created_by: str
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    version: str = Field(default="1.0.0")

    # Applicability
    applies_to: List[str] = Field(
        default_factory=list, description="portfolio_ids, account_ids, user_roles"
    )
    exemptions: List[str] = Field(default_factory=list)

    model_config = ConfigDict(json_encoders={Decimal: str})


class ComplianceCheck(BaseModel):
    """Compliance check execution result."""

    check_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.now)
    rule_id: str
    triggered_by: str  # e.g., "order_submission", "position_change", "scheduled"

    # Check details
    entity_id: str  # portfolio_id, account_id, order_id, etc.
    entity_type: str
    check_parameters: Dict[str, Any] = Field(default_factory=dict)

    # Results
    status: ComplianceStatus = Field(default=ComplianceStatus.PASSED)
    is_violation: bool = Field(default=False)
    violation_details: Optional[str] = None
    measured_value: Optional[Decimal] = None
    threshold_value: Optional[Decimal] = None

    # Actions taken
    actions_taken: List[str] = Field(default_factory=list)
    is_blocked: bool = Field(default=False)
    requires_manual_review: bool = Field(default=False)

    # Metadata
    execution_time_ms: int = Field(default=0)
    checked_by: str = Field(default="system")
    reviewed_by: Optional[str] = None
    review_notes: Optional[str] = None

    model_config = ConfigDict(json_encoders={Decimal: str})


class AuditTrailEntry(BaseModel):
    """Audit trail entry for compliance tracking."""

    audit_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.now)

    # Event details
    event_type: str  # e.g., "order_placed", "position_changed", "rule_violated"
    entity_type: str  # e.g., "order", "portfolio", "user"
    entity_id: str

    # Actor information
    actor_id: str
    actor_type: str = Field(default="system")
    actor_ip: Optional[str] = None
    actor_user_agent: Optional[str] = None

    # Event data
    before_state: Optional[Dict[str, Any]] = None
    after_state: Optional[Dict[str, Any]] = None
    changes: List[Dict[str, Any]] = Field(default_factory=list)

    # Compliance context
    related_checks: List[str] = Field(default_factory=list)
    rule_violations: List[str] = Field(default_factory=list)

    # Metadata
    session_id: Optional[str] = None
    correlation_id: Optional[str] = None
    is_suspicious: bool = Field(default=False)

    # Digital signature (for non-repudiation)
    digital_signature: Optional[str] = None
    hash_value: Optional[str] = None

    model_config = ConfigDict(
        frozen=True, json_encoders={Decimal: str}  # Audit trails should be immutable
    )


class TradeSurveillanceAlert(BaseModel):
    """Trade surveillance alert for suspicious activity."""

    alert_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.now)

    # Alert details
    alert_type: (
        str  # e.g., "unusual_volume", "price_spike", "wash_trade", "insider_pattern"
    )
    severity: str = Field(default="medium", description="critical, high, medium, low")
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0)

    # Related entities
    symbols: List[str] = Field(default_factory=list)
    accounts: List[str] = Field(default_factory=list)
    users: List[str] = Field(default_factory=list)

    # Activity patterns
    pattern_description: str
    detected_pattern: Dict[str, Any] = Field(default_factory=dict)
    historical_context: Optional[Dict[str, Any]] = None

    # Evidence
    supporting_data: List[Dict[str, Any]] = Field(default_factory=list)
    statistical_significance: Optional[float] = None
    benchmark_comparison: Optional[Dict[str, Any]] = None

    # Status and actions
    status: str = Field(
        default="new", description="new, investigating, resolved, false_positive"
    )
    assigned_to: Optional[str] = None
    investigation_notes: List[Dict[str, Any]] = Field(default_factory=list)

    # Regulatory reporting
    is_reportable: bool = Field(default=False)
    regulatory_reports_generated: List[str] = Field(default_factory=list)

    # Metadata
    detector_version: str = Field(default="1.0.0")
    environment: str = Field(default="production")

    model_config = ConfigDict(json_encoders={Decimal: str})


class ComplianceReport(BaseModel):
    """Compliance report for regulatory submissions."""

    report_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    report_date: date = Field(default_factory=date.today)
    report_type: str  # e.g., "daily", "weekly", "monthly", "quarterly", "annual"

    # Report scope
    entity_id: str  # firm_id, portfolio_id, etc.
    entity_name: str
    period_start: date
    period_end: date

    # Summary statistics
    total_checks: int = Field(default=0)
    passed_checks: int = Field(default=0)
    failed_checks: int = Field(default=0)
    warnings: int = Field(default=0)

    # Violations
    rule_violations: List[Dict[str, Any]] = Field(default_factory=list)
    total_violations: int = Field(default=0)
    critical_violations: int = Field(default=0)

    # Surveillance
    surveillance_alerts: List[TradeSurveillanceAlert] = Field(default_factory=list)
    suspicious_activities: List[Dict[str, Any]] = Field(default_factory=list)

    # Regulatory filings
    filings_generated: List[Dict[str, Any]] = Field(default_factory=list)
    filings_submitted: List[Dict[str, Any]] = Field(default_factory=list)

    # Signatures
    prepared_by: str
    reviewed_by: Optional[str] = None
    approved_by: Optional[str] = None

    # Digital evidence
    report_hash: Optional[str] = None
    digital_signature: Optional[str] = None
    timestamp_proof: Optional[str] = None

    # Metadata
    generation_time: datetime = Field(default_factory=datetime.now)
    is_final: bool = Field(default=False)
    version: str = Field(default="1.0.0")

    model_config = ConfigDict(json_encoders={Decimal: str})
