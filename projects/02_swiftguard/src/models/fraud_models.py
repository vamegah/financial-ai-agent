"""
Fraud Detection Models
"""

from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional
from datetime import datetime
from enum import Enum


class FraudPattern(str, Enum):
    ACCOUNT_TAKEOVER = "account_takeover"
    MONEY_MULE = "money_mule"
    BUSINESS_EMAIL_COMPROMISE = "business_email_compromise"
    SANCTIONS_EVASION = "sanctions_evasion"
    STRUCTURING = "structuring"
    INVOICE_FRAUD = "invoice_fraud"
    CEO_FRAUD = "ceo_fraud"
    IDENTITY_THEFT = "identity_theft"


class FraudIndicator(BaseModel):
    """Individual Fraud Indicator"""

    indicator_id: str = Field(..., description="Unique indicator identifier")
    pattern: FraudPattern = Field(..., description="Type of fraud pattern")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    description: str = Field(..., description="Description of the indicator")
    evidence: List[str] = Field(default_factory=list, description="Supporting evidence")
    severity: str = Field(
        default="MEDIUM", description="Severity level (LOW, MEDIUM, HIGH, CRITICAL)"
    )
    recommended_action: str = Field(default="REVIEW", description="Recommended action")


class FraudAnalysisResult(BaseModel):
    """Complete Fraud Analysis Result"""

    transaction_id: str = Field(..., description="Transaction identifier")
    fraud_score: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Overall fraud score"
    )
    risk_level: str = Field(default="LOW", description="Overall risk level")

    # Indicators
    detected_indicators: List[FraudIndicator] = Field(default_factory=list)
    pattern_matches: List[FraudPattern] = Field(default_factory=list)

    # Behavioral analysis
    deviation_from_baseline: float = Field(
        default=0.0, description="Deviation from customer baseline"
    )
    velocity_anomaly: bool = Field(
        default=False, description="Transaction velocity anomaly"
    )
    amount_anomaly: bool = Field(
        default=False, description="Transaction amount anomaly"
    )
    beneficiary_anomaly: bool = Field(
        default=False, description="Beneficiary relationship anomaly"
    )

    # Decision
    decision: str = Field(default="PASS", description="PASS, REVIEW, or BLOCK")
    decision_reasoning: str = Field(..., description="Reasoning behind decision")

    # Metadata
    analysis_timestamp: datetime = Field(default_factory=datetime.now)
    analyzing_agent: str = Field(default="fraud_detection_agent")
    model_version: str = Field(default="v1.0")

    @property
    def has_fraud_indicators(self) -> bool:
        return len(self.detected_indicators) > 0

    @property
    def requires_human_review(self) -> bool:
        return self.fraud_score > 0.7 or self.decision == "REVIEW"

    def to_alert_format(self) -> Dict[str, Any]:
        """Convert to alert format for monitoring"""
        return {
            "alert_id": f"FRAUD_{self.transaction_id}",
            "timestamp": self.analysis_timestamp.isoformat(),
            "transaction_id": self.transaction_id,
            "severity": "HIGH" if self.fraud_score > 0.7 else "MEDIUM",
            "indicators": [ind.dict() for ind in self.detected_indicators],
            "decision": self.decision,
            "requires_attention": self.requires_human_review,
        }
