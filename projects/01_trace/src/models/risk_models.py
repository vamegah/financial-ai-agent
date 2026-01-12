from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum
from datetime import datetime, timezone
from decimal import Decimal


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RiskCategory(str, Enum):
    FRAUD = "fraud"
    AML = "anti_money_laundering"
    SANCTIONS = "sanctions"
    GEOGRAPHICAL = "geographical"
    BEHAVIORAL = "behavioral"
    NETWORK = "network"


class RiskIndicator(BaseModel):
    """Individual risk indicator"""

    category: RiskCategory
    score: float = Field(ge=0, le=1)
    reason: str
    evidence: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1, default=0.8)


class RiskAssessment(BaseModel):
    """Complete risk assessment for a transaction"""

    transaction_id: str
    overall_risk_score: float = Field(ge=0, le=1)
    risk_level: RiskLevel
    indicators: List[RiskIndicator] = Field(default_factory=list)
    recommended_action: str
    investigation_priority: int = Field(ge=1, le=5)
    false_positive_probability: float = Field(ge=0, le=1)
    chain_of_thought: List[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def calculate_risk_level(cls, score: float) -> RiskLevel:
        if score >= 0.8:
            return RiskLevel.CRITICAL
        elif score >= 0.6:
            return RiskLevel.HIGH
        elif score >= 0.4:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.LOW
