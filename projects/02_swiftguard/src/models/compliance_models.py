"""
Compliance Models
"""

from pydantic import BaseModel, Field, validator
from typing import Dict, List, Optional
from datetime import datetime
from enum import Enum


class Regulation(str, Enum):
    AML = "AML"  # Anti-Money Laundering
    CFT = "CFT"  # Counter-Financing of Terrorism
    OFAC = "OFAC"  # Office of Foreign Assets Control
    FATCA = "FATCA"  # Foreign Account Tax Compliance Act
    GDPR = "GDPR"  # General Data Protection Regulation
    PSD2 = "PSD2"  # Payment Services Directive 2
    KYC = "KYC"  # Know Your Customer
    EMBARGO = "EMBARGO"  # Trade Embargo


class ComplianceViolation(BaseModel):
    """Compliance Violation"""

    regulation: Regulation = Field(..., description="Violated regulation")
    rule_id: str = Field(..., description="Specific rule identifier")
    description: str = Field(..., description="Description of violation")
    severity: str = Field(default="MEDIUM", description="Severity level")
    penalty_risk: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Risk of penalty"
    )
    required_action: str = Field(..., description="Required action to resolve")


class SanctionsMatch(BaseModel):
    """Sanctions List Match"""

    list_name: str = Field(..., description="Name of sanctions list")
    entity_name: str = Field(..., description="Matched entity name")
    match_score: float = Field(..., ge=0.0, le=1.0, description="Match confidence")
    entity_type: str = Field(
        default="INDIVIDUAL", description="INDIVIDUAL or ORGANIZATION"
    )
    country: Optional[str] = None
    reason: Optional[str] = None
    url: Optional[str] = None

    @validator("match_score")
    def validate_match_score(cls, v):
        if v > 0.9:
            return "CRITICAL"
        elif v > 0.7:
            return "HIGH"
        elif v > 0.5:
            return "MEDIUM"
        return "LOW"


class ComplianceResult(BaseModel):
    """Complete Compliance Analysis Result"""

    transaction_id: str = Field(..., description="Transaction identifier")
    compliance_score: float = Field(default=1.0, ge=0.0, le=1.0)

    # Sanctions screening
    sanctions_matches: List[SanctionsMatch] = Field(default_factory=list)
    pep_matches: List[SanctionsMatch] = Field(default_factory=list)
    adverse_media_matches: List[SanctionsMatch] = Field(default_factory=list)

    # Compliance violations
    violations: List[ComplianceViolation] = Field(default_factory=list)

    # Regulatory checks
    ctr_required: bool = Field(
        default=False, description="Currency Transaction Report required"
    )
    sar_required: bool = Field(
        default=False, description="Suspicious Activity Report required"
    )
    travel_rule_applies: bool = Field(default=False)

    # Geographic risks
    high_risk_countries: List[str] = Field(default_factory=list)
    embargoed_countries: List[str] = Field(default_factory=list)

    # Decision
    is_compliant: bool = Field(default=True)
    decision: str = Field(default="PASS", description="PASS, HOLD, or REJECT")
    decision_reasoning: str = Field(..., description="Reasoning behind decision")

    # Metadata
    analysis_timestamp: datetime = Field(default_factory=datetime.now)
    analyzing_agent: str = Field(default="compliance_agent")
    regulations_applied: List[Regulation] = Field(default_factory=list)

    @property
    def has_sanctions_hit(self) -> bool:
        return len(self.sanctions_matches) > 0

    @property
    def has_pep_exposure(self) -> bool:
        return len(self.pep_matches) > 0

    @property
    def requires_reporting(self) -> bool:
        return self.ctr_required or self.sar_required

    def get_reporting_requirements(self) -> Dict[str, bool]:
        """Get all reporting requirements"""
        return {
            "ctr_required": self.ctr_required,
            "sar_required": self.sar_required,
            "travel_rule": self.travel_rule_applies,
            "sanctions_reporting": self.has_sanctions_hit,
        }
