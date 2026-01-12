from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime, timezone
from enum import Enum


class ComplianceStatus(str, Enum):
    PASS = "pass"
    WARNING = "warning"
    FAIL = "fail"
    MANUAL_REVIEW = "manual_review"


class Regulation(str, Enum):
    AML = "anti_money_laundering"
    KYC = "know_your_customer"
    OFAC = "office_of_foreign_assets_control"
    FATF = "financial_action_task_force"
    GDPR = "general_data_protection_regulation"
    PCI_DSS = "payment_card_industry_data_security_standard"


class ComplianceCheck(BaseModel):
    """Individual compliance check result"""

    regulation: Regulation
    status: ComplianceStatus
    requirements: List[str]
    findings: List[str] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)
    rule_violations: List[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SanctionsCheck(BaseModel):
    """Sanctions screening result"""

    screened_entities: List[str]
    matches: List[Dict] = Field(default_factory=list)
    match_type: Optional[str] = None
    confidence: float = Field(ge=0, le=1)
    source_lists: List[str]
    is_cleared: bool = False
    screening_notes: Optional[str] = None


class ComplianceReport(BaseModel):
    """Complete compliance report"""

    transaction_id: str
    overall_status: ComplianceStatus
    checks: List[ComplianceCheck] = Field(default_factory=list)
    sanctions_check: Optional[SanctionsCheck] = None
    pep_check: Optional[Dict] = None
    adverse_media: Optional[List[Dict]] = None
    recommendations: List[str] = Field(default_factory=list)
    required_documentation: List[str] = Field(default_factory=list)
    regulator_notifications: List[str] = Field(default_factory=list)
    audit_trail: List[Dict] = Field(default_factory=list)
