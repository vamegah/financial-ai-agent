"""
Transaction Models extracted from SWIFT messages
"""

from pydantic import BaseModel, Field, validator
from typing import Any, Dict, List, Optional
from datetime import datetime
from enum import Enum


class TransactionType(str, Enum):
    CUSTOMER_CREDIT = "customer_credit"
    BANK_TRANSFER = "bank_transfer"
    CASH_LETTER = "cash_letter"
    SECURITIES = "securities"
    DOCUMENTARY_CREDIT = "documentary_credit"
    GUARANTEE = "guarantee"


class TransactionStatus(str, Enum):
    PENDING = "pending"
    VALIDATED = "validated"
    SUSPECTED_FRAUD = "suspected_fraud"
    SANCTIONS_HIT = "sanctions_hit"
    COMPLIANCE_HOLD = "compliance_hold"
    PROCESSED = "processed"
    REJECTED = "rejected"


class TransactionParty(BaseModel):
    """Transaction Party Information"""

    name: Optional[str] = None
    account: Optional[str] = None
    bic: Optional[str] = None
    address: Optional[str] = None
    country: Optional[str] = None
    is_intermediary: bool = False

    @validator("bic")
    def validate_bic(cls, v):
        if v and len(v) not in [8, 11]:
            raise ValueError("BIC must be 8 or 11 characters")
        return v


class FinancialTransaction(BaseModel):
    """Complete Financial Transaction"""

    transaction_id: str = Field(..., description="Unique transaction identifier")
    swift_message_id: str = Field(..., description="Reference to SWIFT message")
    message_type: str = Field(..., description="SWIFT MT type")

    # Amount information
    amount: float = Field(..., gt=0)
    currency: str = Field(..., min_length=3, max_length=3)
    exchange_rate: Optional[float] = None
    equivalent_amount_usd: Optional[float] = None

    # Date information
    value_date: datetime = Field(..., description="Value date from field 32A")
    booking_date: datetime = Field(default_factory=datetime.now)

    # Parties
    ordering_customer: TransactionParty
    ordering_institution: Optional[TransactionParty] = None
    beneficiary_customer: TransactionParty
    beneficiary_institution: Optional[TransactionParty] = None
    intermediaries: List[TransactionParty] = Field(default_factory=list)

    # Transaction details
    charges_paid_by: str = Field(default="SHA", description="SHA, BEN, or OUR")
    remittance_info: Optional[str] = None
    sender_to_receiver_info: Optional[str] = None

    # Status
    status: TransactionStatus = Field(default=TransactionStatus.PENDING)
    processing_history: List[Dict[str, Any]] = Field(default_factory=list)

    # Risk indicators
    is_high_value: bool = Field(default=False)
    is_urgent: bool = Field(default=False)
    involves_high_risk_country: bool = Field(default=False)

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}

    @validator("amount")
    def check_high_value(cls, v, values):
        if v > 1000000:  # $1M threshold
            values["is_high_value"] = True
        return v

    def add_processing_step(self, step: str, agent: str, result: Dict[str, Any]):
        """Add processing step to history"""
        self.processing_history.append(
            {
                "timestamp": datetime.now().isoformat(),
                "step": step,
                "agent": agent,
                "result": result,
            }
        )
