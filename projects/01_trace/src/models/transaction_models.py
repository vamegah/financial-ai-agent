from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
import uuid


class TransactionType(str, Enum):
    WIRE_TRANSFER = "wire_transfer"
    ACH_TRANSFER = "ach_transfer"
    CREDIT_CARD = "credit_card"
    DEBIT_CARD = "debit_card"
    CRYPTOCURRENCY = "cryptocurrency"
    CHECK = "check"
    CASH = "cash"


class Currency(str, Enum):
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    JPY = "JPY"
    CNY = "CNY"
    BTC = "BTC"
    ETH = "ETH"


class Transaction(BaseModel):
    """Base transaction model"""

    transaction_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: TransactionType
    amount: Decimal = Field(gt=0, max_digits=20, decimal_places=8)
    currency: Currency = Currency.USD
    sender_id: str
    sender_name: str
    sender_account: str
    sender_country: str
    recipient_id: str
    recipient_name: str
    recipient_account: str
    recipient_country: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    description: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @validator("amount")
    def validate_amount(cls, v):
        if v <= 0:
            raise ValueError("Amount must be positive")
        return v


class EnrichedTransaction(Transaction):
    """Transaction with enriched data from external sources"""

    sender_risk_score: Optional[float] = None
    recipient_risk_score: Optional[float] = None
    historical_volume: Optional[Decimal] = None
    average_transaction_size: Optional[Decimal] = None
    pep_status: Optional[bool] = None
    business_relationship: Optional[str] = None
    industry_risk: Optional[str] = None

    class Config:
        from_attributes = True
