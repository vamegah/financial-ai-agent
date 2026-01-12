import pytest
import asyncio
from typing import Dict, Any
from decimal import Decimal
from datetime import datetime

from src.models.transaction_models import Transaction, TransactionType, Currency


@pytest.fixture
def sample_transaction() -> Transaction:
    """Fixture for sample transaction"""
    return Transaction(
        type=TransactionType.WIRE_TRANSFER,
        amount=Decimal("50000.00"),
        currency=Currency.USD,
        sender_id="TEST_SENDER",
        sender_name="Test Sender Corp",
        sender_account="US123456789",
        sender_country="US",
        recipient_id="TEST_RECIPIENT",
        recipient_name="Test Recipient LLC",
        recipient_account="GB98MIDL07009312345678",
        recipient_country="GB",
        description="Test payment",
    )


@pytest.fixture
def high_risk_transaction() -> Transaction:
    """Fixture for high-risk transaction"""
    return Transaction(
        type=TransactionType.CREDIT_CARD,
        amount=Decimal("9999.00"),  # Just under reporting threshold
        currency=Currency.USD,
        sender_id="HIGH_RISK_SENDER",
        sender_name="Suspicious Entity",
        sender_account="CY17002001280000001200527600",
        sender_country="CY",
        recipient_id="HIGH_RISK_RECIPIENT",
        recipient_name="Questionable Imports",
        recipient_account="RU02044525600000040258",
        recipient_country="RU",
        description="Multiple payments",
    )


@pytest.fixture
def mock_llm_response():
    """Mock LLM responses for testing"""
    return {
        "fraud": {
            "overall_risk_score": 0.75,
            "risk_level": "high",
            "recommended_action": "review",
        },
        "sanctions": {"is_cleared": True, "confidence": 0.9},
    }
