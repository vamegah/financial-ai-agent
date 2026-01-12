"""
Pydantic Models for SWIFT Messages
"""

from pydantic import BaseModel, Field, validator
from typing import Dict, List, Optional, Any
from datetime import datetime
from enum import Enum


class SWIFTMessage(BaseModel):
    """Complete SWIFT Message Model"""

    raw_message: str = Field(..., description="Original SWIFT message text")
    message_type: str = Field(..., description="SWIFT message type (e.g., 103, 202)")
    sender_bic: str = Field(..., description="Sender BIC code")
    receiver_bic: str = Field(..., description="Receiver BIC code")
    message_priority: str = Field(default="N", description="Message priority (N, U, S)")
    direction: str = Field(
        ..., description="Message direction (I=Incoming, O=Outgoing)"
    )

    # Blocks
    basic_header: Dict[str, Any] = Field(default_factory=dict)
    application_header: Dict[str, Any] = Field(default_factory=dict)
    user_header: Dict[str, Any] = Field(default_factory=dict)
    text_block: Dict[str, str] = Field(default_factory=dict)
    trailer: Dict[str, Any] = Field(default_factory=dict)

    # Metadata
    received_timestamp: datetime = Field(default_factory=datetime.now)
    session_number: Optional[str] = None
    sequence_number: Optional[str] = None

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}

    @validator("sender_bic", "receiver_bic")
    def validate_bic_length(cls, v):
        if len(v) != 8 and len(v) != 11:
            raise ValueError("BIC must be 8 or 11 characters")
        return v.upper()

    @property
    def is_urgent(self) -> bool:
        return self.message_priority == "U"

    @property
    def category(self) -> str:
        from src.core.message_types import MessageCategory

        return MessageCategory.get_category(self.message_type)


class ParsedField(BaseModel):
    """Parsed SWIFT Field"""

    tag: str = Field(..., description="Field tag (e.g., 20, 32A)")
    content: str = Field(..., description="Field content")
    line_number: int = Field(..., description="Line number in message")
    is_mandatory: bool = Field(default=False)
    validation_status: str = Field(default="PENDING")
    validation_errors: List[str] = Field(default_factory=list)


class MessageValidationResult(BaseModel):
    """Message Validation Results"""

    message_id: str
    is_valid: bool = False
    validation_score: float = Field(default=0.0, ge=0.0, le=1.0)
    missing_mandatory_fields: List[str] = Field(default_factory=list)
    format_errors: List[Dict[str, str]] = Field(default_factory=list)
    syntax_errors: List[Dict[str, str]] = Field(default_factory=list)
    warnings: List[Dict[str, str]] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
