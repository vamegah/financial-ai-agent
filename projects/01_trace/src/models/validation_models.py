from pydantic import BaseModel, Field, validator
from typing import Dict, Optional, List, Any
from datetime import datetime, timezone
from decimal import Decimal


class ValidationGate(BaseModel):
    """Validation gate between workflow stages"""

    gate_id: str
    stage: str
    required_models: List[str]
    validation_rules: List[Dict[str, Any]]
    timeout_seconds: int = 30
    retry_count: int = 3
    is_blocking: bool = True


class ValidationResult(BaseModel):
    """Result of a validation gate check"""

    gate_id: str
    is_valid: bool
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = Field(default_factory=dict)


class WorkflowStage(BaseModel):
    """Definition of a workflow stage"""

    stage_id: str
    agent_type: str
    input_model: str
    output_model: str
    validation_gates: List[ValidationGate] = Field(default_factory=list)
    depends_on: List[str] = Field(default_factory=list)
    timeout: int = 60
    max_retries: int = 3
