# src/models/risk_models.py
"""
Risk management models for trading system.
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from decimal import Decimal
from enum import Enum
from pydantic import BaseModel, Field, ConfigDict, validator, field_validator
import uuid
import numpy as np


class RiskLevel(str, Enum):
    """Risk level classification."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    EXTREME = "extreme"


class RiskMetrics(BaseModel):
    """Comprehensive risk metrics."""

    metrics_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.now)
    portfolio_id: str

    # Value at Risk metrics
    var_95_1d: Decimal = Field(default=Decimal("0.0"))
    var_99_1d: Decimal = Field(default=Decimal("0.0"))
    cvar_95_1d: Decimal = Field(default=Decimal("0.0"))
    cvar_99_1d: Decimal = Field(default=Decimal("0.0"))

    # Volatility metrics
    portfolio_volatility: float = Field(default=0.0)
    beta: float = Field(default=0.0)
    correlation_matrix: Dict[str, Dict[str, float]] = Field(default_factory=dict)

    # Leverage and concentration
    gross_leverage: float = Field(default=0.0)
    net_leverage: float = Field(default=0.0)
    concentration_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    herfindahl_index: float = Field(default=0.0, ge=0.0, le=1.0)

    # Liquidity risk
    liquidity_ratio: float = Field(default=0.0)
    bid_ask_spread_avg: Decimal = Field(default=Decimal("0.0"))

    # Stress test results
    stress_losses: Dict[str, Decimal] = Field(default_factory=dict)

    # Overall risk assessment
    risk_score: float = Field(default=0.0, ge=0.0, le=100.0)
    risk_level: RiskLevel = Field(default=RiskLevel.LOW)
    warnings: List[str] = Field(default_factory=list)

    model_config = ConfigDict(json_encoders={Decimal: str})


class ValueAtRisk(BaseModel):
    """Value at Risk calculation result."""

    var_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime
    portfolio_id: str
    confidence_level: float = Field(default=0.95, ge=0.0, le=1.0)
    time_horizon: int = Field(default=1, description="Days")

    # VaR metrics
    historical_var: Decimal = Field(default=Decimal("0.0"))
    parametric_var: Decimal = Field(default=Decimal("0.0"))
    monte_carlo_var: Decimal = Field(default=Decimal("0.0"))
    final_var: Decimal = Field(default=Decimal("0.0"))

    # Component VaR (risk contribution by position)
    component_var: Dict[str, Decimal] = Field(default_factory=dict)

    # Backtesting
    backtest_result: Optional[Dict[str, Any]] = None
    exceptions: int = Field(default=0)
    exception_rate: float = Field(default=0.0, ge=0.0, le=1.0)

    # Metadata
    calculation_method: str = Field(default="historical")
    lookback_period: int = Field(default=252)
    is_valid: bool = Field(default=True)

    @field_validator("confidence_level")
    @classmethod
    def validate_confidence_level(cls, v: float) -> float:
        if not 0.5 <= v <= 0.999:
            raise ValueError("Confidence level must be between 0.5 and 0.999")
        return v


class ExpectedShortfall(BaseModel):
    """Expected Shortfall (Conditional VaR) model."""

    es_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime
    portfolio_id: str
    confidence_level: float = Field(default=0.975, ge=0.0, le=1.0)

    # ES metrics
    historical_es: Decimal = Field(default=Decimal("0.0"))
    parametric_es: Decimal = Field(default=Decimal("0.0"))
    final_es: Decimal = Field(default=Decimal("0.0"))

    # Tail risk metrics
    tail_index: Optional[float] = None
    expected_shortfall_ratio: Optional[float] = None

    model_config = ConfigDict(json_encoders={Decimal: str})


class StressTestScenario(BaseModel):
    """Stress test scenario definition."""

    scenario_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    description: str

    # Scenario parameters
    market_shock_pct: Dict[str, float] = Field(default_factory=dict)
    correlation_shock: Optional[float] = None
    volatility_shock: Optional[float] = None
    liquidity_shock: Optional[float] = None

    # Historical scenarios
    historical_period: Optional[str] = None  # e.g., "2008-09-15:2008-12-31"
    severity: RiskLevel = Field(default=RiskLevel.MEDIUM)

    # Metadata
    probability: float = Field(default=0.01, ge=0.0, le=1.0)
    is_active: bool = Field(default=True)


class StressTestResult(BaseModel):
    """Stress test execution result."""

    result_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime
    portfolio_id: str
    scenario: StressTestScenario

    # Loss metrics
    estimated_loss: Decimal = Field(default=Decimal("0.0"))
    loss_percentage: float = Field(default=0.0)
    worst_position_loss: Dict[str, Decimal] = Field(default_factory=dict)

    # Impact analysis
    capital_adequacy_ratio: Optional[float] = None
    liquidity_impact: Optional[float] = None

    # Recommendations
    recommendations: List[str] = Field(default_factory=list)
    risk_mitigation_actions: List[str] = Field(default_factory=list)

    # Execution metadata
    execution_time_ms: int = Field(default=0)
    is_passed: bool = Field(default=True)

    model_config = ConfigDict(json_encoders={Decimal: str})


class RiskLimit(BaseModel):
    """Risk limit definition."""

    limit_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    description: str

    # Limit parameters
    limit_type: str  # e.g., "position_size", "var", "concentration", "leverage"
    metric: str  # e.g., "absolute", "percentage", "ratio"
    threshold: Decimal
    time_horizon: Optional[str] = None  # e.g., "daily", "weekly", "intraday"

    # Enforcement
    soft_limit: Optional[Decimal] = None
    hard_limit: Optional[Decimal] = None
    action_on_breach: str = Field(default="alert", description="alert, reduce, block")

    # Applicability
    applies_to: List[str] = Field(default_factory=list)  # portfolio_ids, symbols, etc.
    is_active: bool = Field(default=True)

    # Monitoring
    current_value: Decimal = Field(default=Decimal("0.0"))
    is_breached: bool = Field(default=False)
    last_checked: datetime = Field(default_factory=datetime.now)

    model_config = ConfigDict(json_encoders={Decimal: str})
