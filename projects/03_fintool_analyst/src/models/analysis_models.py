# src/models/analysis_models.py
from pydantic import BaseModel, Field, validator
from typing import List, Dict, Optional, Any, Union
from datetime import datetime
from enum import Enum
from decimal import Decimal


class AnalysisType(str, Enum):
    TECHNICAL = "technical"
    FUNDAMENTAL = "fundamental"
    QUANTITATIVE = "quantitative"
    RISK = "risk"
    VALUATION = "valuation"
    SENTIMENT = "sentiment"


class TechnicalIndicator(BaseModel):
    """Technical analysis indicator"""

    name: str
    value: float
    signal: str  # "buy", "sell", "neutral"
    strength: float = Field(ge=0.0, le=1.0)  # Signal strength
    timeframe: str

    @validator("signal")
    def validate_signal(cls, v):
        if v not in ["buy", "sell", "neutral"]:
            raise ValueError("Signal must be 'buy', 'sell', or 'neutral'")
        return v


class FundamentalScore(BaseModel):
    """Fundamental analysis score"""

    category: str
    score: int = Field(ge=1, le=10)
    weight: float = Field(ge=0.0, le=1.0)
    reasoning: str
    metrics_used: List[str]


class RiskFactor(BaseModel):
    """Individual risk factor"""

    name: str
    severity: str  # "low", "medium", "high", "critical"
    impact: float = Field(ge=0.0, le=10.0)
    likelihood: float = Field(ge=0.0, le=1.0)
    description: str
    mitigation: Optional[str] = None


class RiskAssessment(BaseModel):
    """Risk assessment results"""

    overall_risk_score: float = Field(ge=0.0, le=100.0)
    risk_level: str  # "low", "medium", "high", "very_high"

    # Component risks
    market_risk: float = Field(ge=0.0, le=100.0)
    credit_risk: float = Field(ge=0.0, le=100.0)
    liquidity_risk: float = Field(ge=0.0, le=100.0)
    operational_risk: float = Field(ge=0.0, le=100.0)

    # Risk factors
    key_risk_factors: List[str]
    mitigation_strategies: List[str]
    stress_test_results: Optional[Dict[str, Any]] = None
    risk_factors: Optional[List[RiskFactor]] = None

    @validator("risk_level")
    def validate_risk_level(cls, v):
        valid_levels = ["low", "medium", "high", "very_high"]
        if v not in valid_levels:
            raise ValueError(f"Risk level must be one of {valid_levels}")
        return v


class ValuationModel(BaseModel):
    """Valuation model output"""

    model_name: str
    fair_value: float
    confidence: float = Field(ge=0.0, le=1.0)
    assumptions: Dict[str, Any]
    sensitivity_analysis: Optional[Dict[str, Any]] = None

    @property
    def margin_of_safety(self) -> Optional[float]:
        """Calculate margin of safety if current price is provided"""
        if hasattr(self, "current_price"):
            return ((self.fair_value - self.current_price) / self.current_price) * 100
        return None


class AnalysisResult(BaseModel):
    """Comprehensive analysis result"""

    analysis_id: str
    symbol: str
    analysis_type: AnalysisType
    timestamp: datetime
    analyst: str

    # Results
    summary: str
    key_findings: List[str]
    recommendations: List[str]
    confidence_score: float = Field(ge=0.0, le=1.0)

    # Detailed analysis
    technical_indicators: Optional[List[TechnicalIndicator]] = None
    fundamental_scores: Optional[List[FundamentalScore]] = None
    risk_assessment: Optional[RiskAssessment] = None
    valuation_models: Optional[List[ValuationModel]] = None

    # Data sources
    data_sources: List[str]
    limitations: List[str]

    # Metadata
    processing_time: Optional[float] = None
    model_version: str = "1.0"

    @property
    def overall_score(self) -> Optional[float]:
        """Calculate overall score if available"""
        if self.fundamental_scores:
            total = sum(score.score * score.weight for score in self.fundamental_scores)
            weight_sum = sum(score.weight for score in self.fundamental_scores)
            return total / weight_sum if weight_sum > 0 else None
        return None


class ComparativeAnalysis(BaseModel):
    """Comparative analysis between multiple securities"""

    comparison_id: str
    symbols: List[str]
    comparison_date: datetime
    metrics: Dict[str, List[float]]  # Metric -> values for each symbol
    rankings: Dict[str, List[int]]  # Metric -> rankings (1-based)
    best_performers: Dict[str, str]  # Metric -> best symbol
    worst_performers: Dict[str, str]  # Metric -> worst symbol

    # Analysis
    relative_strengths: Dict[str, List[str]]  # Symbol -> strengths
    relative_weaknesses: Dict[str, List[str]]  # Symbol -> weaknesses
    pair_trades: Optional[List[Dict[str, Any]]] = None  # Suggested pair trades

    class Config:
        json_schema_extra = {
            "example": {
                "comparison_id": "comp-001",
                "symbols": ["AAPL", "MSFT", "GOOGL"],
                "comparison_date": "2024-01-15T00:00:00",
                "metrics": {"pe_ratio": [30.2, 35.1, 28.7], "roe": [0.15, 0.18, 0.12]},
            }
        }


class MarketSentiment(BaseModel):
    """Market sentiment analysis"""

    symbol: str
    timestamp: datetime

    # Sentiment scores (-1 to 1)
    overall_sentiment: float = Field(ge=-1.0, le=1.0)
    news_sentiment: Optional[float] = Field(ge=-1.0, le=1.0)
    social_sentiment: Optional[float] = Field(ge=-1.0, le=1.0)
    analyst_sentiment: Optional[float] = Field(ge=-1.0, le=1.0)

    # Data
    sentiment_sources: List[str]
    key_positive_events: List[str]
    key_negative_events: List[str]

    # Metrics
    sentiment_momentum: Optional[float] = None  # Change over time
    sentiment_volatility: Optional[float] = None

    @property
    def sentiment_label(self) -> str:
        """Convert sentiment score to label"""
        if self.overall_sentiment > 0.3:
            return "Bullish"
        elif self.overall_sentiment < -0.3:
            return "Bearish"
        else:
            return "Neutral"


class ResearchReport(BaseModel):
    """Research report output"""

    title: str
    symbol: Optional[str] = None
    report_type: str  # "company", "sector", "market", "thematic"
    timestamp: datetime
    author: str

    # Content
    executive_summary: str
    key_findings: List[str]
    detailed_analysis: str
    recommendations: List[str]

    # Data sources
    sources: List[str]
    confidence_level: float = Field(ge=0.0, le=1.0)

    # Metadata
    tags: List[str] = []
    target_audience: Optional[str] = None


class MarketAnalysis(BaseModel):
    """Market analysis output"""

    market_name: str
    timestamp: datetime
    period: str  # "daily", "weekly", "monthly", "quarterly"

    # Market metrics
    market_performance: float
    volatility_index: float
    trading_volume: Optional[float] = None

    # Sector performance
    sector_leaders: List[str]
    sector_laggards: List[str]

    # Market drivers
    key_drivers: List[str]
    risk_factors: List[str]

    # Outlook
    short_term_outlook: str
    long_term_outlook: str
    confidence: float = Field(ge=0.0, le=1.0)
