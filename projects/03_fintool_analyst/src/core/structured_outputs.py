# src/core/structured_outputs.py
from pydantic import BaseModel, Field, validator, ConfigDict
from typing import Optional, List, Dict, Any, Union, Type, TypeVar
from datetime import datetime, date
from enum import Enum
import json
from decimal import Decimal
import re

T = TypeVar("T", bound=BaseModel)


class PydanticOutput(BaseModel):
    """Base class for structured outputs"""

    pass


class StructuredOutput(BaseModel):
    """Base class for structured outputs with additional utilities"""

    def to_json_safe(self) -> Dict[str, Any]:
        """Convert to JSON-safe dict"""
        return json.loads(self.model_dump_json())


class FinancialOutputMixin:
    """Mixin for financial output models"""

    @validator("*", pre=True)
    def empty_string_to_none(cls, v):
        if v == "":
            return None
        return v

    @classmethod
    def validate_json(cls, json_str: str) -> bool:
        """Validate JSON string against model"""
        try:
            cls.model_validate_json(json_str)
            return True
        except:
            return False

    def to_rich_dict(self) -> Dict[str, Any]:
        """Convert to dict with additional formatting"""
        result = self.model_dump()
        # Add formatting for display
        for key, value in result.items():
            if isinstance(value, float):
                # Format financial numbers
                if abs(value) >= 1_000_000_000:
                    result[f"{key}_formatted"] = f"${value/1_000_000_000:.2f}B"
                elif abs(value) >= 1_000_000:
                    result[f"{key}_formatted"] = f"${value/1_000_000:.2f}M"
                elif abs(value) >= 1_000:
                    result[f"{key}_formatted"] = f"${value/1_000:.2f}K"
                elif abs(value) < 0.01:
                    result[f"{key}_formatted"] = f"{value:.4f}"
                else:
                    result[f"{key}_formatted"] = f"{value:.2f}"
        return result


class FinancialMetric(BaseModel):
    """Base financial metric"""

    name: str
    value: float
    unit: str = ""
    description: Optional[str] = None
    trend: Optional[str] = None  # "up", "down", "stable"
    benchmark: Optional[float] = None
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class CompanyFinancials(BaseModel, FinancialOutputMixin):
    """Company financial data"""

    company_name: str
    ticker: str
    period: str  # "Q1 2024", "FY 2023"

    # Income Statement
    revenue: float
    gross_profit: float
    operating_income: float
    net_income: float
    eps: Optional[float] = None

    # Balance Sheet
    total_assets: float
    total_liabilities: float
    shareholders_equity: float
    cash_and_equivalents: float

    # Cash Flow
    operating_cash_flow: float
    investing_cash_flow: float
    financing_cash_flow: float
    free_cash_flow: float

    # Key Ratios
    gross_margin: float = Field(ge=0.0, le=1.0)
    operating_margin: float
    net_margin: float
    roe: Optional[float] = None  # Return on Equity
    roa: Optional[float] = None  # Return on Assets
    debt_to_equity: float

    # Metadata
    data_source: str
    as_of_date: date
    currency: str = "USD"

    @validator("gross_margin", "operating_margin", "net_margin")
    def validate_margins(cls, v):
        if not 0 <= v <= 1:
            raise ValueError("Margin must be between 0 and 1")
        return v

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "company_name": "Apple Inc.",
                "ticker": "AAPL",
                "period": "Q4 2023",
                "revenue": 89498000000,
                "gross_profit": 40424000000,
                "net_income": 22956000000,
                "eps": 1.46,
            }
        }
    )


class InvestmentRecommendation(BaseModel, FinancialOutputMixin):
    """Investment recommendation"""

    symbol: str
    company_name: str
    recommendation: str = Field(..., pattern="^(BUY|SELL|HOLD|STRONG_BUY|STRONG_SELL)$")
    target_price: float
    current_price: float
    upside_potential: float  # Percentage

    # Analysis components
    valuation_score: int = Field(ge=1, le=10)
    growth_score: int = Field(ge=1, le=10)
    profitability_score: int = Field(ge=1, le=10)
    risk_score: int = Field(ge=1, le=10)
    overall_score: int = Field(ge=1, le=10)

    # Rationale
    key_strengths: List[str]
    key_risks: List[str]
    catalyst: Optional[str] = None
    time_horizon: str = Field(..., pattern="^(SHORT_TERM|MEDIUM_TERM|LONG_TERM)$")

    # Metadata
    analyst: str
    report_date: datetime
    confidence_level: float = Field(ge=0.0, le=1.0)

    @property
    def upside_percentage(self) -> float:
        """Calculate upside percentage"""
        return ((self.target_price - self.current_price) / self.current_price) * 100


class PortfolioAnalysis(BaseModel, FinancialOutputMixin):
    """Portfolio analysis results"""

    portfolio_id: str
    analysis_date: datetime
    total_value: float
    total_cost: float
    total_pnl: float
    total_pnl_percentage: float

    # Asset Allocation
    allocation_by_asset_class: Dict[str, float]
    allocation_by_sector: Dict[str, float]
    allocation_by_region: Dict[str, float]

    # Risk Metrics
    portfolio_beta: float
    portfolio_volatility: float
    sharpe_ratio: Optional[float] = None
    sortino_ratio: Optional[float] = None
    value_at_risk_95: Optional[float] = None
    max_drawdown: Optional[float] = None

    # Performance
    cagr: Optional[float] = None  # Compound Annual Growth Rate
    total_return: float
    benchmark_comparison: Dict[str, float]  # vs SPY, vs benchmark

    # Holdings Analysis
    top_holdings: List[Dict[str, Any]]
    worst_performers: List[Dict[str, Any]]
    best_performers: List[Dict[str, Any]]

    # Recommendations
    rebalancing_suggestions: List[Dict[str, Any]]
    risk_warnings: List[str]
    opportunities: List[str]


class MarketResearchReport(BaseModel, FinancialOutputMixin):
    """Market research report"""

    report_id: str
    title: str
    executive_summary: str
    research_date: datetime

    # Market Analysis
    market_size: Optional[float] = None
    market_growth_rate: Optional[float] = None
    key_trends: List[str]
    competitive_landscape: Dict[str, Any]

    # Company Analysis
    companies_covered: List[Dict[str, Any]]
    comparative_analysis: Dict[str, Any]

    # Financial Analysis
    industry_metrics: Dict[str, FinancialMetric]
    valuation_analysis: Dict[str, Any]

    # Investment Thesis
    investment_thesis: str
    key_risks: List[str]
    regulatory_environment: Optional[str] = None

    # Recommendations
    sector_outlook: str  # "Bullish", "Bearish", "Neutral"
    top_picks: List[Dict[str, Any]]
    stocks_to_avoid: List[Dict[str, Any]]

    # Sources
    data_sources: List[str]
    assumptions: List[str]
    disclaimer: str = "This is for informational purposes only. Not investment advice."


class OutputValidator:
    """Validator for structured outputs"""

    @staticmethod
    def validate_against_schema(data: Dict[str, Any], model_class: Type[T]) -> T:
        """Validate data against Pydantic model"""
        try:
            return model_class.model_validate(data)
        except Exception as e:
            raise ValueError(f"Validation failed: {str(e)}")

    @staticmethod
    def extract_and_validate_json(
        text: str, model_class: Type[T], json_pattern: str = r"```json\n(.*?)\n```"
    ) -> T:
        """Extract JSON from text and validate"""
        import re

        # Try to extract JSON from markdown code block
        match = re.search(json_pattern, text, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            # Try to find JSON directly
            json_str = text

        try:
            data = json.loads(json_str)
            return model_class.model_validate(data)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON: {str(e)}")
        except Exception as e:
            raise ValueError(f"Validation failed: {str(e)}")

    @staticmethod
    def fix_common_issues(json_str: str) -> str:
        """Fix common JSON issues"""
        fixes = [
            (r"(\w+):", r'"\1":'),  # Add quotes to keys
            (r"'", '"'),  # Replace single quotes with double quotes
            (r"None", "null"),  # Replace Python None with JSON null
            (r"True", "true"),  # Replace Python True with JSON true
            (r"False", "false"),  # Replace Python False with JSON false
        ]

        for pattern, replacement in fixes:
            json_str = re.sub(pattern, replacement, json_str)

        return json_str


class ResponseFormatter:
    """Format structured outputs for display"""

    @staticmethod
    def format_financial_table(data: List[Dict[str, Any]], title: str = "") -> str:
        """Format financial data as a table"""
        if not data:
            return ""

        headers = list(data[0].keys())
        col_widths = {header: len(header) for header in headers}

        # Calculate column widths
        for row in data:
            for header in headers:
                value = str(row.get(header, ""))
                col_widths[header] = max(col_widths[header], len(value))

        # Build table
        lines = []
        if title:
            lines.append(f"\n{title}")
            lines.append("=" * sum(col_widths.values() + len(headers) * 3))

        # Header
        header_line = " | ".join(header.ljust(col_widths[header]) for header in headers)
        lines.append(header_line)
        lines.append("-" * len(header_line))

        # Rows
        for row in data:
            row_line = " | ".join(
                str(row.get(header, "")).ljust(col_widths[header]) for header in headers
            )
            lines.append(row_line)

        return "\n".join(lines)

    @staticmethod
    def format_metric_with_trend(metric: FinancialMetric) -> str:
        """Format a financial metric with trend indicator"""
        trend_symbol = {"up": "[UP]", "down": "[DOWN]", "stable": "[STABLE]"}.get(
            metric.trend, ""
        )

        benchmark_info = ""
        if metric.benchmark is not None:
            diff = metric.value - metric.benchmark
            diff_pct = (diff / metric.benchmark * 100) if metric.benchmark != 0 else 0
            benchmark_info = f" (Benchmark: {metric.benchmark:.2f}{metric.unit}, Diff: {diff_pct:+.1f}%)"

        confidence_str = (
            f" [{metric.confidence*100:.0f}% confidence]"
            if metric.confidence < 1.0
            else ""
        )

        return f"{metric.name}: {metric.value:.2f}{metric.unit} {trend_symbol}{benchmark_info}{confidence_str}"
