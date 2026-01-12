# src/models/financial_models.py
from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any, Union
from datetime import datetime, date
from enum import Enum
from decimal import Decimal


class Currency(str, Enum):
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    JPY = "JPY"
    CHF = "CHF"
    CAD = "CAD"
    AUD = "AUD"
    CNY = "CNY"


class MarketSector(str, Enum):
    TECHNOLOGY = "Technology"
    HEALTHCARE = "Healthcare"
    FINANCIALS = "Financials"
    CONSUMER_DISCRETIONARY = "Consumer Discretionary"
    CONSUMER_STAPLES = "Consumer Staples"
    ENERGY = "Energy"
    INDUSTRIALS = "Industrials"
    MATERIALS = "Materials"
    UTILITIES = "Utilities"
    REAL_ESTATE = "Real Estate"
    COMMUNICATION_SERVICES = "Communication Services"


class AssetClass(str, Enum):
    EQUITY = "Equity"
    FIXED_INCOME = "Fixed Income"
    CASH = "Cash"
    COMMODITIES = "Commodities"
    REAL_ESTATE = "Real Estate"
    ALTERNATIVES = "Alternatives"
    CRYPTO = "Cryptocurrency"


class Timeframe(str, Enum):
    INTRADAY = "intraday"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"


class MarketDataPoint(BaseModel):
    """Single market data point"""

    timestamp: datetime
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: Optional[float] = None
    volume: Optional[int] = None
    adj_close: Optional[float] = None

    @validator("close")
    def validate_price(cls, v):
        if v is not None and v <= 0:
            raise ValueError("Price must be positive")
        return v


class CompanyProfile(BaseModel):
    """Company profile information"""

    symbol: str
    name: str
    description: str
    sector: MarketSector
    industry: str
    country: str
    exchange: str
    market_cap: Optional[float] = None
    employees: Optional[int] = None
    website: Optional[str] = None
    ceo: Optional[str] = None
    founded_year: Optional[int] = None
    ipo_date: Optional[date] = None

    # Financial metrics
    pe_ratio: Optional[float] = None
    forward_pe: Optional[float] = None
    peg_ratio: Optional[float] = None
    price_to_sales: Optional[float] = None
    price_to_book: Optional[float] = None
    ev_to_ebitda: Optional[float] = None
    dividend_yield: Optional[float] = None
    beta: Optional[float] = None

    @validator("market_cap")
    def validate_market_cap(cls, v):
        if v is not None and v < 0:
            raise ValueError("Market cap cannot be negative")
        return v


class EconomicIndicator(BaseModel):
    """Economic indicator data"""

    indicator_id: str
    name: str
    country: str
    frequency: str  # "monthly", "quarterly", "yearly"
    unit: str
    release_date: datetime
    value: float
    previous_value: Optional[float] = None
    forecast: Optional[float] = None
    change: Optional[float] = None
    change_percentage: Optional[float] = None
    source: str

    class Config:
        json_schema_extra = {
            "example": {
                "indicator_id": "GDP_US",
                "name": "Gross Domestic Product",
                "country": "United States",
                "frequency": "quarterly",
                "unit": "Billion USD",
                "release_date": "2024-01-01T00:00:00",
                "value": 22000.0,
                "change_percentage": 2.1,
            }
        }


class FinancialStatement(BaseModel):
    """Financial statement (Income Statement, Balance Sheet, Cash Flow)"""

    statement_type: str  # "income_statement", "balance_sheet", "cash_flow"
    period: str  # "Q1 2024", "FY 2023"
    currency: Currency = Currency.USD
    data_points: Dict[str, float]  # Metric name -> value

    @validator("data_points")
    def validate_financial_data(cls, v):
        for key, value in v.items():
            # Some metrics can be negative (e.g., net income loss)
            # but most should be positive
            if key in ["assets", "liabilities", "revenue", "expenses"] and value < 0:
                raise ValueError(f"{key} cannot be negative")
        return v
