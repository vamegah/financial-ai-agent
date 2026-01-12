# src/models/market_models.py
"""
Market data models for Agentic Alpha system.
"""

from datetime import datetime
from decimal import Decimal
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field


class MarketData(BaseModel):
    """Base market data model"""

    symbol: str
    timestamp: datetime
    exchange: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MarketTick(BaseModel):
    """Market tick data"""

    symbol: str
    timestamp: datetime
    price: Decimal
    volume: Decimal
    bid: Optional[Decimal] = None
    ask: Optional[Decimal] = None
    exchange: Optional[str] = None


class MarketBar(BaseModel):
    """Market bar (OHLCV) data"""

    symbol: str
    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    timeframe: str  # e.g., "1m", "5m", "1h", "1d"
    exchange: Optional[str] = None


class MarketEvent(BaseModel):
    """Market event model"""

    event_id: str
    symbol: str
    timestamp: datetime
    event_type: str  # e.g., "halt", "split", "dividend", "earnings"
    data: Dict[str, Any] = Field(default_factory=dict)
    exchange: Optional[str] = None
