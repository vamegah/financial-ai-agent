"""
API Module for Agentic Alpha Trading System
FastAPI-based REST API and WebSocket endpoints for multi-agent trading system.
"""

from .main import app
from .routes.trading import router as trading_router
from .routes.risk import router as risk_router
from .routes.compliance import router as compliance_router
from .routes.monitoring import router as monitoring_router
from .websocket.market_data import MarketDataWebSocket
from .websocket.execution_stream import ExecutionWebSocket

__all__ = [
    "app",
    "trading_router",
    "risk_router",
    "compliance_router",
    "monitoring_router",
    "MarketDataWebSocket",
    "ExecutionWebSocket",
]
