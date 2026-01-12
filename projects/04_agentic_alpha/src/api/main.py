"""
Main FastAPI Application for Agentic Alpha Trading System
Central API server with dependency injection, middleware, and routing.
"""

from fastapi import FastAPI, Depends, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional
import logging
import time
import uuid
from datetime import datetime

from .routes import trading, risk, compliance, monitoring
from ..core.trading_framework import TradingFramework
from ..orchestration.orchestrator import MultiAgentOrchestrator
from ..state_management.state_manager import StateManager

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global application state
app_state: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan manager for FastAPI application
    Handles startup and shutdown events
    """
    # Startup
    logger.info("🚀 Starting Agentic Alpha Trading System API...")

    try:
        # Initialize core systems
        app_state["startup_time"] = datetime.now()
        app_state["request_count"] = 0

        # Initialize trading framework
        app_state["trading_framework"] = TradingFramework()
        logger.info("✅ Trading framework initialized")

        # Initialize orchestrator
        app_state["orchestrator"] = MultiAgentOrchestrator()
        logger.info("✅ Multi-agent orchestrator initialized")

        # Initialize state manager
        app_state["state_manager"] = StateManager()
        logger.info("✅ State manager initialized")

        # Load configurations
        app_state["config"] = load_configurations()
        logger.info("✅ Configurations loaded")

        # Initialize WebSocket managers
        app_state["market_data_ws"] = {}
        app_state["execution_ws"] = {}

        logger.info("✅ Agentic Alpha API startup complete")

        yield

    except Exception as e:
        logger.error(f"❌ Startup failed: {str(e)}")
        raise

    finally:
        # Shutdown
        logger.info("🛑 Shutting down Agentic Alpha API...")

        # Cleanup WebSocket connections
        for ws_id in list(app_state.get("market_data_ws", {}).keys()):
            try:
                await app_state["market_data_ws"][ws_id].close()
            except:
                pass

        for ws_id in list(app_state.get("execution_ws", {}).keys()):
            try:
                await app_state["execution_ws"][ws_id].close()
            except:
                pass

        # Save state
        if "state_manager" in app_state:
            app_state["state_manager"].persist_all_state()

        logger.info("✅ Agentic Alpha API shutdown complete")


def load_configurations() -> Dict[str, Any]:
    """Load system configurations"""
    # In production, load from config files or environment variables
    return {
        "api": {
            "version": "1.0.0",
            "environment": "development",
            "rate_limit": {"requests_per_minute": 60, "burst_limit": 10},
        },
        "trading": {
            "default_currency": "USD",
            "max_position_size": 0.2,
            "risk_limits": {"max_daily_loss": 0.02, "max_position_loss": 0.05},
        },
        "agents": {
            "market_analyst": {"enabled": True, "model": "gpt-4"},
            "risk_assessor": {"enabled": True, "model": "gpt-4"},
            "compliance_agent": {"enabled": True, "model": "gpt-4"},
        },
    }


# Create FastAPI application
app = FastAPI(
    title="Agentic Alpha Trading System API",
    description="Multi-agent AI trading system with real-time market analysis, risk management, and compliance enforcement",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["*"]  # In production, specify trusted hosts
)


# Custom middleware for request tracking
@app.middleware("http")
async def track_requests(request: Request, call_next):
    """Middleware to track and log all requests"""
    request_id = str(uuid.uuid4())
    start_time = time.time()

    # Store request info in state
    app_state["request_count"] = app_state.get("request_count", 0) + 1

    # Add request ID to headers
    request.headers.__dict__["_list"].append((b"x-request-id", request_id.encode()))

    # Process request
    try:
        response = await call_next(request)

        # Calculate processing time
        process_time = time.time() - start_time

        # Add headers
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time"] = str(process_time)

        # Log request
        logger.info(
            f"Request {request_id}: {request.method} {request.url.path} "
            f"-> {response.status_code} ({process_time:.3f}s)"
        )

        return response

    except Exception as e:
        logger.error(f"Request {request_id} failed: {str(e)}")
        raise


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.status_code,
                "message": exc.detail,
                "request_id": request.headers.get("x-request-id", "unknown"),
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle validation errors"""
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": {
                "code": 422,
                "message": "Validation error",
                "details": exc.errors(),
                "request_id": request.headers.get("x-request-id", "unknown"),
            }
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle all other exceptions"""
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": {
                "code": 500,
                "message": "Internal server error",
                "request_id": request.headers.get("x-request-id", "unknown"),
            }
        },
    )


# Dependency functions
def get_trading_framework() -> TradingFramework:
    """Get trading framework instance"""
    return app_state["trading_framework"]


def get_orchestrator() -> MultiAgentOrchestrator:
    """Get orchestrator instance"""
    return app_state["orchestrator"]


def get_state_manager() -> StateManager:
    """Get state manager instance"""
    return app_state["state_manager"]


def get_config() -> Dict[str, Any]:
    """Get configuration"""
    return app_state["config"]


# Include routers
app.include_router(trading.router, prefix="/api/v1/trading", tags=["trading"])
app.include_router(risk.router, prefix="/api/v1/risk", tags=["risk"])
app.include_router(compliance.router, prefix="/api/v1/compliance", tags=["compliance"])
app.include_router(monitoring.router, prefix="/api/v1/monitoring", tags=["monitoring"])


# Root endpoint
@app.get("/", tags=["root"])
async def root():
    """Root endpoint with system information"""
    return {
        "service": "Agentic Alpha Trading System API",
        "version": app_state["config"]["api"]["version"],
        "environment": app_state["config"]["api"]["environment"],
        "status": "operational",
        "uptime": str(datetime.now() - app_state["startup_time"]),
        "requests_processed": app_state["request_count"],
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/health", tags=["health"])
async def health_check():
    """Health check endpoint"""
    health_status = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "components": {
            "trading_framework": "operational",
            "orchestrator": "operational",
            "state_manager": "operational",
            "database": "connected",  # Would check actual DB connection
        },
        "metrics": {
            "memory_usage": "normal",  # Would add actual metrics
            "cpu_usage": "normal",
        },
    }

    return health_status


@app.get("/api/v1/system/info", tags=["system"])
async def system_info(config: Dict[str, Any] = Depends(get_config)):
    """Get system information and configuration"""
    return {
        "system": {
            "name": "Agentic Alpha",
            "version": config["api"]["version"],
            "environment": config["api"]["environment"],
        },
        "trading": {
            "default_currency": config["trading"]["default_currency"],
            "max_position_size": config["trading"]["max_position_size"],
        },
        "agents": {
            "count": len(config["agents"]),
            "enabled_agents": [
                name
                for name, settings in config["agents"].items()
                if settings.get("enabled", False)
            ],
        },
    }


# WebSocket endpoints (mounted in separate routers)
@app.websocket("/ws/market-data")
async def market_data_websocket(websocket):
    """Market data WebSocket endpoint"""
    from .websocket.market_data import MarketDataWebSocket

    ws_handler = MarketDataWebSocket(app_state)
    await ws_handler.handle_connection(websocket)


@app.websocket("/ws/execution")
async def execution_websocket(websocket):
    """Execution stream WebSocket endpoint"""
    from .websocket.execution_stream import ExecutionWebSocket

    ws_handler = ExecutionWebSocket(app_state)
    await ws_handler.handle_connection(websocket)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app", host="0.0.0.0", port=8000, reload=True, log_level="info"
    )
