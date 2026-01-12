"""
Trading API Routes for Agentic Alpha
Endpoints for trade execution, order management, and portfolio operations.
"""

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, Query
from fastapi.responses import JSONResponse
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import uuid
import logging

from ...core.trading_framework import TradingFramework
from ...orchestration.orchestrator import MultiAgentOrchestrator
from ...state_management.state_manager import StateManager
from ...models.trading_models import (
    OrderRequest,
    OrderResponse,
    Portfolio,
    Trade,
    ExecutionReport,
    MarketOrder,
    LimitOrder,
)

logger = logging.getLogger(__name__)

router = APIRouter()


# Dependencies
def get_trading_framework():
    from ...api.main import get_trading_framework

    return get_trading_framework()


def get_orchestrator():
    from ...api.main import get_orchestrator

    return get_orchestrator()


def get_state_manager():
    from ...api.main import get_state_manager

    return get_state_manager()


@router.post("/orders", response_model=OrderResponse)
async def create_order(
    order_request: OrderRequest,
    background_tasks: BackgroundTasks,
    trading_framework: TradingFramework = Depends(get_trading_framework),
    orchestrator: MultiAgentOrchestrator = Depends(get_orchestrator),
):
    """
    Create a new trading order

    This endpoint submits an order to the multi-agent trading system.
    The order goes through analysis, risk check, and compliance validation
    before execution.
    """
    try:
        # Generate order ID
        order_id = f"ORD-{uuid.uuid4().hex[:8].upper()}"

        logger.info(
            f"Creating order {order_id}: {order_request.symbol} {order_request.side} {order_request.quantity}"
        )

        # Submit order to trading framework
        order_result = await trading_framework.submit_order(
            order_id=order_id, order_request=order_request
        )

        # If immediate execution is requested, process in background
        if order_request.execution_type == "immediate":
            background_tasks.add_task(
                orchestrator.process_order, order_id, order_request
            )

        return OrderResponse(
            order_id=order_id,
            status="submitted",
            timestamp=datetime.now(),
            details={
                "symbol": order_request.symbol,
                "side": order_request.side,
                "quantity": order_request.quantity,
                "order_type": order_request.order_type,
                "message": "Order submitted for processing",
            },
        )

    except Exception as e:
        logger.error(f"Order creation failed: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/orders/{order_id}", response_model=ExecutionReport)
async def get_order_status(
    order_id: str, trading_framework: TradingFramework = Depends(get_trading_framework)
):
    """
    Get order status and execution details
    """
    try:
        order_status = await trading_framework.get_order_status(order_id)

        if not order_status:
            raise HTTPException(status_code=404, detail=f"Order {order_id} not found")

        return ExecutionReport(**order_status)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get order status: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/orders", response_model=List[ExecutionReport])
async def list_orders(
    symbol: Optional[str] = Query(None, description="Filter by symbol"),
    status: Optional[str] = Query(None, description="Filter by status"),
    start_date: Optional[datetime] = Query(None, description="Start date filter"),
    end_date: Optional[datetime] = Query(None, description="End date filter"),
    limit: int = Query(100, ge=1, le=1000),
    trading_framework: TradingFramework = Depends(get_trading_framework),
):
    """
    List orders with filtering options
    """
    try:
        orders = await trading_framework.list_orders(
            symbol=symbol,
            status=status,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
        )

        return [ExecutionReport(**order) for order in orders]

    except Exception as e:
        logger.error(f"Failed to list orders: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/orders/{order_id}/cancel")
async def cancel_order(
    order_id: str, trading_framework: TradingFramework = Depends(get_trading_framework)
):
    """
    Cancel a pending order
    """
    try:
        success = await trading_framework.cancel_order(order_id)

        if not success:
            raise HTTPException(
                status_code=400, detail=f"Failed to cancel order {order_id}"
            )

        return {
            "order_id": order_id,
            "status": "cancelled",
            "timestamp": datetime.now(),
            "message": "Order cancellation requested",
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Order cancellation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/portfolio", response_model=Portfolio)
async def get_portfolio(
    trading_framework: TradingFramework = Depends(get_trading_framework),
):
    """
    Get current portfolio holdings and metrics
    """
    try:
        portfolio = await trading_framework.get_portfolio()
        return Portfolio(**portfolio)

    except Exception as e:
        logger.error(f"Failed to get portfolio: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/portfolio/positions")
async def get_positions(
    symbol: Optional[str] = Query(None, description="Filter by symbol"),
    trading_framework: TradingFramework = Depends(get_trading_framework),
):
    """
    Get detailed position information
    """
    try:
        positions = await trading_framework.get_positions(symbol=symbol)
        return positions

    except Exception as e:
        logger.error(f"Failed to get positions: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/portfolio/rebalance")
async def rebalance_portfolio(
    target_allocation: Dict[str, float],
    background_tasks: BackgroundTasks,
    max_trades: int = Query(10, ge=1, le=50),
    trading_framework: TradingFramework = Depends(get_trading_framework),
    orchestrator: MultiAgentOrchestrator = Depends(get_orchestrator),
):
    """
    Rebalance portfolio to target allocation

    This triggers the multi-agent system to analyze and execute
    the rebalancing trades.
    """
    try:
        # Validate target allocation
        total_weight = sum(target_allocation.values())
        if abs(total_weight - 1.0) > 0.01:  # Allow small rounding errors
            raise HTTPException(
                status_code=400,
                detail=f"Target allocation must sum to 1.0 (got {total_weight:.4f})",
            )

        rebalance_id = f"REB-{uuid.uuid4().hex[:8].upper()}"

        logger.info(f"Initiating portfolio rebalance {rebalance_id}")

        # Submit rebalance request
        background_tasks.add_task(
            orchestrator.rebalance_portfolio,
            rebalance_id,
            target_allocation,
            max_trades,
        )

        return {
            "rebalance_id": rebalance_id,
            "status": "initiated",
            "timestamp": datetime.now(),
            "target_allocation": target_allocation,
            "message": "Portfolio rebalance initiated. Check status via monitoring endpoint.",
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Rebalance failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/trades", response_model=List[Trade])
async def get_trade_history(
    symbol: Optional[str] = Query(None, description="Filter by symbol"),
    start_date: Optional[datetime] = Query(None, description="Start date filter"),
    end_date: Optional[datetime] = Query(None, description="End date filter"),
    limit: int = Query(100, ge=1, le=1000),
    trading_framework: TradingFramework = Depends(get_trading_framework),
):
    """
    Get trade history with filtering options
    """
    try:
        trades = await trading_framework.get_trade_history(
            symbol=symbol, start_date=start_date, end_date=end_date, limit=limit
        )

        return [Trade(**trade) for trade in trades]

    except Exception as e:
        logger.error(f"Failed to get trade history: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/market/analyze")
async def analyze_market(
    symbols: List[str],
    analysis_type: str = Query(
        "technical", description="Analysis type: technical, fundamental, sentiment"
    ),
    orchestrator: MultiAgentOrchestrator = Depends(get_orchestrator),
):
    """
    Request market analysis for specific symbols

    Triggers the market analyst agent to perform analysis.
    """
    try:
        analysis_id = f"ANL-{uuid.uuid4().hex[:8].upper()}"

        # Submit analysis request
        analysis_result = await orchestrator.analyze_market(
            analysis_id=analysis_id, symbols=symbols, analysis_type=analysis_type
        )

        return {
            "analysis_id": analysis_id,
            "status": "completed",
            "timestamp": datetime.now(),
            "symbols": symbols,
            "analysis_type": analysis_type,
            "results": analysis_result,
        }

    except Exception as e:
        logger.error(f"Market analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/market/quotes")
async def get_market_quotes(
    symbols: List[str] = Query(..., description="List of symbols to get quotes for"),
    trading_framework: TradingFramework = Depends(get_trading_framework),
):
    """
    Get real-time market quotes for symbols
    """
    try:
        quotes = await trading_framework.get_market_quotes(symbols)
        return quotes

    except Exception as e:
        logger.error(f"Failed to get market quotes: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/strategy/execute")
async def execute_strategy(
    strategy_name: str,
    parameters: Dict[str, Any],
    background_tasks: BackgroundTasks,
    orchestrator: MultiAgentOrchestrator = Depends(get_orchestrator),
):
    """
    Execute a trading strategy

    Triggers the multi-agent system to execute a predefined trading strategy.
    """
    try:
        strategy_id = f"STR-{uuid.uuid4().hex[:8].upper()}"

        logger.info(f"Executing strategy {strategy_name} with ID {strategy_id}")

        # Submit strategy execution
        background_tasks.add_task(
            orchestrator.execute_strategy, strategy_id, strategy_name, parameters
        )

        return {
            "strategy_id": strategy_id,
            "strategy_name": strategy_name,
            "status": "initiated",
            "timestamp": datetime.now(),
            "message": f"Strategy '{strategy_name}' execution initiated",
        }

    except Exception as e:
        logger.error(f"Strategy execution failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/system/status")
async def get_trading_system_status(
    trading_framework: TradingFramework = Depends(get_trading_framework),
    orchestrator: MultiAgentOrchestrator = Depends(get_orchestrator),
):
    """
    Get current trading system status and metrics
    """
    try:
        # Get framework status
        framework_status = await trading_framework.get_status()

        # Get orchestrator status
        orchestrator_status = orchestrator.get_status()

        return {
            "timestamp": datetime.now(),
            "trading_framework": framework_status,
            "orchestrator": orchestrator_status,
            "system": {
                "status": "operational",
                "active_orders": framework_status.get("active_orders", 0),
                "total_trades_today": framework_status.get("trades_today", 0),
                "total_pnl": framework_status.get("total_pnl", 0),
            },
        }

    except Exception as e:
        logger.error(f"Failed to get system status: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
