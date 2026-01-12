# src/core/trading_framework.py
"""
Core trading framework for Agentic Alpha system.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Set, Callable
from decimal import Decimal
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum

import redis
from celery import Celery
from pydantic import ValidationError
from sqlalchemy.orm import Session

from src.models.trading_models import Portfolio, Position, Account
from src.models.market_models import MarketData, MarketTick, MarketBar
from src.models.order_models import Order, OrderStatus, OrderBook
from src.models.risk_models import RiskMetrics, RiskLimit
from src.models.compliance_models import ComplianceCheck, AuditTrailEntry

logger = logging.getLogger(__name__)


class TradingMode(str, Enum):
    """Trading system modes."""

    PAPER = "paper"
    LIVE = "live"
    BACKTEST = "backtest"
    SIMULATION = "simulation"


@dataclass
class TradingContext:
    """Context for trading operations."""

    mode: TradingMode = TradingMode.PAPER
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)
    user_id: Optional[str] = None
    portfolio_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class TradingFramework:
    """
    Core trading framework coordinating all trading activities.
    """

    def __init__(
        self, db_session: Session, redis_client: redis.Redis, config: Dict[str, Any]
    ):
        self.db_session = db_session
        self.redis_client = redis_client
        self.config = config

        # Core components
        self.market_data_feed = None
        self.execution_engine = None
        self.risk_manager = None
        self.compliance_engine = None
        self.agent_orchestrator = None

        # State management
        self.portfolios: Dict[str, Portfolio] = {}
        self.accounts: Dict[str, Account] = {}
        self.order_books: Dict[str, OrderBook] = {}
        self.active_positions: Dict[str, Position] = {}

        # Performance tracking
        self.metrics: Dict[str, Any] = {
            "total_trades": 0,
            "total_volume": Decimal("0.0"),
            "total_pnl": Decimal("0.0"),
            "start_time": datetime.now(),
            "uptime_seconds": 0,
        }

        # Task management
        self.tasks: Set[asyncio.Task] = set()
        self.executor = ThreadPoolExecutor(max_workers=10)

        # Event handlers
        self.event_handlers: Dict[str, List[Callable]] = {
            "market_data": [],
            "order_update": [],
            "position_update": [],
            "risk_alert": [],
            "compliance_violation": [],
        }

        # Initialize Celery for async tasks
        self.celery_app = Celery(
            "trading_framework",
            broker=config.get("redis_url", "redis://localhost:6379/0"),
            backend=config.get("redis_url", "redis://localhost:6379/0"),
        )

        # Configure Celery
        self.celery_app.conf.update(
            task_serializer="json",
            accept_content=["json"],
            result_serializer="json",
            timezone="UTC",
            enable_utc=True,
            task_track_started=True,
            task_time_limit=30,
            task_soft_time_limit=25,
            worker_max_tasks_per_child=1000,
            worker_prefetch_multiplier=1,
        )

        logger.info(
            f"Trading Framework initialized in {config.get('mode', 'paper')} mode"
        )

    async def initialize(self) -> bool:
        """Initialize trading framework components."""
        try:
            logger.info("Initializing Trading Framework...")

            # Load portfolios and accounts
            await self._load_portfolios()
            await self._load_accounts()

            # Initialize components
            await self._initialize_market_data()
            await self._initialize_execution_engine()
            await self._initialize_risk_manager()
            await self._initialize_compliance_engine()
            await self._initialize_agent_orchestrator()

            # Start background tasks
            await self._start_background_tasks()

            logger.info("Trading Framework initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize Trading Framework: {str(e)}")
            return False

    async def _load_portfolios(self) -> None:
        """Load portfolios from database."""
        try:
            # In production, this would query the database
            # For now, create sample portfolios
            sample_portfolio = Portfolio(
                portfolio_id="portfolio_001",
                name="Alpha Strategy Portfolio",
                account_id="account_001",
                total_value=Decimal("1000000.00"),
                cash_balance=Decimal("200000.00"),
                max_leverage=2.0,
            )
            self.portfolios[sample_portfolio.portfolio_id] = sample_portfolio

            # Initialize order book for portfolio
            self.order_books[sample_portfolio.portfolio_id] = OrderBook(
                portfolio_id=sample_portfolio.portfolio_id
            )

            logger.info(f"Loaded portfolio: {sample_portfolio.name}")

        except Exception as e:
            logger.error(f"Failed to load portfolios: {str(e)}")

    async def _load_accounts(self) -> None:
        """Load trading accounts."""
        try:
            sample_account = Account(
                account_id="account_001",
                name="Primary Trading Account",
                broker="Alpaca",
                paper_trading=True,
                equity=Decimal("1000000.00"),
                max_daily_loss=Decimal("0.05"),
            )
            self.accounts[sample_account.account_id] = sample_account
            logger.info(f"Loaded account: {sample_account.name}")

        except Exception as e:
            logger.error(f"Failed to load accounts: {str(e)}")

    async def _initialize_market_data(self) -> None:
        """Initialize market data feed."""
        from .market_infrastructure import MarketDataFeed

        self.market_data_feed = MarketDataFeed(
            redis_client=self.redis_client, config=self.config
        )
        await self.market_data_feed.initialize()
        logger.info("Market Data Feed initialized")

    async def _initialize_execution_engine(self) -> None:
        """Initialize execution engine."""
        from .execution_engine import ExecutionEngine

        self.execution_engine = ExecutionEngine(
            db_session=self.db_session,
            redis_client=self.redis_client,
            config=self.config,
        )
        await self.execution_engine.initialize()
        logger.info("Execution Engine initialized")

    async def _initialize_risk_manager(self) -> None:
        """Initialize risk management system."""
        # This would be implemented in risk_management module
        logger.info("Risk Manager initialized")

    async def _initialize_compliance_engine(self) -> None:
        """Initialize compliance engine."""
        # This would be implemented in compliance module
        logger.info("Compliance Engine initialized")

    async def _initialize_agent_orchestrator(self) -> None:
        """Initialize agent orchestrator."""
        # This would be implemented in orchestration module
        logger.info("Agent Orchestrator initialized")

    async def _start_background_tasks(self) -> None:
        """Start background monitoring tasks."""
        tasks = [
            self._monitor_market_data(),
            self._monitor_positions(),
            self._monitor_risk_limits(),
            self._update_performance_metrics(),
        ]

        for task_func in tasks:
            task = asyncio.create_task(task_func)
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)

        logger.info(f"Started {len(tasks)} background tasks")

    async def _monitor_market_data(self) -> None:
        """Monitor market data stream."""
        while True:
            try:
                # Subscribe to market data updates
                # In production, this would use Redis pub/sub or WebSocket
                await asyncio.sleep(1)

                # Update positions with latest prices
                await self._update_position_prices()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Market data monitoring error: {str(e)}")
                await asyncio.sleep(5)

    async def _update_position_prices(self) -> None:
        """Update position prices from market data."""
        if not self.market_data_feed:
            return

        for position_id, position in self.active_positions.items():
            try:
                price = await self.market_data_feed.get_current_price(position.symbol)
                if price:
                    position.update_market_value(price)

                    # Check stop loss / take profit
                    await self._check_position_triggers(position)

            except Exception as e:
                logger.error(f"Failed to update position {position_id}: {str(e)}")

    async def _check_position_triggers(self, position: Position) -> None:
        """Check if position triggers need to be executed."""
        try:
            # Check stop loss
            if position.stop_loss and position.current_price <= position.stop_loss:
                logger.info(f"Stop loss triggered for {position.symbol}")
                await self._close_position(position, reason="stop_loss")

            # Check take profit
            if position.take_profit and position.current_price >= position.take_profit:
                logger.info(f"Take profit triggered for {position.symbol}")
                await self._close_position(position, reason="take_profit")

        except Exception as e:
            logger.error(f"Error checking position triggers: {str(e)}")

    async def _close_position(self, position: Position, reason: str) -> None:
        """Close a position."""
        try:
            # Create market order to close position
            order = Order(
                portfolio_id=position.portfolio_id,
                account_id=self.portfolios[position.portfolio_id].account_id,
                symbol=position.symbol,
                asset_class=position.asset_class,
                order_type="market",
                side="sell" if position.quantity > 0 else "buy",
                quantity=abs(position.quantity),
                created_by="system",
                metadata={"close_reason": reason},
            )

            # Submit order
            await self.submit_order(order)

            logger.info(f"Closed position {position.position_id} for reason: {reason}")

        except Exception as e:
            logger.error(f"Failed to close position {position.position_id}: {str(e)}")

    async def _monitor_positions(self) -> None:
        """Monitor active positions."""
        while True:
            try:
                # Check position concentrations
                for portfolio_id, portfolio in self.portfolios.items():
                    positions = [
                        p
                        for p in self.active_positions.values()
                        if p.portfolio_id == portfolio_id
                    ]

                    if positions:
                        total_value = sum(p.market_value for p in positions)

                        for position in positions:
                            concentration = position.market_value / total_value
                            if concentration > portfolio.max_position_concentration:
                                logger.warning(
                                    f"Position concentration exceeded for {position.symbol}: "
                                    f"{concentration:.2%} > {portfolio.max_position_concentration:.2%}"
                                )

                await asyncio.sleep(30)  # Check every 30 seconds

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Position monitoring error: {str(e)}")
                await asyncio.sleep(30)

    async def _monitor_risk_limits(self) -> None:
        """Monitor risk limits."""
        while True:
            try:
                # Check leverage limits
                for portfolio_id, portfolio in self.portfolios.items():
                    positions = [
                        p
                        for p in self.active_positions.values()
                        if p.portfolio_id == portfolio_id
                    ]

                    if positions and portfolio.cash_balance > 0:
                        gross_exposure = sum(abs(p.market_value) for p in positions)
                        net_exposure = sum(p.market_value for p in positions)

                        gross_leverage = gross_exposure / portfolio.total_value
                        net_leverage = net_exposure / portfolio.total_value

                        if gross_leverage > portfolio.max_leverage:
                            logger.warning(
                                f"Gross leverage limit exceeded for {portfolio_id}: "
                                f"{gross_leverage:.2f} > {portfolio.max_leverage:.2f}"
                            )

                await asyncio.sleep(60)  # Check every minute

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Risk limit monitoring error: {str(e)}")
                await asyncio.sleep(60)

    async def _update_performance_metrics(self) -> None:
        """Update performance metrics."""
        while True:
            try:
                self.metrics["uptime_seconds"] = (
                    datetime.now() - self.metrics["start_time"]
                ).total_seconds()

                # Calculate total P&L
                total_pnl = Decimal("0.0")
                for position in self.active_positions.values():
                    total_pnl += position.unrealized_pnl

                self.metrics["total_pnl"] = total_pnl

                await asyncio.sleep(10)  # Update every 10 seconds

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Metrics update error: {str(e)}")
                await asyncio.sleep(10)

    async def submit_order(
        self, order: Order, context: Optional[TradingContext] = None
    ) -> Dict[str, Any]:
        """
        Submit a trading order through the full pipeline.

        Process:
        1. Validate order
        2. Check compliance
        3. Assess risk
        4. Route to execution
        5. Update positions
        """
        try:
            if not context:
                context = TradingContext()

            logger.info(f"Submitting order {order.order_id} for {order.symbol}")

            # Step 1: Order validation
            validation_result = await self._validate_order(order)
            if not validation_result["valid"]:
                return {
                    "success": False,
                    "order_id": order.order_id,
                    "error": validation_result["error"],
                    "timestamp": datetime.now(),
                }

            # Step 2: Compliance check
            compliance_result = await self._check_compliance(order, context)
            if not compliance_result["passed"]:
                return {
                    "success": False,
                    "order_id": order.order_id,
                    "error": f"Compliance violation: {compliance_result.get('violation', 'Unknown')}",
                    "requires_manual_review": compliance_result.get(
                        "requires_manual_review", False
                    ),
                    "timestamp": datetime.now(),
                }

            # Step 3: Risk assessment
            risk_result = await self._assess_risk(order, context)
            if not risk_result["approved"]:
                return {
                    "success": False,
                    "order_id": order.order_id,
                    "error": f"Risk limit exceeded: {risk_result.get('limit', 'Unknown')}",
                    "timestamp": datetime.now(),
                }

            # Step 4: Execute order
            execution_result = await self._execute_order(order, context)

            if execution_result["success"]:
                # Step 5: Update positions
                await self._update_positions(order, execution_result)

                # Step 6: Update portfolio
                await self._update_portfolio(order, execution_result)

                # Step 7: Log audit trail
                await self._log_audit_trail(order, context, execution_result)

                logger.info(f"Order {order.order_id} executed successfully")

                # Notify event handlers
                await self._notify_event_handlers(
                    "order_update",
                    {"order": order, "execution": execution_result, "context": context},
                )

            return execution_result

        except Exception as e:
            logger.error(f"Order submission failed: {str(e)}")
            return {
                "success": False,
                "order_id": order.order_id if "order" in locals() else "unknown",
                "error": str(e),
                "timestamp": datetime.now(),
            }

    async def _validate_order(self, order: Order) -> Dict[str, Any]:
        """Validate order parameters."""
        try:
            # Check portfolio exists
            if order.portfolio_id not in self.portfolios:
                return {
                    "valid": False,
                    "error": f"Portfolio {order.portfolio_id} not found",
                }

            # Check account exists
            if order.account_id not in self.accounts:
                return {
                    "valid": False,
                    "error": f"Account {order.account_id} not found",
                }

            # Check quantity
            if order.quantity <= 0:
                return {"valid": False, "error": "Quantity must be positive"}

            # Check price for limit orders
            if order.order_type == "limit" and not order.price:
                return {"valid": False, "error": "Limit orders require a price"}

            # Check stop price for stop orders
            if order.order_type in ["stop", "stop_limit"] and not order.stop_price:
                return {"valid": False, "error": "Stop orders require a stop price"}

            return {"valid": True, "error": None}

        except Exception as e:
            return {"valid": False, "error": str(e)}

    async def _check_compliance(
        self, order: Order, context: TradingContext
    ) -> Dict[str, Any]:
        """Check order against compliance rules."""
        # This would integrate with the compliance engine
        # For now, implement basic checks

        try:
            # Check market hours (simplified)
            current_hour = datetime.now().hour
            if not (9 <= current_hour < 16):  # 9 AM to 4 PM
                return {
                    "passed": False,
                    "violation": "Trading outside market hours",
                    "requires_manual_review": True,
                }

            # Check order size
            portfolio = self.portfolios.get(order.portfolio_id)
            if portfolio:
                order_notional = order.calculate_notional()
                if order_notional > portfolio.total_value * Decimal("0.1"):  # 10% limit
                    return {
                        "passed": False,
                        "violation": "Order size exceeds 10% of portfolio value",
                        "requires_manual_review": True,
                    }

            return {"passed": True, "violation": None, "requires_manual_review": False}

        except Exception as e:
            return {
                "passed": False,
                "violation": f"Compliance check error: {str(e)}",
                "requires_manual_review": True,
            }

    async def _assess_risk(
        self, order: Order, context: TradingContext
    ) -> Dict[str, Any]:
        """Assess risk of order."""
        # This would integrate with the risk manager
        # For now, implement basic risk checks

        try:
            portfolio = self.portfolios.get(order.portfolio_id)
            if not portfolio:
                return {"approved": False, "limit": "Portfolio not found"}

            # Calculate potential position after order
            current_position = next(
                (
                    p
                    for p in self.active_positions.values()
                    if p.portfolio_id == order.portfolio_id and p.symbol == order.symbol
                ),
                None,
            )

            new_quantity = Decimal("0.0")
            if current_position:
                if order.side in ["buy", "cover"]:
                    new_quantity = current_position.quantity + order.quantity
                else:  # sell, short
                    new_quantity = current_position.quantity - order.quantity
            else:
                new_quantity = (
                    order.quantity
                    if order.side in ["buy", "cover"]
                    else -order.quantity
                )

            # Estimate position value (using current market price)
            if self.market_data_feed:
                current_price = await self.market_data_feed.get_current_price(
                    order.symbol
                )
                if current_price:
                    position_value = abs(new_quantity) * current_price

                    # Check against portfolio limits
                    if position_value > portfolio.max_position_size:
                        return {
                            "approved": False,
                            "limit": f"Position size {position_value} exceeds limit {portfolio.max_position_size}",
                        }

            return {"approved": True, "limit": None}

        except Exception as e:
            return {"approved": False, "limit": f"Risk assessment error: {str(e)}"}

    async def _execute_order(
        self, order: Order, context: TradingContext
    ) -> Dict[str, Any]:
        """Execute order through execution engine."""
        if not self.execution_engine:
            return {
                "success": False,
                "error": "Execution engine not initialized",
                "order_id": order.order_id,
            }

        try:
            # Add to order book
            portfolio = self.portfolios.get(order.portfolio_id)
            if portfolio:
                order_book = self.order_books.get(order.portfolio_id)
                if order_book:
                    order_book.add_order(order)

            # Execute order
            execution_result = await self.execution_engine.execute_order(order, context)

            return execution_result

        except Exception as e:
            return {"success": False, "error": str(e), "order_id": order.order_id}

    async def _update_positions(
        self, order: Order, execution_result: Dict[str, Any]
    ) -> None:
        """Update positions based on order execution."""
        try:
            if not execution_result.get("success"):
                return

            portfolio_id = order.portfolio_id
            symbol = order.symbol

            # Find existing position
            position_key = f"{portfolio_id}_{symbol}"
            existing_position = self.active_positions.get(position_key)

            if existing_position:
                # Update existing position
                if order.side in ["buy", "cover"]:
                    # Calculate new average cost
                    total_quantity = existing_position.quantity + order.quantity
                    total_cost = (
                        existing_position.quantity * existing_position.average_cost
                        + order.quantity
                        * execution_result.get(
                            "average_price", order.price or Decimal("0.0")
                        )
                    )
                    new_avg_cost = (
                        total_cost / total_quantity
                        if total_quantity != 0
                        else Decimal("0.0")
                    )

                    existing_position.quantity = total_quantity
                    existing_position.average_cost = new_avg_cost

                else:  # sell, short
                    existing_position.quantity -= order.quantity

                # Remove position if quantity is zero
                if existing_position.quantity == 0:
                    del self.active_positions[position_key]
                else:
                    # Update market value
                    if self.market_data_feed:
                        current_price = await self.market_data_feed.get_current_price(
                            symbol
                        )
                        if current_price:
                            existing_position.update_market_value(current_price)

                    self.active_positions[position_key] = existing_position

            else:
                # Create new position for buy/cover
                if order.side in ["buy", "cover"]:
                    new_position = Position(
                        position_id=str(uuid.uuid4()),
                        portfolio_id=portfolio_id,
                        symbol=symbol,
                        asset_class=order.asset_class,
                        quantity=order.quantity,
                        average_cost=execution_result.get(
                            "average_price", order.price or Decimal("0.0")
                        ),
                        current_price=execution_result.get(
                            "average_price", order.price or Decimal("0.0")
                        ),
                    )

                    # Update market value
                    new_position.update_market_value(new_position.current_price)

                    self.active_positions[position_key] = new_position

        except Exception as e:
            logger.error(f"Failed to update positions: {str(e)}")

    async def _update_portfolio(
        self, order: Order, execution_result: Dict[str, Any]
    ) -> None:
        """Update portfolio after order execution."""
        try:
            portfolio = self.portfolios.get(order.portfolio_id)
            if not portfolio:
                return

            # Update cash balance
            order_notional = order.calculate_notional(
                use_price=execution_result.get("average_price")
            )

            if order.side in ["buy", "cover"]:
                portfolio.cash_balance -= order_notional
            else:  # sell, short
                portfolio.cash_balance += order_notional

            # Subtract fees
            fees = execution_result.get("fees", Decimal("0.0"))
            portfolio.cash_balance -= fees

            # Update total value
            portfolio.total_value = portfolio.cash_balance
            for position in self.active_positions.values():
                if position.portfolio_id == portfolio.portfolio_id:
                    portfolio.total_value += position.market_value

            portfolio.updated_at = datetime.now()

        except Exception as e:
            logger.error(f"Failed to update portfolio: {str(e)}")

    async def _log_audit_trail(
        self, order: Order, context: TradingContext, execution_result: Dict[str, Any]
    ) -> None:
        """Log audit trail entry."""
        try:
            audit_entry = AuditTrailEntry(
                event_type="order_executed",
                entity_type="order",
                entity_id=order.order_id,
                actor_id=context.user_id or "system",
                actor_type="user" if context.user_id else "system",
                after_state={
                    "order": order.dict(),
                    "execution_result": execution_result,
                    "portfolio_id": order.portfolio_id,
                },
                metadata=context.metadata,
            )

            # Store audit entry (in production, this would be in database)
            audit_key = f"audit:{audit_entry.audit_id}"
            self.redis_client.setex(
                audit_key, 86400 * 30, audit_entry.json()  # 30 days
            )

        except Exception as e:
            logger.error(f"Failed to log audit trail: {str(e)}")

    async def _notify_event_handlers(self, event_type: str, data: Any) -> None:
        """Notify registered event handlers."""
        handlers = self.event_handlers.get(event_type, [])
        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(data)
                else:
                    handler(data)
            except Exception as e:
                logger.error(f"Event handler error: {str(e)}")

    def register_event_handler(self, event_type: str, handler: Callable) -> None:
        """Register an event handler."""
        if event_type not in self.event_handlers:
            self.event_handlers[event_type] = []
        self.event_handlers[event_type].append(handler)

    async def get_portfolio_summary(
        self, portfolio_id: str
    ) -> Optional[Dict[str, Any]]:
        """Get portfolio summary with positions."""
        portfolio = self.portfolios.get(portfolio_id)
        if not portfolio:
            return None

        positions = [
            p.dict()
            for p in self.active_positions.values()
            if p.portfolio_id == portfolio_id
        ]

        return {
            "portfolio": portfolio.dict(),
            "positions": positions,
            "total_positions": len(positions),
            "cash_balance": float(portfolio.cash_balance),
            "total_value": float(portfolio.total_value),
            "unrealized_pnl": sum(
                float(p.unrealized_pnl)
                for p in self.active_positions.values()
                if p.portfolio_id == portfolio_id
            ),
        }

    async def shutdown(self) -> None:
        """Gracefully shutdown trading framework."""
        logger.info("Shutting down Trading Framework...")

        # Cancel all background tasks
        for task in self.tasks:
            task.cancel()

        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)

        # Shutdown components
        if self.market_data_feed:
            await self.market_data_feed.shutdown()

        if self.execution_engine:
            await self.execution_engine.shutdown()

        # Close database session
        if self.db_session:
            self.db_session.close()

        logger.info("Trading Framework shutdown complete")
