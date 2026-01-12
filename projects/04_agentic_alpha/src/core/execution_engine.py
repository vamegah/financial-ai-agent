# src/core/execution_engine.py
"""
Execution engine for order routing and trade execution.
"""

import asyncio
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from decimal import Decimal
import uuid

import redis
import requests
from sqlalchemy.orm import Session
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from src.models.order_models import Order, OrderStatus, ExecutionReport
from src.core.trading_framework import TradingContext

logger = logging.getLogger(__name__)


class ExecutionEngine:
    """
    Smart order router and execution engine.
    Supports multiple brokers and execution algorithms.
    """

    def __init__(
        self, db_session: Session, redis_client: redis.Redis, config: Dict[str, Any]
    ):
        self.db_session = db_session
        self.redis_client = redis_client
        self.config = config

        # Broker configurations
        self.brokers: Dict[str, Dict[str, Any]] = config.get("brokers", {})
        self.active_brokers: Dict[str, Any] = {}

        # Execution algorithms
        self.algorithms: Dict[str, Any] = {
            "market": self._execute_market_order,
            "limit": self._execute_limit_order,
            "twap": self._execute_twap_order,
            "vwap": self._execute_vwap_order,
        }

        # Order routing logic
        self.routing_rules: List[Dict[str, Any]] = config.get("routing_rules", [])

        # Performance tracking
        self.metrics = {
            "total_orders": 0,
            "successful_orders": 0,
            "failed_orders": 0,
            "total_volume": Decimal("0.0"),
            "total_slippage": Decimal("0.0"),
            "total_fees": Decimal("0.0"),
            "avg_execution_time_ms": 0,
            "start_time": datetime.now(),
        }

        # Order queue
        self.order_queue = asyncio.Queue()
        self.processing_tasks: Dict[str, asyncio.Task] = {}

        # Initialize router
        self.router = OrderRouter(self.brokers, self.routing_rules, config)

        logger.info("Execution Engine initialized")

    async def initialize(self) -> bool:
        """Initialize execution engine."""
        try:
            logger.info("Initializing Execution Engine...")

            # Initialize broker connections
            for broker_name, broker_config in self.brokers.items():
                if await self._initialize_broker(broker_name, broker_config):
                    self.active_brokers[broker_name] = broker_config
                    logger.info(f"Initialized broker: {broker_name}")

            # Start order processing task
            asyncio.create_task(self._process_order_queue())

            logger.info(
                f"Execution Engine initialized with {len(self.active_brokers)} brokers"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to initialize Execution Engine: {str(e)}")
            return False

    async def _initialize_broker(
        self, broker_name: str, config: Dict[str, Any]
    ) -> bool:
        """Initialize connection to a broker."""
        try:
            if broker_name == "alpaca":
                # Test Alpaca connection
                api_key = config.get("api_key")
                api_secret = config.get("api_secret")
                base_url = config.get("base_url", "https://paper-api.alpaca.markets")

                if api_key and api_secret:
                    response = requests.get(
                        f"{base_url}/v2/account",
                        headers={
                            "APCA-API-KEY-ID": api_key,
                            "APCA-API-SECRET-KEY": api_secret,
                        },
                    )

                    if response.status_code == 200:
                        logger.info(f"Alpaca connection successful")
                        return True
                    else:
                        logger.error(f"Alpaca connection failed: {response.text}")
                        return False

            elif broker_name == "interactive_brokers":
                # IBKR would require TWS/Gateway connection
                logger.info(
                    f"Interactive Brokers configured (paper trading: {config.get('paper_trading', True)})"
                )
                return True

            elif broker_name == "coinbase":
                # Coinbase Pro connection
                api_key = config.get("api_key")
                api_secret = config.get("api_secret")

                if api_key and api_secret:
                    logger.info(f"Coinbase connection configured")
                    return True

            return False

        except Exception as e:
            logger.error(f"Failed to initialize broker {broker_name}: {str(e)}")
            return False

    async def execute_order(
        self, order: Order, context: TradingContext
    ) -> Dict[str, Any]:
        """
        Execute an order through the appropriate broker and algorithm.

        Returns:
            Dict with execution results including success flag, execution report, etc.
        """
        try:
            self.metrics["total_orders"] += 1

            # Validate order
            validation_result = await self._validate_order(order)
            if not validation_result["valid"]:
                self.metrics["failed_orders"] += 1
                return {
                    "success": False,
                    "order_id": order.order_id,
                    "error": validation_result["error"],
                    "timestamp": datetime.now(),
                }

            # Route order to appropriate broker
            routing_result = await self.router.route_order(order, context)
            if not routing_result["success"]:
                self.metrics["failed_orders"] += 1
                return {
                    "success": False,
                    "order_id": order.order_id,
                    "error": routing_result["error"],
                    "timestamp": datetime.now(),
                }

            broker_name = routing_result["broker"]
            broker_config = self.active_brokers.get(broker_name)

            if not broker_config:
                self.metrics["failed_orders"] += 1
                return {
                    "success": False,
                    "order_id": order.order_id,
                    "error": f"Broker {broker_name} not available",
                    "timestamp": datetime.now(),
                }

            # Get execution algorithm
            algorithm = self.algorithms.get(order.order_type)
            if not algorithm:
                algorithm = self._execute_market_order

            # Execute order
            start_time = datetime.now()

            execution_result = await algorithm(
                order=order,
                broker_name=broker_name,
                broker_config=broker_config,
                context=context,
            )

            execution_time = (datetime.now() - start_time).total_seconds() * 1000

            # Update metrics
            if execution_result["success"]:
                self.metrics["successful_orders"] += 1
                if execution_result.get("execution_report"):
                    report = execution_result["execution_report"]
                    self.metrics["total_volume"] += report.notional_value
                    self.metrics["total_fees"] += report.commission + report.fees
                    if report.slippage:
                        self.metrics["total_slippage"] += report.slippage

                # Update average execution time
                current_avg = self.metrics["avg_execution_time_ms"]
                total_orders = (
                    self.metrics["successful_orders"] + self.metrics["failed_orders"]
                )
                self.metrics["avg_execution_time_ms"] = (
                    current_avg * (total_orders - 1) + execution_time
                ) / total_orders

                logger.info(
                    f"Order {order.order_id} executed successfully in {execution_time:.2f}ms"
                )
            else:
                self.metrics["failed_orders"] += 1
                logger.error(
                    f"Order {order.order_id} failed: {execution_result.get('error')}"
                )

            return execution_result

        except Exception as e:
            self.metrics["failed_orders"] += 1
            logger.error(f"Order execution failed: {str(e)}")
            return {
                "success": False,
                "order_id": order.order_id,
                "error": str(e),
                "timestamp": datetime.now(),
            }

    async def _validate_order(self, order: Order) -> Dict[str, Any]:
        """Validate order before execution."""
        try:
            # Check required fields
            if not order.symbol:
                return {"valid": False, "error": "Symbol is required"}

            if order.quantity <= 0:
                return {"valid": False, "error": "Quantity must be positive"}

            # Check order type specific validations
            if order.order_type == "limit" and not order.price:
                return {
                    "valid": False,
                    "error": "Limit price is required for limit orders",
                }

            if order.order_type in ["stop", "stop_limit"] and not order.stop_price:
                return {
                    "valid": False,
                    "error": "Stop price is required for stop orders",
                }

            # Check time in force
            if order.time_in_force == "gtd" and not order.expire_time:
                return {
                    "valid": False,
                    "error": "Expire time is required for GTD orders",
                }

            if order.expire_time and order.expire_time < datetime.now():
                return {"valid": False, "error": "Order has already expired"}

            return {"valid": True, "error": None}

        except Exception as e:
            return {"valid": False, "error": str(e)}

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException,)),
    )
    async def _execute_market_order(
        self,
        order: Order,
        broker_name: str,
        broker_config: Dict[str, Any],
        context: TradingContext,
    ) -> Dict[str, Any]:
        """Execute a market order."""
        try:
            logger.info(f"Executing market order {order.order_id} via {broker_name}")

            if broker_name == "alpaca":
                return await self._execute_alpaca_market_order(
                    order, broker_config, context
                )
            elif broker_name == "interactive_brokers":
                return await self._execute_ibkr_market_order(
                    order, broker_config, context
                )
            elif broker_name == "coinbase":
                return await self._execute_coinbase_market_order(
                    order, broker_config, context
                )
            else:
                return await self._execute_simulated_order(
                    order, broker_config, context
                )

        except Exception as e:
            logger.error(f"Market order execution failed: {str(e)}")
            return {
                "success": False,
                "order_id": order.order_id,
                "error": str(e),
                "timestamp": datetime.now(),
            }

    async def _execute_alpaca_market_order(
        self, order: Order, broker_config: Dict[str, Any], context: TradingContext
    ) -> Dict[str, Any]:
        """Execute market order via Alpaca."""
        try:
            api_key = broker_config.get("api_key")
            api_secret = broker_config.get("api_secret")
            base_url = broker_config.get("base_url", "https://paper-api.alpaca.markets")

            # Prepare order request
            order_data = {
                "symbol": order.symbol,
                "qty": str(order.quantity),
                "side": order.side,
                "type": "market",
                "time_in_force": order.time_in_force,
                "client_order_id": order.order_id,
            }

            # Submit order
            response = requests.post(
                f"{base_url}/v2/orders",
                headers={"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": api_secret},
                json=order_data,
            )

            if response.status_code == 200:
                order_response = response.json()

                # Create execution report
                execution_report = ExecutionReport(
                    execution_id=str(uuid.uuid4()),
                    order_id=order.order_id,
                    timestamp=datetime.now(),
                    symbol=order.symbol,
                    executed_quantity=Decimal(str(order_response.get("filled_qty", 0))),
                    executed_price=Decimal(
                        str(order_response.get("filled_avg_price", 0))
                    ),
                    execution_venue="alpaca",
                    execution_id_external=order_response.get("id"),
                    commission=Decimal(str(order_response.get("commission", 0))),
                    fees=Decimal("0.0"),  # Alpaca includes fees in commission
                )

                return {
                    "success": True,
                    "order_id": order.order_id,
                    "execution_report": execution_report,
                    "broker_response": order_response,
                    "timestamp": datetime.now(),
                }
            else:
                error_msg = response.json().get("message", "Unknown error")
                return {
                    "success": False,
                    "order_id": order.order_id,
                    "error": f"Alpaca API error: {error_msg}",
                    "timestamp": datetime.now(),
                }

        except Exception as e:
            return {
                "success": False,
                "order_id": order.order_id,
                "error": f"Alpaca execution error: {str(e)}",
                "timestamp": datetime.now(),
            }

    async def _execute_ibkr_market_order(
        self, order: Order, broker_config: Dict[str, Any], context: TradingContext
    ) -> Dict[str, Any]:
        """Execute market order via Interactive Brokers (simulated for now)."""
        try:
            # Simulate execution (in production, this would use IBKR API)
            # Get current market price (would come from market data feed)
            current_price = Decimal("100.00")  # Simulated price

            # Simulate some slippage
            slippage = current_price * Decimal("0.0001")  # 1 basis point
            if order.side in ["buy", "cover"]:
                executed_price = current_price + slippage
            else:
                executed_price = current_price - slippage

            # Create execution report
            execution_report = ExecutionReport(
                execution_id=str(uuid.uuid4()),
                order_id=order.order_id,
                timestamp=datetime.now(),
                symbol=order.symbol,
                executed_quantity=order.quantity,
                executed_price=executed_price,
                execution_venue="ibkr_simulated",
                commission=Decimal("1.00"),  # Simulated commission
                fees=Decimal("0.0"),
                bid_price_at_execution=current_price - Decimal("0.01"),
                ask_price_at_execution=current_price + Decimal("0.01"),
                market_impact_cost=slippage * order.quantity,
                slippage=slippage,
            )

            return {
                "success": True,
                "order_id": order.order_id,
                "execution_report": execution_report,
                "timestamp": datetime.now(),
            }

        except Exception as e:
            return {
                "success": False,
                "order_id": order.order_id,
                "error": f"IBKR execution error: {str(e)}",
                "timestamp": datetime.now(),
            }

    async def _execute_coinbase_market_order(
        self, order: Order, broker_config: Dict[str, Any], context: TradingContext
    ) -> Dict[str, Any]:
        """Execute market order via Coinbase (for crypto)."""
        try:
            # Simulate execution for now
            current_price = Decimal("50000.00")  # Simulated BTC price

            execution_report = ExecutionReport(
                execution_id=str(uuid.uuid4()),
                order_id=order.order_id,
                timestamp=datetime.now(),
                symbol=order.symbol,
                executed_quantity=order.quantity,
                executed_price=current_price,
                execution_venue="coinbase_simulated",
                commission=Decimal("0.005") * order.quantity * current_price,  # 0.5%
                fees=Decimal("0.0"),
            )

            return {
                "success": True,
                "order_id": order.order_id,
                "execution_report": execution_report,
                "timestamp": datetime.now(),
            }

        except Exception as e:
            return {
                "success": False,
                "order_id": order.order_id,
                "error": f"Coinbase execution error: {str(e)}",
                "timestamp": datetime.now(),
            }

    async def _execute_simulated_order(
        self, order: Order, broker_config: Dict[str, Any], context: TradingContext
    ) -> Dict[str, Any]:
        """Execute simulated order (for paper trading)."""
        try:
            # Simulate execution with realistic parameters
            import random

            # Get simulated market price
            base_price = Decimal("100.00")
            if order.symbol == "AAPL":
                base_price = Decimal("185.50")
            elif order.symbol == "MSFT":
                base_price = Decimal("375.25")
            elif order.symbol == "GOOGL":
                base_price = Decimal("2750.75")

            # Add some random variation
            variation = base_price * Decimal(str(random.uniform(-0.001, 0.001)))
            executed_price = base_price + variation

            # Simulate slippage for market orders
            if order.order_type == "market":
                slippage = base_price * Decimal("0.0005")  # 5 basis points
                if order.side in ["buy", "cover"]:
                    executed_price += slippage
                else:
                    executed_price -= slippage

            # Calculate commission
            commission = Decimal("0.005") * order.quantity * executed_price  # 0.5%
            if commission < Decimal("1.00"):
                commission = Decimal("1.00")

            # Create execution report
            execution_report = ExecutionReport(
                execution_id=str(uuid.uuid4()),
                order_id=order.order_id,
                timestamp=datetime.now(),
                symbol=order.symbol,
                executed_quantity=order.quantity,
                executed_price=executed_price,
                execution_venue="simulated",
                commission=commission,
                fees=Decimal("0.0"),
                slippage=variation if order.order_type == "market" else Decimal("0.0"),
            )

            # Simulate processing delay
            await asyncio.sleep(random.uniform(0.05, 0.2))

            return {
                "success": True,
                "order_id": order.order_id,
                "execution_report": execution_report,
                "timestamp": datetime.now(),
            }

        except Exception as e:
            return {
                "success": False,
                "order_id": order.order_id,
                "error": f"Simulated execution error: {str(e)}",
                "timestamp": datetime.now(),
            }

    async def _execute_limit_order(
        self,
        order: Order,
        broker_name: str,
        broker_config: Dict[str, Any],
        context: TradingContext,
    ) -> Dict[str, Any]:
        """Execute a limit order."""
        # Similar to market order but with price limit
        # Implementation would check if limit price is reachable
        return await self._execute_simulated_order(order, broker_config, context)

    async def _execute_twap_order(
        self,
        order: Order,
        broker_name: str,
        broker_config: Dict[str, Any],
        context: TradingContext,
    ) -> Dict[str, Any]:
        """Execute a TWAP (Time Weighted Average Price) order."""
        # Split order into smaller chunks over time
        # This is a simplified implementation
        try:
            logger.info(f"Executing TWAP order {order.order_id}")

            # Split order into 5 chunks
            chunks = 5
            chunk_size = order.quantity / Decimal(str(chunks))
            chunk_interval = 60  # seconds between chunks

            execution_reports = []
            total_executed = Decimal("0.0")
            total_cost = Decimal("0.0")

            for i in range(chunks):
                # Create chunk order
                chunk_order = Order(
                    order_id=f"{order.order_id}_chunk_{i+1}",
                    portfolio_id=order.portfolio_id,
                    account_id=order.account_id,
                    symbol=order.symbol,
                    asset_class=order.asset_class,
                    order_type="market",  # Execute each chunk as market order
                    side=order.side,
                    quantity=chunk_size,
                    created_by=order.created_by,
                    metadata={"parent_order_id": order.order_id, "chunk": i + 1},
                )

                # Execute chunk
                chunk_result = await self._execute_market_order(
                    chunk_order, broker_name, broker_config, context
                )

                if chunk_result["success"]:
                    execution_reports.append(chunk_result["execution_report"])
                    total_executed += chunk_result["execution_report"].executed_quantity
                    total_cost += (
                        chunk_result["execution_report"].executed_quantity
                        * chunk_result["execution_report"].executed_price
                    )

                # Wait for next chunk
                if i < chunks - 1:
                    await asyncio.sleep(chunk_interval)

            # Calculate average price
            avg_price = (
                total_cost / total_executed if total_executed > 0 else Decimal("0.0")
            )

            # Create consolidated execution report
            consolidated_report = ExecutionReport(
                execution_id=str(uuid.uuid4()),
                order_id=order.order_id,
                timestamp=datetime.now(),
                symbol=order.symbol,
                executed_quantity=total_executed,
                executed_price=avg_price,
                execution_venue=f"{broker_name}_twap",
                commission=sum(r.commission for r in execution_reports),
                fees=sum(r.fees for r in execution_reports),
            )

            return {
                "success": total_executed > 0,
                "order_id": order.order_id,
                "execution_report": consolidated_report,
                "chunk_reports": execution_reports,
                "timestamp": datetime.now(),
            }

        except Exception as e:
            return {
                "success": False,
                "order_id": order.order_id,
                "error": f"TWAP execution error: {str(e)}",
                "timestamp": datetime.now(),
            }

    async def _execute_vwap_order(
        self,
        order: Order,
        broker_name: str,
        broker_config: Dict[str, Any],
        context: TradingContext,
    ) -> Dict[str, Any]:
        """Execute a VWAP (Volume Weighted Average Price) order."""
        # Similar to TWAP but uses volume profiles
        # For now, use TWAP implementation
        return await self._execute_twap_order(
            order, broker_name, broker_config, context
        )

    async def _process_order_queue(self) -> None:
        """Process orders from the queue."""
        while True:
            try:
                order_data = await self.order_queue.get()
                order = order_data["order"]
                context = order_data["context"]
                callback = order_data.get("callback")

                # Execute order
                result = await self.execute_order(order, context)

                # Call callback if provided
                if callback:
                    try:
                        if asyncio.iscoroutinefunction(callback):
                            await callback(result)
                        else:
                            callback(result)
                    except Exception as e:
                        logger.error(f"Callback error: {str(e)}")

                self.order_queue.task_done()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Order queue processing error: {str(e)}")
                await asyncio.sleep(1)

    async def submit_order_async(
        self, order: Order, context: TradingContext, callback: Optional[callable] = None
    ) -> None:
        """Submit order to queue for asynchronous processing."""
        await self.order_queue.put(
            {"order": order, "context": context, "callback": callback}
        )

    async def cancel_order(
        self, order_id: str, broker_name: str = None
    ) -> Dict[str, Any]:
        """Cancel an existing order."""
        try:
            # Find which broker executed the order
            # In production, this would track order-broker mapping

            # For now, simulate cancellation
            await asyncio.sleep(0.1)

            return {
                "success": True,
                "order_id": order_id,
                "cancelled": True,
                "timestamp": datetime.now(),
            }

        except Exception as e:
            return {
                "success": False,
                "order_id": order_id,
                "error": str(e),
                "timestamp": datetime.now(),
            }

    async def get_order_status(self, order_id: str) -> Dict[str, Any]:
        """Get status of an order."""
        # In production, this would query the broker
        return {
            "order_id": order_id,
            "status": "filled",  # Simulated
            "timestamp": datetime.now(),
        }

    async def get_metrics(self) -> Dict[str, Any]:
        """Get execution engine metrics."""
        total_orders = self.metrics["total_orders"]
        successful_orders = self.metrics["successful_orders"]

        return {
            **self.metrics,
            "success_rate": (
                successful_orders / total_orders if total_orders > 0 else 0
            ),
            "avg_order_size": (
                self.metrics["total_volume"] / successful_orders
                if successful_orders > 0
                else Decimal("0.0")
            ),
            "uptime_seconds": (
                datetime.now() - self.metrics["start_time"]
            ).total_seconds(),
            "active_brokers": list(self.active_brokers.keys()),
            "queue_size": self.order_queue.qsize(),
            "timestamp": datetime.now(),
        }

    async def shutdown(self) -> None:
        """Gracefully shutdown execution engine."""
        logger.info("Shutting down Execution Engine...")

        # Cancel processing tasks
        for task in self.processing_tasks.values():
            task.cancel()

        # Wait for queue to empty
        await self.order_queue.join()

        logger.info("Execution Engine shutdown complete")


class OrderRouter:
    """
    Intelligent order router that selects the best broker for each order.
    """

    def __init__(
        self,
        brokers: Dict[str, Dict[str, Any]],
        routing_rules: List[Dict[str, Any]],
        config: Dict[str, Any],
    ):
        self.brokers = brokers
        self.routing_rules = routing_rules
        self.config = config

        # Performance tracking per broker
        self.broker_metrics: Dict[str, Dict[str, Any]] = {}

        # Initialize metrics
        for broker_name in brokers:
            self.broker_metrics[broker_name] = {
                "total_orders": 0,
                "successful_orders": 0,
                "avg_execution_time_ms": 0,
                "avg_slippage": Decimal("0.0"),
                "last_used": None,
                "is_healthy": True,
            }

    async def route_order(
        self, order: Order, context: TradingContext
    ) -> Dict[str, Any]:
        """
        Route order to the most appropriate broker.

        Routing considerations:
        1. Asset class support
        2. Broker performance
        3. Cost (commissions)
        4. Latency requirements
        5. Regulatory requirements
        """
        try:
            # Apply routing rules
            for rule in self.routing_rules:
                if await self._matches_rule(order, context, rule):
                    broker_name = rule.get("target_broker")
                    if broker_name in self.brokers:
                        return {
                            "success": True,
                            "broker": broker_name,
                            "reason": rule.get("reason", "rule_match"),
                        }

            # Default routing logic
            broker_name = await self._select_best_broker(order, context)

            if broker_name:
                return {"success": True, "broker": broker_name, "reason": "best_match"}
            else:
                return {
                    "success": False,
                    "error": "No suitable broker found",
                    "reason": "no_broker_available",
                }

        except Exception as e:
            return {
                "success": False,
                "error": f"Routing error: {str(e)}",
                "reason": "routing_error",
            }

    async def _matches_rule(
        self, order: Order, context: TradingContext, rule: Dict[str, Any]
    ) -> bool:
        """Check if order matches a routing rule."""
        try:
            # Check conditions
            conditions = rule.get("conditions", {})

            # Symbol matching
            if "symbols" in conditions:
                if order.symbol not in conditions["symbols"]:
                    return False

            # Asset class matching
            if "asset_classes" in conditions:
                if order.asset_class not in conditions["asset_classes"]:
                    return False

            # Order type matching
            if "order_types" in conditions:
                if order.order_type not in conditions["order_types"]:
                    return False

            # Size thresholds
            if "min_size" in conditions:
                if order.quantity < Decimal(str(conditions["min_size"])):
                    return False

            if "max_size" in conditions:
                if order.quantity > Decimal(str(conditions["max_size"])):
                    return False

            # Time of day
            if "time_window" in conditions:
                current_hour = datetime.now().hour
                start_hour = conditions["time_window"].get("start", 0)
                end_hour = conditions["time_window"].get("end", 24)

                if not (start_hour <= current_hour < end_hour):
                    return False

            # All conditions matched
            return True

        except Exception:
            return False

    async def _select_best_broker(
        self, order: Order, context: TradingContext
    ) -> Optional[str]:
        """Select the best broker based on order characteristics."""
        # Simple scoring algorithm
        broker_scores = {}

        for broker_name, broker_config in self.brokers.items():
            score = 0

            # Check asset class support
            supported_asset_classes = broker_config.get("supported_asset_classes", [])
            if order.asset_class in supported_asset_classes:
                score += 10
            else:
                continue  # Skip unsupported brokers

            # Check if broker is healthy
            metrics = self.broker_metrics.get(broker_name, {})
            if not metrics.get("is_healthy", True):
                score -= 5

            # Consider performance
            success_rate = (
                metrics.get("successful_orders", 0) / metrics.get("total_orders", 1)
                if metrics.get("total_orders", 0) > 0
                else 0.5
            )
            score += success_rate * 5

            # Consider execution time
            avg_time = metrics.get("avg_execution_time_ms", 1000)
            if avg_time < 100:  # < 100ms is excellent
                score += 3
            elif avg_time < 500:  # < 500ms is good
                score += 1

            # Consider cost
            commission_rate = broker_config.get("commission_rate", 0.005)
            score -= commission_rate * 100  # Lower commission = higher score

            # Consider latency requirements
            if context.mode == "live" and order.order_type == "market":
                # Prefer low-latency brokers for live market orders
                if broker_config.get("low_latency", False):
                    score += 2

            broker_scores[broker_name] = score

        if not broker_scores:
            return None

        # Select broker with highest score
        best_broker = max(broker_scores.items(), key=lambda x: x[1])[0]
        return best_broker

    def update_broker_metrics(
        self,
        broker_name: str,
        success: bool,
        execution_time_ms: float,
        slippage: Decimal = Decimal("0.0"),
    ) -> None:
        """Update metrics for a broker."""
        if broker_name not in self.broker_metrics:
            self.broker_metrics[broker_name] = {
                "total_orders": 0,
                "successful_orders": 0,
                "avg_execution_time_ms": 0,
                "avg_slippage": Decimal("0.0"),
                "last_used": datetime.now(),
                "is_healthy": True,
            }

        metrics = self.broker_metrics[broker_name]
        metrics["total_orders"] += 1

        if success:
            metrics["successful_orders"] += 1

        # Update average execution time
        current_avg = metrics["avg_execution_time_ms"]
        total_orders = metrics["total_orders"]
        metrics["avg_execution_time_ms"] = (
            current_avg * (total_orders - 1) + execution_time_ms
        ) / total_orders

        # Update average slippage
        current_slippage_avg = metrics["avg_slippage"]
        metrics["avg_slippage"] = (
            current_slippage_avg * (total_orders - 1) + slippage
        ) / total_orders

        metrics["last_used"] = datetime.now()

    def set_broker_health(self, broker_name: str, is_healthy: bool) -> None:
        """Set broker health status."""
        if broker_name in self.broker_metrics:
            self.broker_metrics[broker_name]["is_healthy"] = is_healthy

    async def get_routing_metrics(self) -> Dict[str, Any]:
        """Get routing metrics."""
        total_orders = sum(m["total_orders"] for m in self.broker_metrics.values())

        return {
            "broker_metrics": self.broker_metrics,
            "total_orders_routed": total_orders,
            "active_brokers": len(
                [b for b in self.broker_metrics.values() if b["is_healthy"]]
            ),
            "timestamp": datetime.now(),
        }
