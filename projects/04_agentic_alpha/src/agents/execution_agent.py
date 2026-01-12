# projects/04_agentic_alpha/src/agents/execution_agent.py
"""
Execution Agent
Responsible for optimal trade execution, minimizing market impact and transaction costs
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
import numpy as np
from pydantic import BaseModel, Field, validator
import json

from ..models.order_models import Order, OrderType, OrderSide, OrderStatus, Execution
from ..core.execution_engine import ExecutionEngine, MarketImpactModel
from ..core.market_infrastructure import MarketData, OrderBook
from .base_agent import BaseTradingAgent, AgentResponse


class ExecutionStrategy(str, Enum):
    """Trade execution strategies"""

    VWAP = "vwap"  # Volume Weighted Average Price
    TWAP = "twap"  # Time Weighted Average Price
    PARTICIPATION = "participation"  # % of volume
    AGGRESSIVE = "aggressive"  # Immediate execution
    PASSIVE = "passive"  # Wait for favorable prices
    ICEBERG = "iceberg"  # Hide order size
    SMART_ROUTING = "smart_routing"  # Route to optimal venue


class ExecutionParameters(BaseModel):
    """Parameters for trade execution"""

    strategy: ExecutionStrategy = ExecutionStrategy.VWAP
    urgency: float = Field(ge=0.0, le=1.0, default=0.5)  # 0=low, 1=high
    max_slippage: float = Field(ge=0.0, default=0.01)  # 1% max slippage
    participation_rate: float = Field(ge=0.01, le=0.25, default=0.10)  # % of volume
    time_horizon: timedelta = Field(default=timedelta(minutes=30))
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None


class ExecutionResult(BaseModel):
    """Result of trade execution"""

    order_id: str
    original_order: Dict[str, Any]
    executions: List[Execution]
    total_quantity: float
    total_cost: float
    avg_price: float
    slippage: float  # Positive = better than expected, Negative = worse
    market_impact: float  # Estimated impact on market
    execution_time: timedelta
    status: OrderStatus
    venue_breakdown: Dict[str, float]  # % executed at each venue


class ExecutionAgent(BaseTradingAgent):
    """Execution agent specializing in optimal trade execution"""

    def __init__(self, agent_id: str, config: Dict[str, Any] = None):
        super().__init__(
            agent_id=agent_id,
            agent_name="Execution Trader",
            agent_type="execution",
            description="Specializes in optimal trade execution with minimal market impact",
            config=config,
        )

        # Execution parameters
        self.execution_engine = ExecutionEngine(config)
        self.market_impact_model = MarketImpactModel(config)

        # Venue preferences
        self.preferred_venues = config.get(
            "preferred_venues", ["NYSE", "NASDAQ", "BATS"]
        )
        self.venue_weights = config.get(
            "venue_weights", {"NYSE": 0.4, "NASDAQ": 0.4, "BATS": 0.2}
        )

        # Monitoring
        self.active_orders: Dict[str, Order] = {}
        self.order_history: List[Dict[str, Any]] = []
        self.performance_metrics = {
            "total_orders": 0,
            "successful_orders": 0,
            "avg_slippage": 0.0,
            "avg_execution_time": timedelta(0),
            "total_cost": 0.0,
        }

    async def execute_order(
        self,
        order: Order,
        market_data: MarketData,
        parameters: Optional[ExecutionParameters] = None,
    ) -> AgentResponse:
        """
        Execute a trading order using optimal strategy
        """
        try:
            # Validate order
            validation_result = await self._validate_order(order, market_data)
            if not validation_result["valid"]:
                return AgentResponse(
                    success=False,
                    error_message=f"Order validation failed: {validation_result['reason']}",
                    agent_id=self.agent_id,
                )

            # Determine execution strategy
            if parameters is None:
                parameters = self._determine_execution_strategy(order, market_data)

            # Execute based on strategy
            execution_result = await self._execute_with_strategy(
                order, market_data, parameters
            )

            # Update monitoring
            self._update_performance_metrics(execution_result)
            self.active_orders[order.order_id] = order

            return AgentResponse(
                success=True,
                data=execution_result.dict(),
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                error_message=f"Order execution failed: {str(e)}",
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

    async def execute_bulk_orders(
        self,
        orders: List[Order],
        market_data: MarketData,
        parameters: Optional[Dict[str, ExecutionParameters]] = None,
    ) -> AgentResponse:
        """
        Execute multiple orders with coordination
        """
        try:
            execution_results = []
            failed_orders = []

            # Group orders by symbol for coordinated execution
            orders_by_symbol = {}
            for order in orders:
                if order.symbol not in orders_by_symbol:
                    orders_by_symbol[order.symbol] = []
                orders_by_symbol[order.symbol].append(order)

            # Execute each symbol group
            for symbol, symbol_orders in orders_by_symbol.items():
                # Check if orders can be netted
                nettable_result = self._check_nettable_orders(symbol_orders)

                if nettable_result["nettable"]:
                    # Execute net order
                    net_order = self._create_net_order(symbol_orders)
                    exec_params = parameters.get(symbol) if parameters else None
                    result = await self.execute_order(
                        net_order, market_data, exec_params
                    )

                    if result.success:
                        # Allocate executions back to original orders
                        allocated = self._allocate_executions(
                            result.data["executions"], symbol_orders
                        )
                        execution_results.extend(allocated)
                    else:
                        failed_orders.extend(symbol_orders)
                else:
                    # Execute orders individually
                    for order in symbol_orders:
                        exec_params = (
                            parameters.get(order.order_id) if parameters else None
                        )
                        result = await self.execute_order(
                            order, market_data, exec_params
                        )

                        if result.success:
                            execution_results.append(result.data)
                        else:
                            failed_orders.append(order)

            # Calculate aggregate metrics
            aggregate_metrics = self._calculate_aggregate_metrics(execution_results)

            result = {
                "execution_results": execution_results,
                "failed_orders": failed_orders,
                "aggregate_metrics": aggregate_metrics,
                "timestamp": datetime.now().isoformat(),
            }

            return AgentResponse(
                success=True,
                data=result,
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                error_message=f"Bulk execution failed: {str(e)}",
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

    async def modify_order(
        self, order_id: str, modifications: Dict[str, Any], market_data: MarketData
    ) -> AgentResponse:
        """
        Modify an active order
        """
        try:
            if order_id not in self.active_orders:
                return AgentResponse(
                    success=False,
                    error_message=f"Order {order_id} not found",
                    agent_id=self.agent_id,
                )

            order = self.active_orders[order_id]

            # Check if modification is allowed
            if order.status not in [OrderStatus.PENDING, OrderStatus.PARTIALLY_FILLED]:
                return AgentResponse(
                    success=False,
                    error_message=f"Cannot modify order in status {order.status}",
                    agent_id=self.agent_id,
                )

            # Apply modifications
            modified_order = self._apply_modifications(order, modifications)

            # Re-evaluate execution strategy
            parameters = self._determine_execution_strategy(modified_order, market_data)

            # Continue execution
            execution_result = await self._execute_with_strategy(
                modified_order, market_data, parameters
            )

            return AgentResponse(
                success=True,
                data=execution_result.dict(),
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                error_message=f"Order modification failed: {str(e)}",
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

    async def cancel_order(self, order_id: str) -> AgentResponse:
        """
        Cancel an active order
        """
        try:
            if order_id not in self.active_orders:
                return AgentResponse(
                    success=False,
                    error_message=f"Order {order_id} not found",
                    agent_id=self.agent_id,
                )

            order = self.active_orders[order_id]

            # Check if cancellation is possible
            if order.status in [
                OrderStatus.FILLED,
                OrderStatus.CANCELLED,
                OrderStatus.REJECTED,
            ]:
                return AgentResponse(
                    success=False,
                    error_message=f"Cannot cancel order in status {order.status}",
                    agent_id=self.agent_id,
                )

            # Cancel through execution engine
            cancellation_result = await self.execution_engine.cancel_order(order_id)

            if cancellation_result["success"]:
                # Update order status
                order.status = OrderStatus.CANCELLED
                order.updated_at = datetime.now()

                # Remove from active orders
                del self.active_orders[order_id]

                result = {
                    "order_id": order_id,
                    "cancellation_time": datetime.now().isoformat(),
                    "filled_quantity": order.filled_quantity,
                    "remaining_quantity": order.quantity - order.filled_quantity,
                    "estimated_cost_saved": self._estimate_cancellation_cost(order),
                }

                return AgentResponse(
                    success=True,
                    data=result,
                    agent_id=self.agent_id,
                    timestamp=datetime.now(),
                )
            else:
                return AgentResponse(
                    success=False,
                    error_message=f"Cancellation failed: {cancellation_result['error']}",
                    agent_id=self.agent_id,
                )

        except Exception as e:
            return AgentResponse(
                success=False,
                error_message=f"Order cancellation failed: {str(e)}",
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

    async def monitor_execution(
        self, order_id: str, market_data: MarketData
    ) -> AgentResponse:
        """
        Monitor ongoing execution and adjust if needed
        """
        try:
            if order_id not in self.active_orders:
                return AgentResponse(
                    success=False,
                    error_message=f"Order {order_id} not found",
                    agent_id=self.agent_id,
                )

            order = self.active_orders[order_id]

            # Check execution progress
            progress = order.filled_quantity / order.quantity

            # Get current market conditions
            market_conditions = self._analyze_market_conditions(
                order.symbol, market_data
            )

            # Determine if adjustment is needed
            adjustment_needed = self._check_execution_adjustment(
                order, progress, market_conditions
            )

            if adjustment_needed:
                # Adjust execution parameters
                new_parameters = self._adjust_execution_parameters(
                    order, progress, market_conditions
                )

                # Continue with adjusted parameters
                result = await self._execute_with_strategy(
                    order, market_data, new_parameters
                )
            else:
                # Just report status
                result = {
                    "order_id": order_id,
                    "progress": progress,
                    "status": order.status,
                    "market_conditions": market_conditions,
                    "adjustment_needed": False,
                }

            return AgentResponse(
                success=True,
                data=result,
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

        except Exception as e:
            return AgentResponse(
                success=False,
                error_message=f"Execution monitoring failed: {str(e)}",
                agent_id=self.agent_id,
                timestamp=datetime.now(),
            )

    def _determine_execution_strategy(
        self, order: Order, market_data: MarketData
    ) -> ExecutionParameters:
        """Determine optimal execution strategy for an order"""

        # Analyze order characteristics
        order_size = order.quantity
        symbol = order.symbol
        side = order.side

        # Get market conditions
        daily_volume = market_data.get_daily_volume(symbol)
        bid_ask_spread = market_data.get_bid_ask_spread(symbol)
        volatility = market_data.get_volatility(symbol)

        # Calculate order size relative to market
        participation_rate = order_size / daily_volume if daily_volume > 0 else 0.1

        # Determine urgency based on various factors
        urgency = self._calculate_urgency(order, market_data)

        # Select strategy
        if participation_rate < 0.05:  # Small order
            strategy = ExecutionStrategy.AGGRESSIVE
            max_slippage = 0.005  # 0.5%
        elif participation_rate < 0.20:  # Medium order
            strategy = ExecutionStrategy.VWAP
            max_slippage = 0.01  # 1%
        else:  # Large order
            strategy = ExecutionStrategy.TWAP
            max_slippage = 0.02  # 2%

        # Adjust for volatility
        if volatility > 0.30:  # High volatility
            strategy = ExecutionStrategy.AGGRESSIVE
            max_slippage = max_slippage * 1.5

        # Set time horizon based on order size
        if order_size < 10000:
            time_horizon = timedelta(minutes=5)
        elif order_size < 100000:
            time_horizon = timedelta(minutes=15)
        else:
            time_horizon = timedelta(minutes=30)

        return ExecutionParameters(
            strategy=strategy,
            urgency=urgency,
            max_slippage=max_slippage,
            participation_rate=min(participation_rate, 0.25),
            time_horizon=time_horizon,
            limit_price=order.limit_price,
            stop_price=order.stop_price,
        )

    async def _execute_with_strategy(
        self, order: Order, market_data: MarketData, parameters: ExecutionParameters
    ) -> ExecutionResult:
        """Execute order using specified strategy"""

        start_time = datetime.now()
        executions = []
        total_quantity = 0
        total_cost = 0

        # Get market snapshot
        current_price = market_data.get_current_price(order.symbol)
        order_book = market_data.get_order_book(order.symbol)

        # Strategy-specific execution
        if parameters.strategy == ExecutionStrategy.VWAP:
            executions = await self._execute_vwap(order, market_data, parameters)
        elif parameters.strategy == ExecutionStrategy.TWAP:
            executions = await self._execute_twap(order, market_data, parameters)
        elif parameters.strategy == ExecutionStrategy.AGGRESSIVE:
            executions = await self._execute_aggressive(order, market_data, parameters)
        elif parameters.strategy == ExecutionStrategy.PASSIVE:
            executions = await self._execute_passive(order, market_data, parameters)
        elif parameters.strategy == ExecutionStrategy.ICEBERG:
            executions = await self._execute_iceberg(order, market_data, parameters)
        else:  # SMART_ROUTING
            executions = await self._execute_smart_routing(
                order, market_data, parameters
            )

        # Calculate results
        for exec_item in executions:
            total_quantity += exec_item.quantity
            total_cost += exec_item.quantity * exec_item.price

        avg_price = total_cost / total_quantity if total_quantity > 0 else 0

        # Calculate slippage
        if order.side == OrderSide.BUY:
            benchmark_price = order_book.best_ask if order_book else current_price
            slippage = (
                (avg_price - benchmark_price) / benchmark_price
                if benchmark_price
                else 0
            )
        else:  # SELL
            benchmark_price = order_book.best_bid if order_book else current_price
            slippage = (
                (benchmark_price - avg_price) / benchmark_price
                if benchmark_price
                else 0
            )

        # Estimate market impact
        market_impact = self.market_impact_model.estimate_impact(
            order.symbol, order.quantity, order.side, avg_price
        )

        # Calculate venue breakdown
        venue_breakdown = {}
        for exec_item in executions:
            venue = exec_item.venue
            venue_breakdown[venue] = venue_breakdown.get(venue, 0) + exec_item.quantity
        for venue in venue_breakdown:
            venue_breakdown[venue] = venue_breakdown[venue] / total_quantity

        execution_time = datetime.now() - start_time

        # Update order status
        if total_quantity >= order.quantity:
            order.status = OrderStatus.FILLED
        elif total_quantity > 0:
            order.status = OrderStatus.PARTIALLY_FILLED
        else:
            order.status = OrderStatus.PENDING

        order.filled_quantity = total_quantity
        order.avg_fill_price = avg_price
        order.updated_at = datetime.now()

        return ExecutionResult(
            order_id=order.order_id,
            original_order=order.dict(),
            executions=executions,
            total_quantity=total_quantity,
            total_cost=total_cost,
            avg_price=avg_price,
            slippage=slippage,
            market_impact=market_impact,
            execution_time=execution_time,
            status=order.status,
            venue_breakdown=venue_breakdown,
        )

    async def _execute_vwap(
        self, order: Order, market_data: MarketData, parameters: ExecutionParameters
    ) -> List[Execution]:
        """Execute using VWAP strategy"""
        executions = []
        remaining = order.quantity
        start_time = datetime.now()

        # Get historical volume profile
        volume_profile = market_data.get_volume_profile(order.symbol)

        # Divide order into slices based on volume profile
        time_slices = self._create_time_slices(parameters.time_horizon, volume_profile)

        for slice_info in time_slices:
            if remaining <= 0:
                break

            # Calculate slice quantity
            slice_pct = slice_info["volume_pct"]
            slice_quantity = min(order.quantity * slice_pct, remaining)

            # Execute slice
            slice_executions = await self._execute_slice(
                order, slice_quantity, market_data, parameters
            )

            executions.extend(slice_executions)
            remaining -= sum(e.quantity for e in slice_executions)

            # Wait for next time slice
            await asyncio.sleep(slice_info["duration"].total_seconds())

        return executions

    async def _execute_twap(
        self, order: Order, market_data: MarketData, parameters: ExecutionParameters
    ) -> List[Execution]:
        """Execute using TWAP strategy"""
        executions = []
        remaining = order.quantity

        # Divide into equal time slices
        num_slices = max(
            1, int(parameters.time_horizon.total_seconds() / 60)
        )  # 1-minute slices
        slice_quantity = order.quantity / num_slices
        slice_duration = parameters.time_horizon / num_slices

        for i in range(num_slices):
            if remaining <= 0:
                break

            # Execute slice
            current_slice_quantity = min(slice_quantity, remaining)
            slice_executions = await self._execute_slice(
                order, current_slice_quantity, market_data, parameters
            )

            executions.extend(slice_executions)
            remaining -= sum(e.quantity for e in slice_executions)

            # Wait for next slice (except last one)
            if i < num_slices - 1:
                await asyncio.sleep(slice_duration.total_seconds())

        return executions

    async def _execute_aggressive(
        self, order: Order, market_data: MarketData, parameters: ExecutionParameters
    ) -> List[Execution]:
        """Execute aggressively for immediate fill"""
        # Get best available price
        order_book = market_data.get_order_book(order.symbol)

        if not order_book:
            return []

        executions = []
        remaining = order.quantity

        if order.side == OrderSide.BUY:
            # Take from ask side
            for level in order_book.asks:
                if remaining <= 0:
                    break

                available = level.quantity
                to_take = min(available, remaining)

                if to_take > 0:
                    execution = Execution(
                        order_id=order.order_id,
                        symbol=order.symbol,
                        quantity=to_take,
                        price=level.price,
                        side=order.side,
                        venue=level.venue,
                        timestamp=datetime.now(),
                    )
                    executions.append(execution)
                    remaining -= to_take
        else:  # SELL
            # Take from bid side
            for level in order_book.bids:
                if remaining <= 0:
                    break

                available = level.quantity
                to_take = min(available, remaining)

                if to_take > 0:
                    execution = Execution(
                        order_id=order.order_id,
                        symbol=order.symbol,
                        quantity=to_take,
                        price=level.price,
                        side=order.side,
                        venue=level.venue,
                        timestamp=datetime.now(),
                    )
                    executions.append(execution)
                    remaining -= to_take

        return executions

    async def _execute_passive(
        self, order: Order, market_data: MarketData, parameters: ExecutionParameters
    ) -> List[Execution]:
        """Execute passively by posting limit orders"""
        executions = []

        # Post limit order at favorable price
        order_book = market_data.get_order_book(order.symbol)
        if not order_book:
            return executions

        if order.side == OrderSide.BUY:
            # Post below best ask
            limit_price = order_book.best_ask * 0.999  # 0.1% below
        else:  # SELL
            # Post above best bid
            limit_price = order_book.best_bid * 1.001  # 0.1% above

        # Place limit order and wait for fills
        limit_order = Order(
            symbol=order.symbol,
            quantity=order.quantity,
            side=order.side,
            order_type=OrderType.LIMIT,
            limit_price=limit_price,
        )

        # This would be handled by the execution engine in production
        # For demo, simulate partial fills over time
        await asyncio.sleep(2)  # Simulate waiting

        # Simulate some fills
        if np.random.random() > 0.3:  # 70% chance of some fill
            fill_quantity = order.quantity * np.random.uniform(0.1, 0.8)
            execution = Execution(
                order_id=order.order_id,
                symbol=order.symbol,
                quantity=fill_quantity,
                price=limit_price,
                side=order.side,
                venue="NASDAQ",  # Example venue
                timestamp=datetime.now(),
            )
            executions.append(execution)

        return executions

    async def _execute_iceberg(
        self, order: Order, market_data: MarketData, parameters: ExecutionParameters
    ) -> List[Execution]:
        """Execute using iceberg (hidden) strategy"""
        executions = []
        remaining = order.quantity

        # Show only a portion of the order at a time
        peak_size = order.quantity * 0.1  # Show 10% at a time
        refresh_rate = timedelta(seconds=30)  # Refresh every 30 seconds

        while remaining > 0:
            # Show peak
            current_peak = min(peak_size, remaining)

            # Execute peak aggressively
            peak_executions = await self._execute_aggressive(
                order, market_data, parameters
            )

            executions.extend(peak_executions)
            remaining -= sum(e.quantity for e in peak_executions)

            if remaining > 0:
                # Wait before showing next peak
                await asyncio.sleep(refresh_rate.total_seconds())

        return executions

    async def _execute_smart_routing(
        self, order: Order, market_data: MarketData, parameters: ExecutionParameters
    ) -> List[Execution]:
        """Execute with smart routing across venues"""
        executions = []
        remaining = order.quantity

        # Get available venues with their characteristics
        venues = market_data.get_available_venues(order.symbol)

        if not venues:
            # Fall back to aggressive execution
            return await self._execute_aggressive(order, market_data, parameters)

        # Allocate to venues based on weights
        venue_allocations = self._allocate_to_venues(remaining, venues)

        # Execute on each venue in parallel
        tasks = []
        for venue, allocation in venue_allocations.items():
            if allocation > 0:
                task = self._execute_on_venue(
                    order, allocation, venue, market_data, parameters
                )
                tasks.append(task)

        venue_results = await asyncio.gather(*tasks)

        # Combine results
        for venue_executions in venue_results:
            executions.extend(venue_executions)

        return executions

    def _update_performance_metrics(self, result: ExecutionResult):
        """Update agent performance metrics"""
        self.performance_metrics["total_orders"] += 1

        if result.status == OrderStatus.FILLED:
            self.performance_metrics["successful_orders"] += 1

        # Update average slippage
        current_avg = self.performance_metrics["avg_slippage"]
        total_orders = self.performance_metrics["total_orders"]
        self.performance_metrics["avg_slippage"] = (
            current_avg * (total_orders - 1) + result.slippage
        ) / total_orders

        # Update average execution time
        current_avg_time = self.performance_metrics["avg_execution_time"]
        self.performance_metrics["avg_execution_time"] = (
            current_avg_time * (total_orders - 1) + result.execution_time
        ) / total_orders

        # Update total cost
        self.performance_metrics["total_cost"] += result.total_cost

    def get_agent_state(self) -> Dict[str, Any]:
        """Get current agent state"""
        return {
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "active_orders": len(self.active_orders),
            "performance_metrics": self.performance_metrics,
            "preferred_venues": self.preferred_venues,
            "status": "active",
        }
