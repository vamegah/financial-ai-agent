# projects/04_agentic_alpha/src/routing/message_router.py
"""
Intelligent message router for directing messages between agents
"""

from typing import Dict, List, Optional, Any, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json
import hashlib
import networkx as nx

from ..agents.base_agent import AgentResponse


class RoutingStrategy(str, Enum):
    """Message routing strategies"""

    DIRECT = "direct"  # Direct to specific agent
    BROADCAST = "broadcast"  # Broadcast to all agents
    MULTICAST = "multicast"  # Send to multiple agents
    ROUND_ROBIN = "round_robin"  # Round-robin load balancing
    LOAD_BASED = "load_based"  # Based on agent load
    INTELLIGENT = "intelligent"  # AI-based routing
    PRIORITY = "priority"  # Priority-based routing


class MessageType(str, Enum):
    """Types of messages"""

    TRADE_SIGNAL = "trade_signal"
    MARKET_DATA = "market_data"
    RISK_ALERT = "risk_alert"
    COMPLIANCE_CHECK = "compliance_check"
    PORTFOLIO_UPDATE = "portfolio_update"
    EXECUTION_RESULT = "execution_result"
    SYSTEM_COMMAND = "system_command"
    ERROR = "error"


class Route(BaseModel):
    """Route definition"""

    route_id: str
    source: str
    destination: str
    message_type: MessageType
    priority: int = Field(default=1, ge=1, le=10)
    required_capabilities: List[str] = Field(default_factory=list)
    timeout: timedelta = Field(default=timedelta(seconds=30))
    created_at: datetime = Field(default_factory=datetime.now)
    active: bool = True


class RoutingDecision(BaseModel):
    """Routing decision"""

    decision_id: str
    message_id: str
    selected_route: str
    alternative_routes: List[str] = Field(default_factory=list)
    routing_time: timedelta
    confidence: float = Field(ge=0.0, le=1.0)
    strategy: RoutingStrategy
    timestamp: datetime = Field(default_factory=datetime.now)


class MessageRouter:
    """
    Intelligent message router for multi-agent system
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Routing tables
        self.routes: Dict[str, Route] = {}
        self.route_graph: nx.DiGraph = nx.DiGraph()

        # Message queues
        self.incoming_queue: asyncio.Queue = asyncio.Queue()
        self.outgoing_queue: asyncio.Queue = asyncio.Queue()

        # Routing history
        self.routing_history: List[RoutingDecision] = []
        self.message_tracker: Dict[str, Dict[str, Any]] = {}

        # Routing strategies
        self.strategy_weights = config.get(
            "strategy_weights",
            {
                RoutingStrategy.DIRECT: 0.2,
                RoutingStrategy.ROUND_ROBIN: 0.2,
                RoutingStrategy.LOAD_BASED: 0.3,
                RoutingStrategy.INTELLIGENT: 0.3,
            },
        )

        # Performance metrics
        self.metrics = {
            "total_messages": 0,
            "routed_messages": 0,
            "failed_routes": 0,
            "avg_routing_time": timedelta(0),
            "queue_sizes": {"incoming": 0, "outgoing": 0},
            "route_usage": {},
        }

        # Start router
        self.running = False
        self.router_task: Optional[asyncio.Task] = None

    async def start(self):
        """Start the message router"""
        self.running = True
        self.router_task = asyncio.create_task(self._router_loop())

    async def stop(self):
        """Stop the message router"""
        self.running = False
        if self.router_task:
            await self.router_task

    def register_route(self, route: Route):
        """Register a new route"""
        self.routes[route.route_id] = route

        # Update route graph
        self.route_graph.add_edge(
            route.source,
            route.destination,
            route_id=route.route_id,
            message_type=route.message_type,
            priority=route.priority,
        )

        # Initialize usage tracking
        self.metrics["route_usage"][route.route_id] = 0

    async def route_message(
        self, message: Dict[str, Any], source: str
    ) -> RoutingDecision:
        """
        Route a message based on content and type
        """
        start_time = datetime.now()

        try:
            message_id = message.get(
                "message_id",
                f"msg_{hashlib.md5(json.dumps(message).encode()).hexdigest()[:8]}",
            )

            # Track message
            self.message_tracker[message_id] = {
                "message": message,
                "source": source,
                "received_at": datetime.now().isoformat(),
                "status": "pending",
            }

            # Determine routing strategy
            strategy = self._determine_routing_strategy(message, source)

            # Find routes
            routes = self._find_routes(message, source, strategy)

            if not routes:
                raise ValueError(f"No routes found for message from {source}")

            # Select best route
            selected_route = self._select_best_route(routes, message, strategy)

            # Update route usage
            self.metrics["route_usage"][selected_route.route_id] = (
                self.metrics["route_usage"].get(selected_route.route_id, 0) + 1
            )

            # Create routing decision
            routing_time = datetime.now() - start_time
            decision = RoutingDecision(
                decision_id=f"decision_{message_id}",
                message_id=message_id,
                selected_route=selected_route.route_id,
                alternative_routes=[
                    r.route_id for r in routes if r.route_id != selected_route.route_id
                ],
                routing_time=routing_time,
                confidence=self._calculate_routing_confidence(selected_route, message),
                strategy=strategy,
            )

            # Update tracking
            self.message_tracker[message_id].update(
                {
                    "routing_decision": decision.dict(),
                    "selected_route": selected_route.route_id,
                    "status": "routed",
                }
            )

            # Add to outgoing queue
            await self.outgoing_queue.put(
                {"message": message, "decision": decision, "route": selected_route}
            )

            # Update metrics
            self._update_routing_metrics(True, routing_time)

            # Add to history
            self.routing_history.append(decision)

            return decision

        except Exception as e:
            routing_time = datetime.now() - start_time
            self._update_routing_metrics(False, routing_time)

            # Log failed routing
            if "message_id" in locals():
                self.message_tracker[message_id].update(
                    {"status": "failed", "error": str(e)}
                )

            raise e

    async def batch_route_messages(
        self, messages: List[Dict[str, Any]], source: str
    ) -> List[RoutingDecision]:
        """
        Route multiple messages efficiently
        """
        tasks = []
        for message in messages:
            task = asyncio.create_task(self.route_message(message, source))
            tasks.append(task)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        decisions = []
        for result in results:
            if isinstance(result, Exception):
                # Create error decision
                decision = RoutingDecision(
                    decision_id=f"error_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    message_id="unknown",
                    selected_route="error",
                    routing_time=timedelta(0),
                    confidence=0.0,
                    strategy=RoutingStrategy.DIRECT,
                )
                decisions.append(decision)
            else:
                decisions.append(result)

        return decisions

    async def reroute_message(
        self, message_id: str, reason: str
    ) -> Optional[RoutingDecision]:
        """
        Reroute a message that failed or needs redirection
        """
        if message_id not in self.message_tracker:
            return None

        message_data = self.message_tracker[message_id]
        message = message_data["message"]
        source = message_data["source"]

        # Get original decision
        original_decision = message_data.get("routing_decision", {})

        # Find alternative routes
        alternative_routes = original_decision.get("alternative_routes", [])

        if not alternative_routes:
            return None

        # Try alternative routes
        for route_id in alternative_routes:
            if route_id in self.routes:
                route = self.routes[route_id]

                # Check if route is still valid
                if route.active:
                    # Create new decision
                    decision = RoutingDecision(
                        decision_id=f"reroute_{message_id}",
                        message_id=message_id,
                        selected_route=route_id,
                        alternative_routes=[
                            r for r in alternative_routes if r != route_id
                        ],
                        routing_time=timedelta(seconds=0.1),  # Quick reroute
                        confidence=0.7,  # Lower confidence for reroute
                        strategy=RoutingStrategy.DIRECT,
                    )

                    # Update tracking
                    self.message_tracker[message_id].update(
                        {
                            "rerouted_at": datetime.now().isoformat(),
                            "reroute_reason": reason,
                            "new_routing_decision": decision.dict(),
                            "status": "rerouted",
                        }
                    )

                    # Add to outgoing queue
                    await self.outgoing_queue.put(
                        {"message": message, "decision": decision, "route": route}
                    )

                    return decision

        return None

    async def get_message_status(self, message_id: str) -> Dict[str, Any]:
        """Get status of a message"""
        if message_id in self.message_tracker:
            return self.message_tracker[message_id]
        else:
            return {"error": "Message not found"}

    async def analyze_routing_patterns(self) -> Dict[str, Any]:
        """Analyze routing patterns and performance"""

        # Calculate route effectiveness
        route_effectiveness = {}
        for route_id, usage in self.metrics["route_usage"].items():
            if route_id in self.routes:
                route = self.routes[route_id]
                effectiveness = self._calculate_route_effectiveness(route_id)
                route_effectiveness[route_id] = {
                    "usage": usage,
                    "source": route.source,
                    "destination": route.destination,
                    "message_type": route.message_type.value,
                    "effectiveness": effectiveness,
                    "active": route.active,
                }

        # Analyze message flow
        message_flow = self._analyze_message_flow()

        # Identify bottlenecks
        bottlenecks = self._identify_bottlenecks()

        # Calculate performance metrics
        performance = {
            "total_messages": self.metrics["total_messages"],
            "success_rate": self.metrics["routed_messages"]
            / max(self.metrics["total_messages"], 1),
            "avg_routing_time_ms": self.metrics["avg_routing_time"].total_seconds()
            * 1000,
            "queue_backlog": {
                "incoming": self.incoming_queue.qsize(),
                "outgoing": self.outgoing_queue.qsize(),
            },
        }

        return {
            "route_effectiveness": route_effectiveness,
            "message_flow": message_flow,
            "bottlenecks": bottlenecks,
            "performance": performance,
            "timestamp": datetime.now().isoformat(),
        }

    async def optimize_routing(
        self, optimization_target: str = "latency"
    ) -> Dict[str, Any]:
        """Optimize routing based on target metric"""

        optimizations = []

        if optimization_target == "latency":
            optimizations = await self._optimize_for_latency()
        elif optimization_target == "throughput":
            optimizations = await self._optimize_for_throughput()
        elif optimization_target == "reliability":
            optimizations = await self._optimize_for_reliability()

        # Apply optimizations
        applied_optimizations = []
        for optimization in optimizations:
            if optimization.get("apply", False):
                applied = await self._apply_optimization(optimization)
                applied_optimizations.append(applied)

        return {
            "optimization_target": optimization_target,
            "proposed_optimizations": len(optimizations),
            "applied_optimizations": applied_optimizations,
            "expected_improvement": self._estimate_improvement(optimizations),
            "timestamp": datetime.now().isoformat(),
        }

    async def _router_loop(self):
        """Main router processing loop"""
        while self.running:
            try:
                # Process incoming messages
                if not self.incoming_queue.empty():
                    message_data = await self.incoming_queue.get()
                    message = message_data["message"]
                    source = message_data["source"]

                    # Route the message
                    await self.route_message(message, source)

                # Allow other tasks to run
                await asyncio.sleep(0.01)

            except Exception as e:
                print(f"Router loop error: {e}")
                await asyncio.sleep(1)

    def _determine_routing_strategy(
        self, message: Dict[str, Any], source: str
    ) -> RoutingStrategy:
        """Determine routing strategy for a message"""

        message_type = message.get("type")
        priority = message.get("priority", 1)

        # Check for direct routing hints
        if "destination" in message:
            return RoutingStrategy.DIRECT

        # High priority messages get direct routing
        if priority >= 8:
            return RoutingStrategy.PRIORITY

        # Broadcast for system-wide messages
        if message_type == MessageType.SYSTEM_COMMAND:
            return RoutingStrategy.BROADCAST

        # Market data to all interested parties
        if message_type == MessageType.MARKET_DATA:
            return RoutingStrategy.MULTICAST

        # Use intelligent routing for complex decisions
        if message_type in [MessageType.TRADE_SIGNAL, MessageType.RISK_ALERT]:
            return RoutingStrategy.INTELLIGENT

        # Default to load-based routing
        return RoutingStrategy.LOAD_BASED

    def _find_routes(
        self, message: Dict[str, Any], source: str, strategy: RoutingStrategy
    ) -> List[Route]:
        """Find possible routes for a message"""

        message_type = MessageType(message.get("type", "trade_signal"))
        required_capabilities = message.get("required_capabilities", [])

        routes = []

        if strategy == RoutingStrategy.DIRECT:
            # Direct to specified destination
            destination = message.get("destination")
            if destination:
                route = Route(
                    route_id=f"direct_{source}_{destination}",
                    source=source,
                    destination=destination,
                    message_type=message_type,
                    priority=message.get("priority", 1),
                )
                routes.append(route)

        elif strategy == RoutingStrategy.BROADCAST:
            # Broadcast to all agents
            # This would need agent registry - simplified for demo
            pass

        elif strategy == RoutingStrategy.MULTICAST:
            # Send to multiple specific agents
            destinations = message.get("destinations", [])
            for dest in destinations:
                route = Route(
                    route_id=f"multicast_{source}_{dest}",
                    source=source,
                    destination=dest,
                    message_type=message_type,
                    priority=message.get("priority", 1),
                )
                routes.append(route)

        else:
            # Find routes in route graph
            for _, dest, data in self.route_graph.edges(source, data=True):
                if data.get("message_type") == message_type:
                    route_id = data.get("route_id")
                    if route_id in self.routes:
                        route = self.routes[route_id]

                        # Check capabilities
                        if all(
                            cap in route.required_capabilities
                            for cap in required_capabilities
                        ):
                            routes.append(route)

        return routes

    def _select_best_route(
        self, routes: List[Route], message: Dict[str, Any], strategy: RoutingStrategy
    ) -> Route:
        """Select the best route from available options"""

        if not routes:
            raise ValueError("No routes available")

        if len(routes) == 1:
            return routes[0]

        if strategy == RoutingStrategy.ROUND_ROBIN:
            # Round-robin selection
            return self._round_robin_select(routes)

        elif strategy == RoutingStrategy.LOAD_BASED:
            # Select based on agent load
            return self._load_based_select(routes)

        elif strategy == RoutingStrategy.PRIORITY:
            # Select based on priority
            return self._priority_based_select(routes, message)

        elif strategy == RoutingStrategy.INTELLIGENT:
            # AI-based selection
            return self._intelligent_select(routes, message)

        else:
            # Default: highest priority route
            return max(routes, key=lambda r: r.priority)

    def _round_robin_select(self, routes: List[Route]) -> Route:
        """Round-robin route selection"""
        if not hasattr(self, "_round_robin_index"):
            self._round_robin_index = {}

        route_key = tuple(sorted(r.route_id for r in routes))

        if route_key not in self._round_robin_index:
            self._round_robin_index[route_key] = 0

        index = self._round_robin_index[route_key]
        selected = routes[index % len(routes)]

        self._round_robin_index[route_key] = (index + 1) % len(routes)

        return selected

    def _load_based_select(self, routes: List[Route]) -> Route:
        """Select route based on agent load"""
        # Simplified load calculation
        # In production, would query agent load metrics

        # Mock load values
        import random

        for route in routes:
            if not hasattr(route, "_mock_load"):
                route._mock_load = random.random()

        # Select route with lowest load
        return min(routes, key=lambda r: r._mock_load)

    def _priority_based_select(
        self, routes: List[Route], message: Dict[str, Any]
    ) -> Route:
        """Select route based on priority"""
        message_priority = message.get("priority", 1)

        # Filter routes that can handle the priority
        capable_routes = [r for r in routes if r.priority >= message_priority]

        if capable_routes:
            # Select highest priority capable route
            return max(capable_routes, key=lambda r: r.priority)
        else:
            # Select route with highest priority among all
            return max(routes, key=lambda r: r.priority)

    def _intelligent_select(
        self, routes: List[Route], message: Dict[str, Any]
    ) -> Route:
        """AI-based intelligent route selection"""
        # Simplified implementation
        # In production, would use ML model

        # Score each route
        scores = {}
        for route in routes:
            score = 0.0

            # Factor 1: Route priority
            score += route.priority * 0.2

            # Factor 2: Historical success rate
            success_rate = self._get_route_success_rate(route.route_id)
            score += success_rate * 0.4

            # Factor 3: Current load (mock)
            load = getattr(route, "_mock_load", 0.5)
            score += (1 - load) * 0.3

            # Factor 4: Message-route compatibility
            compatibility = self._calculate_compatibility(route, message)
            score += compatibility * 0.1

            scores[route] = score

        # Select route with highest score
        return max(scores.items(), key=lambda x: x[1])[0]

    def _calculate_routing_confidence(
        self, route: Route, message: Dict[str, Any]
    ) -> float:
        """Calculate confidence in routing decision"""
        confidence = 0.5  # Base confidence

        # Increase based on route priority
        confidence += (route.priority - 1) * 0.05  # +5% per priority level

        # Increase based on historical success
        success_rate = self._get_route_success_rate(route.route_id)
        confidence += success_rate * 0.3

        # Decrease based on message complexity
        complexity = len(message.get("required_capabilities", []))
        confidence -= min(complexity * 0.05, 0.2)  # -5% per capability, max -20%

        return max(0.1, min(1.0, confidence))

    def _update_routing_metrics(self, success: bool, routing_time: timedelta):
        """Update routing performance metrics"""
        self.metrics["total_messages"] += 1

        if success:
            self.metrics["routed_messages"] += 1
        else:
            self.metrics["failed_routes"] += 1

        # Update average routing time
        current_avg = self.metrics["avg_routing_time"]
        total = self.metrics["total_messages"]
        self.metrics["avg_routing_time"] = (
            current_avg * (total - 1) + routing_time
        ) / total

        # Update queue sizes
        self.metrics["queue_sizes"]["incoming"] = self.incoming_queue.qsize()
        self.metrics["queue_sizes"]["outgoing"] = self.outgoing_queue.qsize()

    def _get_route_success_rate(self, route_id: str) -> float:
        """Get historical success rate for a route"""
        # Simplified - in production would track actual successes
        usage = self.metrics["route_usage"].get(route_id, 0)

        if usage == 0:
            return 0.7  # Default confidence for unused routes

        # Mock success rate based on usage
        # More used routes are assumed to be more successful
        base_rate = 0.8
        usage_factor = min(usage / 100, 1.0) * 0.2  # +20% for heavily used routes

        return min(base_rate + usage_factor, 0.95)

    def _calculate_compatibility(self, route: Route, message: Dict[str, Any]) -> float:
        """Calculate compatibility between route and message"""
        # Check if route supports all required capabilities
        required = set(message.get("required_capabilities", []))
        supported = set(route.required_capabilities)

        if not required.issubset(supported):
            return 0.0

        # Check message type compatibility
        message_type = MessageType(message.get("type", "trade_signal"))
        if route.message_type != message_type:
            return 0.5  # Partial compatibility

        return 1.0  # Full compatibility

    def get_router_state(self) -> Dict[str, Any]:
        """Get current router state"""
        return {
            "running": self.running,
            "total_routes": len(self.routes),
            "active_routes": len([r for r in self.routes.values() if r.active]),
            "metrics": {
                **self.metrics,
                "avg_routing_time_ms": self.metrics["avg_routing_time"].total_seconds()
                * 1000,
            },
            "queue_sizes": {
                "incoming": self.incoming_queue.qsize(),
                "outgoing": self.outgoing_queue.qsize(),
            },
            "recent_decisions": (
                [d.dict() for d in self.routing_history[-5:]]  # Last 5 decisions
                if self.routing_history
                else []
            ),
            "timestamp": datetime.now().isoformat(),
        }
