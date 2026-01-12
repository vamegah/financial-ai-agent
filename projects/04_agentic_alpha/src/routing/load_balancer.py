# projects/04_agentic_alpha/src/routing/load_balancer.py
"""
Load balancer for distributing work across agents
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json
import numpy as np
import statistics

from ..agents.base_agent import BaseTradingAgent


class LoadBalancingAlgorithm(str, Enum):
    """Load balancing algorithms"""

    ROUND_ROBIN = "round_robin"
    LEAST_CONNECTIONS = "least_connections"
    WEIGHTED_ROUND_ROBIN = "weighted_round_robin"
    LEAST_RESPONSE_TIME = "least_response_time"
    IP_HASH = "ip_hash"
    RANDOM = "random"


class AgentLoad(BaseModel):
    """Agent load metrics"""

    agent_id: str
    current_load: float = Field(ge=0.0, le=1.0)  # 0-1 scale
    connections: int = 0
    response_time_ms: float = 0.0
    error_rate: float = Field(ge=0.0, le=1.0)
    cpu_usage: float = Field(ge=0.0, le=1.0)
    memory_usage: float = Field(ge=0.0, le=1.0)
    last_updated: datetime = Field(default_factory=datetime.now)

    @property
    def health_score(self) -> float:
        """Calculate agent health score (0-1)"""
        factors = []

        # Load factor (lower is better)
        factors.append(1.0 - self.current_load)

        # Response time factor (normalized)
        if self.response_time_ms < 100:
            response_factor = 1.0
        elif self.response_time_ms < 500:
            response_factor = 0.8
        elif self.response_time_ms < 1000:
            response_factor = 0.5
        else:
            response_factor = 0.2
        factors.append(response_factor)

        # Error rate factor
        factors.append(1.0 - self.error_rate)

        # Resource usage factor
        resource_score = 1.0 - ((self.cpu_usage + self.memory_usage) / 2)
        factors.append(resource_score)

        return statistics.mean(factors)


class LoadBalancingDecision(BaseModel):
    """Load balancing decision"""

    decision_id: str
    task_id: str
    selected_agent: str
    alternative_agents: List[str] = Field(default_factory=list)
    algorithm: LoadBalancingAlgorithm
    load_factors: Dict[str, float] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0)
    timestamp: datetime = Field(default_factory=datetime.now)


class LoadBalancer:
    """
    Load balancer for distributing tasks across agents
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Agent registry with load metrics
        self.agent_loads: Dict[str, AgentLoad] = {}
        self.agent_weights: Dict[str, float] = {}

        # Load balancing algorithms
        self.algorithms = {
            LoadBalancingAlgorithm.ROUND_ROBIN: self._round_robin,
            LoadBalancingAlgorithm.LEAST_CONNECTIONS: self._least_connections,
            LoadBalancingAlgorithm.WEIGHTED_ROUND_ROBIN: self._weighted_round_robin,
            LoadBalancingAlgorithm.LEAST_RESPONSE_TIME: self._least_response_time,
            LoadBalancingAlgorithm.RANDOM: self._random,
        }

        # Load thresholds
        self.load_thresholds = config.get(
            "load_thresholds", {"warning": 0.7, "critical": 0.9, "reject": 0.95}
        )

        # Performance tracking
        self.metrics = {
            "total_tasks": 0,
            "balanced_tasks": 0,
            "load_imbalance": 0.0,
            "avg_response_time_ms": 0.0,
            "algorithm_usage": {alg.value: 0 for alg in LoadBalancingAlgorithm},
        }

        # Load update interval
        self.update_interval = config.get("update_interval", 5)  # seconds
        self.update_task: Optional[asyncio.Task] = None

    async def start(self):
        """Start load balancer"""
        self.update_task = asyncio.create_task(self._update_load_metrics())

    async def stop(self):
        """Stop load balancer"""
        if self.update_task:
            self.update_task.cancel()

    def register_agent(
        self, agent_id: str, agent: BaseTradingAgent, initial_weight: float = 1.0
    ):
        """Register an agent with the load balancer"""
        self.agent_loads[agent_id] = AgentLoad(
            agent_id=agent_id,
            current_load=0.0,
            connections=0,
            response_time_ms=0.0,
            error_rate=0.0,
        )
        self.agent_weights[agent_id] = initial_weight

    async def balance_load(
        self, task: Dict[str, Any], algorithm: Optional[LoadBalancingAlgorithm] = None
    ) -> LoadBalancingDecision:
        """
        Balance load by selecting appropriate agent for task
        """
        start_time = datetime.now()

        try:
            task_id = task.get(
                "task_id",
                f"task_{hashlib.md5(json.dumps(task).encode()).hexdigest()[:8]}",
            )

            # Determine algorithm
            if algorithm is None:
                algorithm = self._determine_algorithm(task)

            # Get available agents
            available_agents = self._get_available_agents(task)

            if not available_agents:
                raise ValueError("No available agents for task")

            # Apply load balancing algorithm
            selected_agent = await self.algorithms[algorithm](available_agents, task)

            # Update agent load
            await self._update_agent_load(selected_agent, task)

            # Create decision
            decision_time = datetime.now() - start_time
            decision = LoadBalancingDecision(
                decision_id=f"load_balance_{task_id}",
                task_id=task_id,
                selected_agent=selected_agent,
                alternative_agents=[a for a in available_agents if a != selected_agent],
                algorithm=algorithm,
                load_factors=self._get_load_factors(available_agents),
                confidence=self._calculate_confidence(selected_agent, available_agents),
            )

            # Update metrics
            self._update_balance_metrics(algorithm)

            return decision

        except Exception as e:
            raise ValueError(f"Load balancing failed: {str(e)}")

    async def batch_balance(
        self,
        tasks: List[Dict[str, Any]],
        algorithm: Optional[LoadBalancingAlgorithm] = None,
    ) -> List[LoadBalancingDecision]:
        """
        Balance multiple tasks efficiently
        """
        decisions = []

        for task in tasks:
            try:
                decision = await self.balance_load(task, algorithm)
                decisions.append(decision)
            except Exception as e:
                # Create error decision
                decision = LoadBalancingDecision(
                    decision_id=f"error_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    task_id=task.get("task_id", "unknown"),
                    selected_agent="error",
                    algorithm=LoadBalancingAlgorithm.RANDOM,
                    confidence=0.0,
                )
                decisions.append(decision)

        return decisions

    async def get_system_load(self) -> Dict[str, Any]:
        """Get overall system load metrics"""

        if not self.agent_loads:
            return {"total_load": 0.0, "balanced": True}

        # Calculate aggregate metrics
        loads = [load.current_load for load in self.agent_loads.values()]
        response_times = [load.response_time_ms for load in self.agent_loads.values()]
        error_rates = [load.error_rate for load in self.agent_loads.values()]

        # Calculate load imbalance
        if len(loads) > 1:
            load_imbalance = statistics.stdev(loads) / statistics.mean(loads)
        else:
            load_imbalance = 0.0

        # Identify overloaded agents
        overloaded = [
            agent_id
            for agent_id, load in self.agent_loads.items()
            if load.current_load > self.load_thresholds["warning"]
        ]

        # Calculate system health
        health_scores = [load.health_score for load in self.agent_loads.values()]
        system_health = statistics.mean(health_scores) if health_scores else 1.0

        return {
            "total_agents": len(self.agent_loads),
            "avg_load": statistics.mean(loads) if loads else 0.0,
            "max_load": max(loads) if loads else 0.0,
            "min_load": min(loads) if loads else 0.0,
            "load_imbalance": load_imbalance,
            "avg_response_time_ms": (
                statistics.mean(response_times) if response_times else 0.0
            ),
            "avg_error_rate": statistics.mean(error_rates) if error_rates else 0.0,
            "overloaded_agents": overloaded,
            "system_health": system_health,
            "timestamp": datetime.now().isoformat(),
        }

    async def optimize_load_distribution(self) -> Dict[str, Any]:
        """Optimize load distribution across agents"""

        optimizations = []

        # Check for load imbalance
        system_load = await self.get_system_load()

        if system_load["load_imbalance"] > 0.3:  # 30% imbalance threshold
            # Identify overloaded and underloaded agents
            avg_load = system_load["avg_load"]

            for agent_id, load in self.agent_loads.items():
                if load.current_load > avg_load * 1.5:  # 50% above average
                    # This agent is overloaded
                    optimizations.append(
                        {
                            "type": "reduce_load",
                            "agent_id": agent_id,
                            "current_load": load.current_load,
                            "target_load": avg_load,
                            "action": "reassign_tasks",
                        }
                    )
                elif load.current_load < avg_load * 0.5:  # 50% below average
                    # This agent is underloaded
                    optimizations.append(
                        {
                            "type": "increase_load",
                            "agent_id": agent_id,
                            "current_load": load.current_load,
                            "target_load": avg_load,
                            "action": "assign_more_tasks",
                        }
                    )

        # Check for unhealthy agents
        for agent_id, load in self.agent_loads.items():
            if load.health_score < 0.6:  # Unhealthy threshold
                optimizations.append(
                    {
                        "type": "health_recovery",
                        "agent_id": agent_id,
                        "health_score": load.health_score,
                        "action": "reduce_load_until_recovery",
                    }
                )

        # Apply optimizations
        applied = []
        for opt in optimizations:
            result = await self._apply_optimization(opt)
            applied.append(result)

        return {
            "system_load_before": system_load,
            "proposed_optimizations": len(optimizations),
            "applied_optimizations": applied,
            "expected_improvement": self._estimate_load_improvement(optimizations),
            "timestamp": datetime.now().isoformat(),
        }

    async def _update_load_metrics(self):
        """Periodically update agent load metrics"""
        while True:
            try:
                await self._refresh_agent_metrics()
                await asyncio.sleep(self.update_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"Load metric update error: {e}")
                await asyncio.sleep(1)

    async def _refresh_agent_metrics(self):
        """Refresh metrics for all agents"""
        # In production, would query actual agent metrics
        # For demo, simulate metric updates

        for agent_id, load in self.agent_loads.items():
            # Simulate load changes
            import random

            # Random walk for load
            load_change = random.uniform(-0.05, 0.05)
            new_load = max(0.0, min(1.0, load.current_load + load_change))

            # Update metrics
            load.current_load = new_load
            load.connections = random.randint(0, 100)
            load.response_time_ms = random.uniform(10, 500)
            load.error_rate = random.uniform(0.0, 0.1)
            load.cpu_usage = random.uniform(0.1, 0.8)
            load.memory_usage = random.uniform(0.2, 0.7)
            load.last_updated = datetime.now()

    def _determine_algorithm(self, task: Dict[str, Any]) -> LoadBalancingAlgorithm:
        """Determine best load balancing algorithm for task"""

        task_type = task.get("type", "general")
        priority = task.get("priority", 1)

        if priority >= 9:  # Critical priority
            return LoadBalancingAlgorithm.LEAST_RESPONSE_TIME

        if task_type in ["market_data", "real_time"]:
            return LoadBalancingAlgorithm.LEAST_RESPONSE_TIME

        if task_type in ["batch_processing", "analytics"]:
            return LoadBalancingAlgorithm.WEIGHTED_ROUND_ROBIN

        # Check agent count
        if len(self.agent_loads) <= 3:
            return LoadBalancingAlgorithm.ROUND_ROBIN

        # Default based on system load
        system_load = sum(l.current_load for l in self.agent_loads.values()) / len(
            self.agent_loads
        )

        if system_load > 0.8:
            return LoadBalancingAlgorithm.LEAST_CONNECTIONS
        else:
            return LoadBalancingAlgorithm.WEIGHTED_ROUND_ROBIN

    def _get_available_agents(self, task: Dict[str, Any]) -> List[str]:
        """Get list of available agents for a task"""
        required_capabilities = task.get("required_capabilities", [])

        available = []
        for agent_id, load in self.agent_loads.items():
            # Check load threshold
            if load.current_load >= self.load_thresholds["reject"]:
                continue

            # Check health
            if load.health_score < 0.4:  # Very unhealthy
                continue

            # Check capabilities (simplified)
            # In production, would check actual agent capabilities

            available.append(agent_id)

        return available

    async def _round_robin(self, agents: List[str], task: Dict[str, Any]) -> str:
        """Round-robin load balancing"""
        if not hasattr(self, "_rr_index"):
            self._rr_index = 0

        selected = agents[self._rr_index % len(agents)]
        self._rr_index += 1

        return selected

    async def _least_connections(self, agents: List[str], task: Dict[str, Any]) -> str:
        """Least connections load balancing"""
        agent_connections = []

        for agent_id in agents:
            load = self.agent_loads[agent_id]
            agent_connections.append((agent_id, load.connections))

        # Select agent with least connections
        return min(agent_connections, key=lambda x: x[1])[0]

    async def _weighted_round_robin(
        self, agents: List[str], task: Dict[str, Any]
    ) -> str:
        """Weighted round-robin load balancing"""
        # Calculate weights based on agent health and load
        weights = []
        total_weight = 0

        for agent_id in agents:
            load = self.agent_loads[agent_id]
            weight = self.agent_weights.get(agent_id, 1.0)

            # Adjust weight based on load (inverse relationship)
            load_factor = 1.0 - load.current_load
            health_factor = load.health_score

            adjusted_weight = weight * load_factor * health_factor
            weights.append(adjusted_weight)
            total_weight += adjusted_weight

        if total_weight == 0:
            return await self._random(agents, task)

        # Normalize weights
        normalized = [w / total_weight for w in weights]

        # Weighted random selection
        return np.random.choice(agents, p=normalized)

    async def _least_response_time(
        self, agents: List[str], task: Dict[str, Any]
    ) -> str:
        """Least response time load balancing"""
        agent_times = []

        for agent_id in agents:
            load = self.agent_loads[agent_id]
            agent_times.append((agent_id, load.response_time_ms))

        # Select agent with least response time
        return min(agent_times, key=lambda x: x[1])[0]

    async def _random(self, agents: List[str], task: Dict[str, Any]) -> str:
        """Random load balancing"""
        import random

        return random.choice(agents)

    async def _update_agent_load(self, agent_id: str, task: Dict[str, Any]):
        """Update agent load after task assignment"""
        if agent_id in self.agent_loads:
            load = self.agent_loads[agent_id]

            # Estimate load increase from task
            task_complexity = task.get("complexity", 0.1)  # 0-1 scale
            load_increase = task_complexity * 0.1  # 10% of complexity

            load.current_load = min(1.0, load.current_load + load_increase)
            load.connections += 1
            load.last_updated = datetime.now()

    def _get_load_factors(self, agents: List[str]) -> Dict[str, float]:
        """Get load factors for agents"""
        factors = {}

        for agent_id in agents:
            if agent_id in self.agent_loads:
                load = self.agent_loads[agent_id]
                factors[agent_id] = {
                    "load": load.current_load,
                    "connections": load.connections,
                    "response_time": load.response_time_ms,
                    "health_score": load.health_score,
                }

        return factors

    def _calculate_confidence(
        self, selected_agent: str, available_agents: List[str]
    ) -> float:
        """Calculate confidence in load balancing decision"""
        if selected_agent not in self.agent_loads:
            return 0.5

        selected_load = self.agent_loads[selected_agent]

        # Base confidence on agent health
        confidence = selected_load.health_score

        # Adjust based on load difference
        if len(available_agents) > 1:
            loads = [self.agent_loads[a].current_load for a in available_agents]
            avg_load = statistics.mean(loads)

            # If selected agent has significantly lower load, increase confidence
            if selected_load.current_load < avg_load * 0.7:  # 30% lower
                confidence = min(1.0, confidence + 0.2)

        return confidence

    def _update_balance_metrics(self, algorithm: LoadBalancingAlgorithm):
        """Update load balancing metrics"""
        self.metrics["total_tasks"] += 1
        self.metrics["balanced_tasks"] += 1
        self.metrics["algorithm_usage"][algorithm.value] += 1

        # Update load imbalance
        system_load = asyncio.create_task(self.get_system_load())
        # Note: In production, would await this properly

    async def _apply_optimization(self, optimization: Dict[str, Any]) -> Dict[str, Any]:
        """Apply a load optimization"""
        opt_type = optimization["type"]
        agent_id = optimization["agent_id"]

        if opt_type == "reduce_load":
            # Reduce agent weight to decrease load
            current_weight = self.agent_weights.get(agent_id, 1.0)
            new_weight = max(0.1, current_weight * 0.5)  # Reduce by 50%
            self.agent_weights[agent_id] = new_weight

            return {
                **optimization,
                "applied": True,
                "new_weight": new_weight,
                "applied_at": datetime.now().isoformat(),
            }

        elif opt_type == "increase_load":
            # Increase agent weight to increase load
            current_weight = self.agent_weights.get(agent_id, 1.0)
            new_weight = min(2.0, current_weight * 1.5)  # Increase by 50%
            self.agent_weights[agent_id] = new_weight

            return {
                **optimization,
                "applied": True,
                "new_weight": new_weight,
                "applied_at": datetime.now().isoformat(),
            }

        elif opt_type == "health_recovery":
            # Mark agent for health monitoring
            # In production, would implement health recovery logic
            return {
                **optimization,
                "applied": True,
                "monitoring_started": True,
                "applied_at": datetime.now().isoformat(),
            }

        return {**optimization, "applied": False, "reason": "Unknown optimization type"}

    def _estimate_load_improvement(self, optimizations: List[Dict[str, Any]]) -> float:
        """Estimate expected load improvement from optimizations"""
        if not optimizations:
            return 0.0

        # Simple estimation
        load_reduction_ops = [o for o in optimizations if o["type"] == "reduce_load"]
        load_increase_ops = [o for o in optimizations if o["type"] == "increase_load"]

        total_improvement = 0.0

        for op in load_reduction_ops:
            current = op.get("current_load", 0.8)
            target = op.get("target_load", 0.5)
            improvement = current - target
            total_improvement += improvement

        for op in load_increase_ops:
            current = op.get("current_load", 0.2)
            target = op.get("target_load", 0.5)
            improvement = target - current
            total_improvement += improvement  # This is negative for increase

        # Normalize
        avg_improvement = (
            total_improvement / len(optimizations) if optimizations else 0.0
        )

        return max(0.0, min(1.0, avg_improvement))

    def get_load_balancer_state(self) -> Dict[str, Any]:
        """Get current load balancer state"""
        return {
            "total_agents": len(self.agent_loads),
            "agent_loads": {aid: load.dict() for aid, load in self.agent_loads.items()},
            "agent_weights": self.agent_weights,
            "metrics": self.metrics,
            "load_thresholds": self.load_thresholds,
            "algorithm_distribution": self.metrics["algorithm_usage"],
            "timestamp": datetime.now().isoformat(),
        }
