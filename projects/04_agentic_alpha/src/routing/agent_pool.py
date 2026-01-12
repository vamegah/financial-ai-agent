# projects/04_agentic_alpha/src/routing/agent_pool.py
"""
Agent pool for managing and reusing agent instances
"""

from typing import Dict, List, Optional, Any, Tuple, Type
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json
import uuid
from collections import defaultdict

from ..agents.base_agent import BaseTradingAgent


class AgentStatus(str, Enum):
    """Agent statuses"""

    IDLE = "idle"
    BUSY = "busy"
    ERROR = "error"
    RECOVERING = "recovering"
    TERMINATED = "terminated"


class AgentPoolConfig(BaseModel):
    """Agent pool configuration"""

    min_agents: int = 1
    max_agents: int = 10
    idle_timeout: timedelta = Field(default=timedelta(minutes=5))
    health_check_interval: timedelta = Field(default=timedelta(seconds=30))
    max_failures: int = 3
    warm_up_pool: bool = True


class PooledAgent(BaseModel):
    """Agent in the pool"""

    agent_id: str
    agent_type: str
    agent_instance: Any  # Actual agent instance
    status: AgentStatus = AgentStatus.IDLE
    created_at: datetime = Field(default_factory=datetime.now)
    last_used: datetime = Field(default_factory=datetime.now)
    usage_count: int = 0
    failure_count: int = 0
    current_task: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_available(self) -> bool:
        """Check if agent is available for work"""
        return self.status in [AgentStatus.IDLE, AgentStatus.RECOVERING]

    @property
    def idle_time(self) -> timedelta:
        """Calculate idle time"""
        return datetime.now() - self.last_used


class AgentPool:
    """
    Manages a pool of agent instances for efficient reuse
    """

    def __init__(self, config: AgentPoolConfig):
        self.config = config

        # Agent pools by type
        self.pools: Dict[str, Dict[str, PooledAgent]] = defaultdict(dict)
        self.agent_factories: Dict[str, Type[BaseTradingAgent]] = {}

        # Statistics
        self.stats = {
            "total_agents_created": 0,
            "total_agents_destroyed": 0,
            "agent_usage": defaultdict(int),
            "pool_hits": 0,
            "pool_misses": 0,
            "avg_wait_time": timedelta(0),
        }

        # Health check task
        self.health_task: Optional[asyncio.Task] = None
        self.running = False

        # Wait queue for agents
        self.wait_queue: Dict[str, asyncio.Queue] = defaultdict(asyncio.Queue)

    async def start(self):
        """Start the agent pool"""
        self.running = True

        # Warm up pool if configured
        if self.config.warm_up_pool:
            await self._warm_up_pools()

        # Start health checks
        self.health_task = asyncio.create_task(self._health_check_loop())

    async def stop(self):
        """Stop the agent pool"""
        self.running = False

        if self.health_task:
            self.health_task.cancel()
            try:
                await self.health_task
            except asyncio.CancelledError:
                pass

        # Clean up all agents
        await self._cleanup_all_pools()

    def register_agent_type(
        self,
        agent_type: str,
        factory: Type[BaseTradingAgent],
        init_kwargs: Dict[str, Any] = None,
    ):
        """Register an agent type with factory"""
        self.agent_factories[agent_type] = factory
        self.pools[agent_type] = {}

        if init_kwargs:
            # Store init kwargs for agent creation
            if not hasattr(self, "_agent_init_kwargs"):
                self._agent_init_kwargs = {}
            self._agent_init_kwargs[agent_type] = init_kwargs

    async def acquire_agent(
        self, agent_type: str, timeout: Optional[float] = None
    ) -> PooledAgent:
        """
        Acquire an agent from the pool
        """
        start_time = datetime.now()

        try:
            # Check if we have available agents
            available = self._get_available_agents(agent_type)

            if available:
                # Get idle agent
                agent = available[0]
                agent.status = AgentStatus.BUSY
                agent.last_used = datetime.now()
                agent.usage_count += 1

                self.stats["pool_hits"] += 1
                self.stats["agent_usage"][agent_type] += 1

                # Update wait time
                wait_time = datetime.now() - start_time
                self._update_wait_time_metrics(wait_time)

                return agent
            else:
                # No available agents, check if we can create new one
                if self._can_create_agent(agent_type):
                    # Create new agent
                    agent = await self._create_agent(agent_type)
                    agent.status = AgentStatus.BUSY

                    self.stats["pool_misses"] += 1
                    self.stats["agent_usage"][agent_type] += 1

                    wait_time = datetime.now() - start_time
                    self._update_wait_time_metrics(wait_time)

                    return agent
                else:
                    # Wait for agent to become available
                    if timeout:
                        try:
                            # Wait for agent availability
                            await asyncio.wait_for(
                                self._wait_for_agent(agent_type), timeout
                            )
                            # Try again after wait
                            return await self.acquire_agent(agent_type, timeout)
                        except asyncio.TimeoutError:
                            raise TimeoutError(
                                f"Timeout waiting for {agent_type} agent"
                            )
                    else:
                        # Wait indefinitely
                        await self._wait_for_agent(agent_type)
                        return await self.acquire_agent(agent_type, timeout)

        except Exception as e:
            raise ValueError(f"Failed to acquire {agent_type} agent: {str(e)}")

    async def release_agent(self, agent_id: str):
        """
        Release an agent back to the pool
        """
        agent = self._find_agent_by_id(agent_id)

        if not agent:
            raise ValueError(f"Agent {agent_id} not found in pool")

        # Reset agent state if needed
        await self._reset_agent_state(agent)

        # Update status
        agent.status = AgentStatus.IDLE
        agent.last_used = datetime.now()
        agent.current_task = None

        # Notify waiters
        await self._notify_waiters(agent.agent_type)

    async def execute_with_agent(
        self,
        agent_type: str,
        task: Callable,
        task_args: Tuple = (),
        task_kwargs: Dict[str, Any] = None,
    ) -> Any:
        """
        Execute a task with an agent from the pool
        """
        agent = None

        try:
            # Acquire agent
            agent = await self.acquire_agent(agent_type)

            # Set current task
            agent.current_task = (
                task.__name__ if hasattr(task, "__name__") else "unknown"
            )

            # Execute task
            if asyncio.iscoroutinefunction(task):
                result = await task(
                    agent.agent_instance, *task_args, **(task_kwargs or {})
                )
            else:
                result = task(agent.agent_instance, *task_args, **(task_kwargs or {}))

            return result

        finally:
            # Always release agent
            if agent:
                await self.release_agent(agent.agent_id)

    async def batch_execute(self, tasks: List[Dict[str, Any]]) -> List[Any]:
        """
        Execute multiple tasks with agents from the pool
        """
        results = []

        # Group tasks by agent type
        tasks_by_type = defaultdict(list)
        for i, task in enumerate(tasks):
            agent_type = task.get("agent_type", "default")
            tasks_by_type[agent_type].append((i, task))

        # Execute tasks for each agent type
        for agent_type, type_tasks in tasks_by_type.items():
            # Create execution tasks
            execution_tasks = []
            for idx, task_spec in type_tasks:
                task_func = task_spec["task"]
                task_args = task_spec.get("args", ())
                task_kwargs = task_spec.get("kwargs", {})

                execution_task = asyncio.create_task(
                    self.execute_with_agent(
                        agent_type, task_func, task_args, task_kwargs
                    )
                )
                execution_tasks.append((idx, execution_task))

            # Wait for all tasks
            for idx, task in execution_tasks:
                try:
                    result = await task
                    results.append((idx, {"success": True, "result": result}))
                except Exception as e:
                    results.append((idx, {"success": False, "error": str(e)}))

        # Sort by original index
        results.sort(key=lambda x: x[0])
        return [r[1] for r in results]

    async def get_pool_status(self) -> Dict[str, Any]:
        """Get current pool status"""

        status_by_type = {}
        for agent_type, agents in self.pools.items():
            total = len(agents)
            idle = sum(1 for a in agents.values() if a.status == AgentStatus.IDLE)
            busy = sum(1 for a in agents.values() if a.status == AgentStatus.BUSY)
            error = sum(1 for a in agents.values() if a.status == AgentStatus.ERROR)

            status_by_type[agent_type] = {
                "total": total,
                "idle": idle,
                "busy": busy,
                "error": error,
                "utilization": busy / max(total, 1),
                "avg_usage": (
                    statistics.mean([a.usage_count for a in agents.values()])
                    if agents
                    else 0
                ),
            }

        # Calculate overall statistics
        all_agents = [a for agents in self.pools.values() for a in agents.values()]
        total_agents = len(all_agents)

        if total_agents > 0:
            avg_idle_time = (
                statistics.mean(
                    [
                        a.idle_time.total_seconds()
                        for a in all_agents
                        if a.status == AgentStatus.IDLE
                    ]
                )
                if any(a.status == AgentStatus.IDLE for a in all_agents)
                else 0
            )

            health_rate = (
                sum(1 for a in all_agents if a.status != AgentStatus.ERROR)
                / total_agents
            )
        else:
            avg_idle_time = 0
            health_rate = 1.0

        return {
            "pools": status_by_type,
            "overall": {
                "total_agents": total_agents,
                "registered_types": list(self.pools.keys()),
                "avg_idle_time_seconds": avg_idle_time,
                "health_rate": health_rate,
                "pool_hit_rate": self.stats["pool_hits"]
                / max(self.stats["pool_hits"] + self.stats["pool_misses"], 1),
            },
            "statistics": {
                **self.stats,
                "avg_wait_time_ms": self.stats["avg_wait_time"].total_seconds() * 1000,
            },
            "config": self.config.dict(),
            "timestamp": datetime.now().isoformat(),
        }

    async def resize_pool(self, agent_type: str, target_size: int) -> Dict[str, Any]:
        """
        Resize agent pool for a specific type
        """
        if agent_type not in self.pools:
            raise ValueError(f"Agent type {agent_type} not registered")

        current_size = len(self.pools[agent_type])

        if target_size > current_size:
            # Increase pool size
            added = await self._increase_pool_size(
                agent_type, target_size - current_size
            )
            action = "increased"
        elif target_size < current_size:
            # Decrease pool size
            removed = await self._decrease_pool_size(
                agent_type, current_size - target_size
            )
            action = "decreased"
        else:
            added = 0
            removed = 0
            action = "unchanged"

        return {
            "agent_type": agent_type,
            "previous_size": current_size,
            "new_size": len(self.pools[agent_type]),
            "action": action,
            "agents_added": added if "added" in locals() else 0,
            "agents_removed": removed if "removed" in locals() else 0,
            "timestamp": datetime.now().isoformat(),
        }

    async def _warm_up_pools(self):
        """Warm up agent pools with initial agents"""
        for agent_type in self.agent_factories.keys():
            target_size = max(self.config.min_agents, 1)

            for _ in range(target_size):
                try:
                    await self._create_agent(agent_type)
                except Exception as e:
                    print(f"Failed to warm up {agent_type} agent: {e}")

    async def _health_check_loop(self):
        """Periodic health check loop"""
        while self.running:
            try:
                await self._perform_health_checks()
                await asyncio.sleep(self.config.health_check_interval.total_seconds())
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"Health check error: {e}")
                await asyncio.sleep(1)

    async def _perform_health_checks(self):
        """Perform health checks on all agents"""
        for agent_type, agents in self.pools.items():
            for agent_id, agent in list(agents.items()):
                try:
                    # Check agent health
                    healthy = await self._check_agent_health(agent)

                    if not healthy:
                        agent.failure_count += 1

                        if agent.failure_count >= self.config.max_failures:
                            # Too many failures, terminate agent
                            await self._terminate_agent(agent)
                        else:
                            # Mark for recovery
                            agent.status = AgentStatus.RECOVERING
                    else:
                        # Reset failure count on success
                        agent.failure_count = 0

                        # If recovering and now healthy, mark as idle
                        if agent.status == AgentStatus.RECOVERING:
                            agent.status = AgentStatus.IDLE

                except Exception as e:
                    print(f"Health check failed for agent {agent_id}: {e}")

    async def _create_agent(self, agent_type: str) -> PooledAgent:
        """Create a new agent instance"""
        if agent_type not in self.agent_factories:
            raise ValueError(f"No factory registered for agent type {agent_type}")

        factory = self.agent_factories[agent_type]

        # Get init kwargs
        init_kwargs = getattr(self, "_agent_init_kwargs", {}).get(agent_type, {})

        # Create agent instance
        agent_instance = factory(**init_kwargs)

        # Generate agent ID
        agent_id = f"{agent_type}_{uuid.uuid4().hex[:8]}"

        # Create pooled agent
        pooled_agent = PooledAgent(
            agent_id=agent_id,
            agent_type=agent_type,
            agent_instance=agent_instance,
            status=AgentStatus.IDLE,
            metadata={"created_via": "pool"},
        )

        # Add to pool
        self.pools[agent_type][agent_id] = pooled_agent
        self.stats["total_agents_created"] += 1

        return pooled_agent

    async def _terminate_agent(self, agent: PooledAgent):
        """Terminate an agent and remove from pool"""
        agent_type = agent.agent_type
        agent_id = agent.agent_id

        # Clean up agent resources
        if hasattr(agent.agent_instance, "cleanup"):
            try:
                await agent.agent_instance.cleanup()
            except Exception as e:
                print(f"Error cleaning up agent {agent_id}: {e}")

        # Remove from pool
        if agent_type in self.pools and agent_id in self.pools[agent_type]:
            del self.pools[agent_type][agent_id]
            self.stats["total_agents_destroyed"] += 1

    async def _cleanup_all_pools(self):
        """Clean up all agents in all pools"""
        cleanup_tasks = []

        for agent_type, agents in self.pools.items():
            for agent in agents.values():
                cleanup_tasks.append(asyncio.create_task(self._terminate_agent(agent)))

        if cleanup_tasks:
            await asyncio.gather(*cleanup_tasks, return_exceptions=True)

    def _get_available_agents(self, agent_type: str) -> List[PooledAgent]:
        """Get list of available agents of a type"""
        if agent_type not in self.pools:
            return []

        return [
            agent for agent in self.pools[agent_type].values() if agent.is_available
        ]

    def _can_create_agent(self, agent_type: str) -> bool:
        """Check if we can create a new agent"""
        if agent_type not in self.pools:
            return False

        current_count = len(self.pools[agent_type])
        return current_count < self.config.max_agents

    async def _wait_for_agent(self, agent_type: str):
        """Wait for an agent to become available"""
        queue = self.wait_queue[agent_type]
        await queue.get()

    async def _notify_waiters(self, agent_type: str):
        """Notify waiters that an agent is available"""
        queue = self.wait_queue[agent_type]

        # Put a notification in the queue
        try:
            queue.put_nowait(True)
        except asyncio.QueueFull:
            pass  # Queue is full, waiters will get notified eventually

    def _find_agent_by_id(self, agent_id: str) -> Optional[PooledAgent]:
        """Find agent by ID across all pools"""
        for agents in self.pools.values():
            if agent_id in agents:
                return agents[agent_id]
        return None

    async def _reset_agent_state(self, agent: PooledAgent):
        """Reset agent state before returning to pool"""
        # Call agent's reset method if available
        if hasattr(agent.agent_instance, "reset_state"):
            try:
                await agent.agent_instance.reset_state()
            except Exception as e:
                print(f"Error resetting agent {agent.agent_id}: {e}")

    async def _check_agent_health(self, agent: PooledAgent) -> bool:
        """Check if agent is healthy"""
        try:
            # Call agent's health check method if available
            if hasattr(agent.agent_instance, "check_health"):
                return await agent.agent_instance.check_health()

            # Default health check: agent is healthy if not in error state
            return agent.status != AgentStatus.ERROR

        except Exception:
            return False

    async def _increase_pool_size(self, agent_type: str, count: int) -> int:
        """Increase pool size by creating new agents"""
        created = 0

        for _ in range(count):
            if self._can_create_agent(agent_type):
                try:
                    await self._create_agent(agent_type)
                    created += 1
                except Exception as e:
                    print(f"Failed to create {agent_type} agent: {e}")
            else:
                break

        return created

    async def _decrease_pool_size(self, agent_type: str, count: int) -> int:
        """Decrease pool size by removing idle agents"""
        removed = 0

        # Get idle agents
        idle_agents = [
            agent
            for agent in self.pools[agent_type].values()
            if agent.status == AgentStatus.IDLE
        ]

        # Sort by idle time (oldest first)
        idle_agents.sort(key=lambda a: a.idle_time, reverse=True)

        # Remove up to count agents
        for agent in idle_agents[:count]:
            try:
                await self._terminate_agent(agent)
                removed += 1
            except Exception as e:
                print(f"Failed to remove agent {agent.agent_id}: {e}")

        return removed

    def _update_wait_time_metrics(self, wait_time: timedelta):
        """Update average wait time metrics"""
        current_avg = self.stats["avg_wait_time"]
        total_acquires = self.stats["pool_hits"] + self.stats["pool_misses"]

        if total_acquires == 0:
            self.stats["avg_wait_time"] = wait_time
        else:
            self.stats["avg_wait_time"] = (
                current_avg * (total_acquires - 1) + wait_time
            ) / total_acquires
