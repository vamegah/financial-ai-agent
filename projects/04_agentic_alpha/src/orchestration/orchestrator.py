# projects/04_agentic_alpha/src/orchestration/orchestrator.py
"""
Main orchestrator for coordinating multi-agent trading activities
"""

from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json
import uuid
from concurrent.futures import ThreadPoolExecutor

from ..models.trading_models import TradeSignal, Portfolio
from ..models.order_models import Order
from ..models.risk_models import RiskMetrics
from ..models.compliance_models import ComplianceReport
from ..agents.supervisor_agent import SupervisorAgent
from .workflow_manager import WorkflowManager
from .state_coordinator import StateCoordinator
from .conflict_resolver import ConflictResolver


class OrchestrationMode(str, Enum):
    """Orchestration modes"""

    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    HYBRID = "hybrid"
    ADAPTIVE = "adaptive"


class OrchestrationPlan(BaseModel):
    """Plan for orchestrating trading activities"""

    plan_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    mode: OrchestrationMode
    workflow_steps: List[Dict[str, Any]]
    agent_assignments: Dict[str, List[str]]  # step -> agent_ids
    dependencies: List[Tuple[str, str]]  # (step1, step2) where step1 depends on step2
    constraints: Dict[str, Any]
    priority: int = 1
    timeout: timedelta = Field(default=timedelta(minutes=5))
    created_at: datetime = Field(default_factory=datetime.now)


class OrchestrationResult(BaseModel):
    """Result of orchestration"""

    plan_id: str
    success: bool
    results: Dict[str, Any]  # step -> result
    execution_time: timedelta
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    agent_performance: Dict[str, Dict[str, Any]]
    timestamp: datetime = Field(default_factory=datetime.now)


class TradingOrchestrator:
    """
    Main orchestrator that coordinates all trading agents and workflows
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.workflow_manager = WorkflowManager(config)
        self.state_coordinator = StateCoordinator(config)
        self.conflict_resolver = ConflictResolver(config)

        # Agent registry
        self.agents: Dict[str, Any] = {}
        self.agent_capabilities: Dict[str, List[str]] = {}

        # Workflow registry
        self.workflows: Dict[str, Callable] = {}
        self.workflow_history: List[Dict[str, Any]] = []

        # Performance monitoring
        self.metrics = {
            "total_workflows": 0,
            "successful_workflows": 0,
            "failed_workflows": 0,
            "avg_execution_time": timedelta(0),
            "agent_utilization": {},
            "resource_utilization": {},
        }

        # Thread pool for parallel execution
        self.thread_pool = ThreadPoolExecutor(max_workers=config.get("max_workers", 10))

        # State
        self.current_workflows: Dict[str, asyncio.Task] = {}
        self.system_state = "READY"

    def register_agent(
        self, agent_id: str, agent_instance: Any, capabilities: List[str]
    ):
        """Register an agent with the orchestrator"""
        self.agents[agent_id] = agent_instance
        self.agent_capabilities[agent_id] = capabilities

    def register_workflow(self, workflow_id: str, workflow_func: Callable):
        """Register a workflow"""
        self.workflows[workflow_id] = workflow_func

    async def execute_trading_cycle(
        self, portfolio: Portfolio, market_data: Any
    ) -> OrchestrationResult:
        """
        Execute a complete trading cycle
        """
        start_time = datetime.now()

        try:
            # Create orchestration plan
            plan = await self._create_trading_plan(portfolio, market_data)

            # Execute plan
            results = await self._execute_plan(plan, portfolio, market_data)

            # Coordinate state across agents
            await self.state_coordinator.coordinate_state(self.agents, results)

            # Resolve any conflicts
            conflicts = await self.conflict_resolver.detect_conflicts(results)
            if conflicts:
                resolution = await self.conflict_resolver.resolve_conflicts(
                    conflicts, self.agents
                )
                results["conflict_resolution"] = resolution

            execution_time = datetime.now() - start_time

            # Update metrics
            self._update_metrics(True, execution_time, plan)

            result = OrchestrationResult(
                plan_id=plan.plan_id,
                success=True,
                results=results,
                execution_time=execution_time,
                agent_performance=self._collect_agent_performance(),
            )

            # Log workflow
            self.workflow_history.append(
                {
                    "plan_id": plan.plan_id,
                    "timestamp": datetime.now().isoformat(),
                    "result": result.dict(),
                    "portfolio_id": portfolio.portfolio_id,
                }
            )

            return result

        except Exception as e:
            execution_time = datetime.now() - start_time
            self._update_metrics(False, execution_time, None)

            return OrchestrationResult(
                plan_id="error",
                success=False,
                results={},
                execution_time=execution_time,
                errors=[str(e)],
            )

    async def execute_specific_workflow(
        self, workflow_id: str, inputs: Dict[str, Any]
    ) -> OrchestrationResult:
        """
        Execute a specific workflow
        """
        start_time = datetime.now()

        try:
            if workflow_id not in self.workflows:
                raise ValueError(f"Workflow {workflow_id} not found")

            workflow = self.workflows[workflow_id]

            # Determine which agents are needed
            required_agents = self._determine_required_agents(workflow_id, inputs)

            # Check agent availability
            available = await self._check_agent_availability(required_agents)
            if not available["all_available"]:
                raise ValueError(f"Agents not available: {available['missing']}")

            # Execute workflow
            result = await workflow(inputs, self.agents)

            execution_time = datetime.now() - start_time

            # Update metrics
            self.metrics["total_workflows"] += 1
            self.metrics["successful_workflows"] += 1

            return OrchestrationResult(
                plan_id=workflow_id,
                success=True,
                results=result,
                execution_time=execution_time,
                agent_performance=self._collect_agent_performance(),
            )

        except Exception as e:
            execution_time = datetime.now() - start_time
            self.metrics["total_workflows"] += 1
            self.metrics["failed_workflows"] += 1

            return OrchestrationResult(
                plan_id=workflow_id,
                success=False,
                results={},
                execution_time=execution_time,
                errors=[str(e)],
            )

    async def execute_parallel_workflows(
        self, workflows: List[Dict[str, Any]]
    ) -> Dict[str, OrchestrationResult]:
        """
        Execute multiple workflows in parallel
        """
        tasks = []
        workflow_map = {}

        for workflow_spec in workflows:
            workflow_id = workflow_spec["id"]
            inputs = workflow_spec.get("inputs", {})

            task = asyncio.create_task(
                self.execute_specific_workflow(workflow_id, inputs)
            )
            tasks.append(task)
            workflow_map[task] = workflow_id

        # Wait for all tasks
        results = {}
        completed = await asyncio.gather(*tasks, return_exceptions=True)

        for task, result in zip(workflow_map.keys(), completed):
            workflow_id = workflow_map[task]

            if isinstance(result, Exception):
                results[workflow_id] = OrchestrationResult(
                    plan_id=workflow_id,
                    success=False,
                    results={},
                    execution_time=timedelta(0),
                    errors=[str(result)],
                )
            else:
                results[workflow_id] = result

        return results

    async def monitor_and_adjust(
        self, portfolio: Portfolio, market_data: Any
    ) -> Dict[str, Any]:
        """
        Monitor system and adjust orchestration parameters
        """
        try:
            # Get system metrics
            system_metrics = self._collect_system_metrics()

            # Check for bottlenecks
            bottlenecks = await self._identify_bottlenecks(system_metrics)

            # Adjust orchestration if needed
            adjustments = {}
            if bottlenecks:
                adjustments = await self._adjust_orchestration(bottlenecks)

            # Check resource utilization
            resource_issues = self._check_resource_utilization(system_metrics)
            if resource_issues:
                adjustments["resource_adjustments"] = resource_issues

            # Update system state
            self.system_state = self._determine_system_state(system_metrics)

            result = {
                "system_metrics": system_metrics,
                "bottlenecks": bottlenecks,
                "adjustments": adjustments,
                "system_state": self.system_state,
                "timestamp": datetime.now().isoformat(),
            }

            return result

        except Exception as e:
            return {"error": str(e), "timestamp": datetime.now().isoformat()}

    async def _create_trading_plan(
        self, portfolio: Portfolio, market_data: Any
    ) -> OrchestrationPlan:
        """Create an orchestration plan for trading"""

        # Analyze portfolio and market conditions
        portfolio_analysis = await self._analyze_portfolio(portfolio, market_data)
        market_analysis = await self._analyze_market(market_data)

        # Determine optimal orchestration mode
        mode = self._determine_orchestration_mode(portfolio_analysis, market_analysis)

        # Define workflow steps
        steps = [
            {
                "id": "market_analysis",
                "agents": ["market_analyst"],
                "inputs": {"market_data": market_data},
                "outputs": ["market_conditions", "trading_signals"],
                "timeout": timedelta(seconds=30),
            },
            {
                "id": "risk_assessment",
                "agents": ["risk_assessor"],
                "inputs": {
                    "portfolio": portfolio,
                    "market_analysis": "market_analysis.output",
                },
                "outputs": ["risk_metrics", "position_limits"],
                "timeout": timedelta(seconds=45),
            },
            {
                "id": "compliance_check",
                "agents": ["compliance_agent"],
                "inputs": {
                    "portfolio": portfolio,
                    "trading_signals": "market_analysis.trading_signals",
                },
                "outputs": ["compliance_report", "approved_signals"],
                "timeout": timedelta(seconds=60),
            },
            {
                "id": "portfolio_optimization",
                "agents": ["portfolio_agent"],
                "inputs": {
                    "portfolio": portfolio,
                    "risk_metrics": "risk_assessment.risk_metrics",
                    "approved_signals": "compliance_check.approved_signals",
                },
                "outputs": ["optimization_result", "rebalancing_plan"],
                "timeout": timedelta(minutes=2),
            },
            {
                "id": "trade_execution",
                "agents": ["execution_agent"],
                "inputs": {
                    "rebalancing_plan": "portfolio_optimization.rebalancing_plan"
                },
                "outputs": ["execution_results", "trade_confirmation"],
                "timeout": timedelta(minutes=5),
            },
            {
                "id": "supervision",
                "agents": ["supervisor_agent"],
                "inputs": {"all_results": "previous_steps", "portfolio": portfolio},
                "outputs": ["final_report", "system_adjustments"],
                "timeout": timedelta(seconds=90),
            },
        ]

        # Define dependencies
        dependencies = [
            ("risk_assessment", "market_analysis"),
            ("compliance_check", "market_analysis"),
            ("portfolio_optimization", "risk_assessment"),
            ("portfolio_optimization", "compliance_check"),
            ("trade_execution", "portfolio_optimization"),
            ("supervision", "trade_execution"),
        ]

        # Define constraints
        constraints = {
            "max_concurrent_agents": 3,
            "memory_limit_mb": 1024,
            "cpu_limit_percent": 80,
            "network_latency_ms": 100,
        }

        return OrchestrationPlan(
            mode=mode,
            workflow_steps=steps,
            agent_assignments=self._assign_agents_to_steps(steps),
            dependencies=dependencies,
            constraints=constraints,
            priority=portfolio.priority if hasattr(portfolio, "priority") else 1,
            timeout=timedelta(minutes=10),
        )

    async def _execute_plan(
        self, plan: OrchestrationPlan, portfolio: Portfolio, market_data: Any
    ) -> Dict[str, Any]:
        """Execute the orchestration plan"""

        results = {}
        executed_steps = set()

        # Execute based on mode
        if plan.mode == OrchestrationMode.SEQUENTIAL:
            results = await self._execute_sequential(plan, portfolio, market_data)
        elif plan.mode == OrchestrationMode.PARALLEL:
            results = await self._execute_parallel(plan, portfolio, market_data)
        elif plan.mode == OrchestrationMode.HYBRID:
            results = await self._execute_hybrid(plan, portfolio, market_data)
        else:  # ADAPTIVE
            results = await self._execute_adaptive(plan, portfolio, market_data)

        return results

    async def _execute_sequential(
        self, plan: OrchestrationPlan, portfolio: Portfolio, market_data: Any
    ) -> Dict[str, Any]:
        """Execute steps sequentially"""
        results = {}

        for step in plan.workflow_steps:
            step_id = step["id"]

            # Check dependencies
            if not self._check_dependencies(step_id, plan.dependencies, results):
                continue

            # Execute step
            step_result = await self._execute_step(
                step, portfolio, market_data, results
            )
            results[step_id] = step_result

            # Update agent utilization
            for agent_id in step.get("agents", []):
                self._update_agent_utilization(
                    agent_id, step_result.get("execution_time", timedelta(0))
                )

        return results

    async def _execute_parallel(
        self, plan: OrchestrationPlan, portfolio: Portfolio, market_data: Any
    ) -> Dict[str, Any]:
        """Execute steps in parallel where possible"""
        results = {}
        tasks = []
        step_map = {}

        # Group steps by dependency level
        dependency_levels = self._calculate_dependency_levels(
            plan.workflow_steps, plan.dependencies
        )

        # Execute each level in parallel
        for level in sorted(dependency_levels.keys()):
            level_steps = dependency_levels[level]

            # Create tasks for this level
            level_tasks = []
            for step in level_steps:
                task = asyncio.create_task(
                    self._execute_step(step, portfolio, market_data, results)
                )
                level_tasks.append(task)
                step_map[task] = step["id"]

            # Wait for all tasks in this level
            level_results = await asyncio.gather(*level_tasks, return_exceptions=True)

            # Process results
            for task, result in zip(level_tasks, level_results):
                step_id = step_map[task]

                if isinstance(result, Exception):
                    results[step_id] = {"error": str(result)}
                else:
                    results[step_id] = result

        return results

    async def _execute_hybrid(
        self, plan: OrchestrationPlan, portfolio: Portfolio, market_data: Any
    ) -> Dict[str, Any]:
        """Execute with hybrid strategy"""
        # Identify which steps can be parallelized
        parallelizable = []
        sequential = []

        for step in plan.workflow_steps:
            if self._can_parallelize(step, plan.dependencies):
                parallelizable.append(step)
            else:
                sequential.append(step)

        # Execute sequential steps first
        results = {}
        for step in sequential:
            step_result = await self._execute_step(
                step, portfolio, market_data, results
            )
            results[step["id"]] = step_result

        # Then execute parallelizable steps
        if parallelizable:
            parallel_results = await self._execute_parallel(
                OrchestrationPlan(
                    mode=OrchestrationMode.PARALLEL,
                    workflow_steps=parallelizable,
                    agent_assignments=plan.agent_assignments,
                    dependencies=plan.dependencies,
                    constraints=plan.constraints,
                ),
                portfolio,
                market_data,
            )
            results.update(parallel_results)

        return results

    async def _execute_adaptive(
        self, plan: OrchestrationPlan, portfolio: Portfolio, market_data: Any
    ) -> Dict[str, Any]:
        """Execute with adaptive strategy based on conditions"""

        # Monitor system conditions
        system_conditions = await self._monitor_system_conditions()

        # Adjust strategy based on conditions
        if system_conditions["load"] > 0.8:
            # High load, use sequential
            return await self._execute_sequential(plan, portfolio, market_data)
        elif system_conditions["latency"] > 100:
            # High latency, use parallel for independent steps
            return await self._execute_hybrid(plan, portfolio, market_data)
        else:
            # Normal conditions, use optimal strategy
            return await self._execute_hybrid(plan, portfolio, market_data)

    async def _execute_step(
        self,
        step: Dict[str, Any],
        portfolio: Portfolio,
        market_data: Any,
        previous_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute a single workflow step"""
        start_time = datetime.now()

        try:
            step_id = step["id"]
            agents = step.get("agents", [])

            # Prepare inputs
            inputs = self._prepare_step_inputs(
                step, portfolio, market_data, previous_results
            )

            # Execute with assigned agents
            step_results = {}
            for agent_id in agents:
                if agent_id in self.agents:
                    agent = self.agents[agent_id]

                    # Execute agent-specific task
                    agent_result = await self._execute_agent_task(
                        agent, step_id, inputs
                    )

                    step_results[agent_id] = agent_result
                else:
                    step_results[agent_id] = {"error": f"Agent {agent_id} not found"}

            execution_time = datetime.now() - start_time

            return {
                "step_id": step_id,
                "success": all("error" not in r for r in step_results.values()),
                "results": step_results,
                "execution_time": execution_time,
                "timestamp": start_time.isoformat(),
            }

        except Exception as e:
            execution_time = datetime.now() - start_time

            return {
                "step_id": step["id"],
                "success": False,
                "error": str(e),
                "execution_time": execution_time,
                "timestamp": start_time.isoformat(),
            }

    async def _execute_agent_task(
        self, agent: Any, task_type: str, inputs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute a task with a specific agent"""

        if task_type == "market_analysis":
            if hasattr(agent, "analyze_market_conditions"):
                result = await agent.analyze_market_conditions(
                    inputs.get("symbol", "AAPL"), inputs.get("market_data")
                )
                return result.dict() if hasattr(result, "dict") else result

        elif task_type == "risk_assessment":
            if hasattr(agent, "assess_trade_risk"):
                result = await agent.assess_trade_risk(
                    inputs.get("trade_signal"),
                    inputs.get("portfolio"),
                    inputs.get("market_data"),
                )
                return result.dict() if hasattr(result, "dict") else result

        elif task_type == "compliance_check":
            if hasattr(agent, "check_trade_compliance"):
                result = await agent.check_trade_compliance(
                    inputs.get("trade_signal"), inputs.get("portfolio")
                )
                return result.dict() if hasattr(result, "dict") else result

        elif task_type == "portfolio_optimization":
            if hasattr(agent, "optimize_allocation"):
                result = await agent.optimize_allocation(
                    inputs.get("portfolio"),
                    inputs.get("market_data"),
                    inputs.get("constraints", {}),
                )
                return result.dict() if hasattr(result, "dict") else result

        elif task_type == "trade_execution":
            if hasattr(agent, "execute_order"):
                result = await agent.execute_order(
                    inputs.get("order"),
                    inputs.get("market_data"),
                    inputs.get("parameters"),
                )
                return result.dict() if hasattr(result, "dict") else result

        elif task_type == "supervision":
            if hasattr(agent, "evaluate_trade_signal"):
                result = await agent.evaluate_trade_signal(
                    inputs.get("trade_signal"),
                    inputs.get("market_data"),
                    inputs.get("portfolio"),
                )
                return result.dict() if hasattr(result, "dict") else result

        return {"error": f"Task type {task_type} not supported by agent"}

    def _update_metrics(
        self,
        success: bool,
        execution_time: timedelta,
        plan: Optional[OrchestrationPlan],
    ):
        """Update performance metrics"""
        self.metrics["total_workflows"] += 1

        if success:
            self.metrics["successful_workflows"] += 1
        else:
            self.metrics["failed_workflows"] += 1

        # Update average execution time
        current_avg = self.metrics["avg_execution_time"]
        total = self.metrics["total_workflows"]
        self.metrics["avg_execution_time"] = (
            current_avg * (total - 1) + execution_time
        ) / total

    def _update_agent_utilization(self, agent_id: str, execution_time: timedelta):
        """Update agent utilization metrics"""
        if agent_id not in self.metrics["agent_utilization"]:
            self.metrics["agent_utilization"][agent_id] = {
                "total_time": timedelta(0),
                "task_count": 0,
            }

        self.metrics["agent_utilization"][agent_id]["total_time"] += execution_time
        self.metrics["agent_utilization"][agent_id]["task_count"] += 1

    def _collect_agent_performance(self) -> Dict[str, Dict[str, Any]]:
        """Collect performance metrics for all agents"""
        performance = {}

        for agent_id, agent in self.agents.items():
            if hasattr(agent, "get_agent_state"):
                state = agent.get_agent_state()
                performance[agent_id] = {
                    "state": state,
                    "utilization": self.metrics["agent_utilization"].get(agent_id, {}),
                }

        return performance

    def _collect_system_metrics(self) -> Dict[str, Any]:
        """Collect system-wide metrics"""
        import psutil
        import os

        # System metrics
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage("/")

        # Process metrics
        process = psutil.Process(os.getpid())
        process_memory = process.memory_info().rss / 1024 / 1024  # MB
        process_cpu = process.cpu_percent(interval=1)

        # Network metrics (simplified)
        net_io = psutil.net_io_counters()

        return {
            "system": {
                "cpu_percent": cpu_percent,
                "memory_percent": memory.percent,
                "memory_available_gb": memory.available / 1024 / 1024 / 1024,
                "disk_percent": disk.percent,
                "disk_free_gb": disk.free / 1024 / 1024 / 1024,
            },
            "process": {
                "memory_mb": process_memory,
                "cpu_percent": process_cpu,
                "threads": process.num_threads(),
            },
            "network": {
                "bytes_sent_mb": net_io.bytes_sent / 1024 / 1024,
                "bytes_recv_mb": net_io.bytes_recv / 1024 / 1024,
            },
            "orchestration": self.metrics,
            "timestamp": datetime.now().isoformat(),
        }

    async def _identify_bottlenecks(
        self, metrics: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Identify system bottlenecks"""
        bottlenecks = []

        # Check CPU
        if metrics["system"]["cpu_percent"] > 80:
            bottlenecks.append(
                {
                    "type": "cpu",
                    "severity": "high",
                    "current": metrics["system"]["cpu_percent"],
                    "threshold": 80,
                }
            )

        # Check memory
        if metrics["system"]["memory_percent"] > 85:
            bottlenecks.append(
                {
                    "type": "memory",
                    "severity": "high",
                    "current": metrics["system"]["memory_percent"],
                    "threshold": 85,
                }
            )

        # Check agent utilization
        for agent_id, utilization in self.metrics["agent_utilization"].items():
            if utilization.get("task_count", 0) > 100:  # Too many tasks
                bottlenecks.append(
                    {
                        "type": "agent_overload",
                        "agent": agent_id,
                        "severity": "medium",
                        "task_count": utilization["task_count"],
                    }
                )

        # Check execution times
        if self.metrics["avg_execution_time"].total_seconds() > 300:  # 5 minutes
            bottlenecks.append(
                {
                    "type": "slow_execution",
                    "severity": "medium",
                    "avg_execution_time_seconds": self.metrics[
                        "avg_execution_time"
                    ].total_seconds(),
                    "threshold": 300,
                }
            )

        return bottlenecks

    async def _adjust_orchestration(
        self, bottlenecks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Adjust orchestration based on bottlenecks"""
        adjustments = {}

        for bottleneck in bottlenecks:
            if bottleneck["type"] == "cpu":
                adjustments["reduce_parallelism"] = True
                adjustments["max_workers"] = max(1, self.thread_pool._max_workers // 2)

            elif bottleneck["type"] == "memory":
                adjustments["clear_caches"] = True
                adjustments["reduce_batch_size"] = True

            elif bottleneck["type"] == "agent_overload":
                agent_id = bottleneck["agent"]
                if agent_id in self.agents:
                    # Reduce workload for this agent
                    adjustments[f"reduce_workload_{agent_id}"] = True

            elif bottleneck["type"] == "slow_execution":
                adjustments["increase_timeouts"] = True
                adjustments["optimize_dependencies"] = True

        # Apply adjustments
        if "reduce_parallelism" in adjustments:
            self.thread_pool._max_workers = adjustments["max_workers"]

        return adjustments

    def get_orchestrator_state(self) -> Dict[str, Any]:
        """Get current orchestrator state"""
        return {
            "system_state": self.system_state,
            "registered_agents": list(self.agents.keys()),
            "registered_workflows": list(self.workflows.keys()),
            "metrics": {
                **self.metrics,
                "avg_execution_time_seconds": self.metrics[
                    "avg_execution_time"
                ].total_seconds(),
            },
            "active_workflows": len(self.current_workflows),
            "workflow_history_count": len(self.workflow_history),
            "timestamp": datetime.now().isoformat(),
        }
