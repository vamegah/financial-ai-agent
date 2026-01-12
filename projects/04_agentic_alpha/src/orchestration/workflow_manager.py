# projects/04_agentic_alpha/src/orchestration/workflow_manager.py
"""
Workflow manager for defining and managing trading workflows
"""

from typing import Dict, List, Optional, Any, Callable, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
from pydantic import BaseModel, Field, validator
import json
import networkx as nx


class WorkflowType(str, Enum):
    """Types of trading workflows"""

    TRADE_EXECUTION = "trade_execution"
    PORTFOLIO_REBALANCING = "portfolio_rebalancing"
    RISK_MONITORING = "risk_monitoring"
    COMPLIANCE_CHECK = "compliance_check"
    MARKET_ANALYSIS = "market_analysis"
    STRATEGY_BACKTESTING = "strategy_backtesting"
    EXCEPTION_HANDLING = "exception_handling"


class WorkflowStep(BaseModel):
    """Individual step in a workflow"""

    step_id: str
    name: str
    description: str
    agent_type: str  # Type of agent that can execute this step
    inputs: Dict[str, str]  # Input mapping
    outputs: List[str]  # Expected outputs
    timeout: timedelta = Field(default=timedelta(seconds=30))
    retry_count: int = Field(default=3, ge=0)
    retry_delay: timedelta = Field(default=timedelta(seconds=5))
    priority: int = Field(default=1, ge=1, le=10)


class WorkflowDefinition(BaseModel):
    """Complete workflow definition"""

    workflow_id: str
    name: str
    description: str
    type: WorkflowType
    steps: List[WorkflowStep]
    dependencies: List[Tuple[str, str]]  # (step1, step2) where step1 depends on step2
    entry_points: List[str]  # Starting steps
    exit_points: List[str]  # Ending steps
    version: str = "1.0.0"
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)

    @validator("dependencies")
    def validate_dependencies(cls, v, values):
        """Validate that dependencies reference existing steps"""
        step_ids = [step.step_id for step in values.get("steps", [])]

        for dep_from, dep_to in v:
            if dep_from not in step_ids:
                raise ValueError(f"Dependency from non-existent step: {dep_from}")
            if dep_to not in step_ids:
                raise ValueError(f"Dependency to non-existent step: {dep_to}")

        return v


class WorkflowInstance(BaseModel):
    """Instance of a running workflow"""

    instance_id: str
    workflow_id: str
    status: str  # PENDING, RUNNING, COMPLETED, FAILED, PAUSED
    current_step: Optional[str] = None
    step_results: Dict[str, Any] = Field(default_factory=dict)
    inputs: Dict[str, Any] = Field(default_factory=dict)
    outputs: Dict[str, Any] = Field(default_factory=dict)
    errors: List[str] = Field(default_factory=list)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    execution_time: Optional[timedelta] = None
    created_at: datetime = Field(default_factory=datetime.now)


class WorkflowManager:
    """
    Manages trading workflows and their execution
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Workflow registry
        self.workflow_definitions: Dict[str, WorkflowDefinition] = {}
        self.workflow_instances: Dict[str, WorkflowInstance] = {}

        # Execution engine
        self.execution_graphs: Dict[str, nx.DiGraph] = {}

        # Performance monitoring
        self.metrics = {
            "total_workflows": 0,
            "active_workflows": 0,
            "completed_workflows": 0,
            "failed_workflows": 0,
            "avg_execution_time": timedelta(0),
            "step_success_rate": {},
        }

        # Workflow templates
        self._register_default_workflows()

    def register_workflow(self, definition: WorkflowDefinition):
        """Register a workflow definition"""
        self.workflow_definitions[definition.workflow_id] = definition

        # Create execution graph
        graph = nx.DiGraph()

        # Add steps as nodes
        for step in definition.steps:
            graph.add_node(step.step_id, step=step)

        # Add dependencies as edges
        for dep_from, dep_to in definition.dependencies:
            graph.add_edge(dep_to, dep_from)  # Reverse for execution order

        self.execution_graphs[definition.workflow_id] = graph

    async def execute_workflow(
        self, workflow_id: str, inputs: Dict[str, Any], agents: Dict[str, Any]
    ) -> WorkflowInstance:
        """
        Execute a workflow
        """
        if workflow_id not in self.workflow_definitions:
            raise ValueError(f"Workflow {workflow_id} not found")

        # Create workflow instance
        instance = WorkflowInstance(
            instance_id=f"{workflow_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            workflow_id=workflow_id,
            status="RUNNING",
            inputs=inputs,
            started_at=datetime.now(),
        )

        self.workflow_instances[instance.instance_id] = instance
        self.metrics["total_workflows"] += 1
        self.metrics["active_workflows"] += 1

        try:
            # Get workflow definition
            definition = self.workflow_definitions[workflow_id]
            graph = self.execution_graphs[workflow_id]

            # Execute steps in topological order
            execution_order = list(nx.topological_sort(graph))

            for step_id in execution_order:
                instance.current_step = step_id

                step_result = await self._execute_workflow_step(
                    step_id, definition, instance, agents
                )

                instance.step_results[step_id] = step_result

                # Check for step failure
                if not step_result.get("success", False):
                    instance.status = "FAILED"
                    instance.errors.append(
                        f"Step {step_id} failed: {step_result.get('error')}"
                    )
                    break

            # If all steps completed successfully
            if instance.status != "FAILED":
                instance.status = "COMPLETED"
                instance.outputs = self._collect_workflow_outputs(
                    definition, instance.step_results
                )
                self.metrics["completed_workflows"] += 1

        except Exception as e:
            instance.status = "FAILED"
            instance.errors.append(str(e))
            self.metrics["failed_workflows"] += 1

        finally:
            instance.completed_at = datetime.now()
            if instance.started_at:
                instance.execution_time = instance.completed_at - instance.started_at

            self.metrics["active_workflows"] -= 1

            # Update average execution time
            if instance.execution_time:
                current_avg = self.metrics["avg_execution_time"]
                total = self.metrics["total_workflows"]
                self.metrics["avg_execution_time"] = (
                    current_avg * (total - 1) + instance.execution_time
                ) / total

        return instance

    async def execute_workflow_with_retry(
        self,
        workflow_id: str,
        inputs: Dict[str, Any],
        agents: Dict[str, Any],
        max_retries: int = 3,
    ) -> WorkflowInstance:
        """
        Execute workflow with retry logic
        """
        for attempt in range(max_retries):
            try:
                instance = await self.execute_workflow(workflow_id, inputs, agents)

                if instance.status == "COMPLETED":
                    return instance

                if attempt < max_retries - 1:
                    # Wait before retry
                    await asyncio.sleep(2**attempt)  # Exponential backoff

            except Exception as e:
                if attempt == max_retries - 1:
                    # Create failed instance
                    instance = WorkflowInstance(
                        instance_id=f"{workflow_id}_failed_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                        workflow_id=workflow_id,
                        status="FAILED",
                        errors=[f"All {max_retries} attempts failed: {str(e)}"],
                        created_at=datetime.now(),
                    )
                    self.workflow_instances[instance.instance_id] = instance
                    return instance

        # Should not reach here
        raise RuntimeError("Workflow execution failed after retries")

    async def execute_parallel_workflows(
        self, workflow_specs: List[Dict[str, Any]], agents: Dict[str, Any]
    ) -> Dict[str, WorkflowInstance]:
        """
        Execute multiple workflows in parallel
        """
        tasks = []
        instance_map = {}

        for spec in workflow_specs:
            workflow_id = spec["workflow_id"]
            inputs = spec.get("inputs", {})

            task = asyncio.create_task(
                self.execute_workflow(workflow_id, inputs, agents)
            )
            tasks.append(task)

        # Wait for all tasks
        instances = await asyncio.gather(*tasks, return_exceptions=True)

        results = {}
        for i, instance in enumerate(instances):
            spec = workflow_specs[i]
            workflow_id = spec["workflow_id"]

            if isinstance(instance, Exception):
                # Create failed instance
                failed_instance = WorkflowInstance(
                    instance_id=f"{workflow_id}_failed_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    workflow_id=workflow_id,
                    status="FAILED",
                    errors=[str(instance)],
                    created_at=datetime.now(),
                )
                self.workflow_instances[failed_instance.instance_id] = failed_instance
                results[workflow_id] = failed_instance
            else:
                results[workflow_id] = instance

        return results

    async def pause_workflow(self, instance_id: str) -> bool:
        """Pause a running workflow"""
        if instance_id not in self.workflow_instances:
            return False

        instance = self.workflow_instances[instance_id]

        if instance.status == "RUNNING":
            instance.status = "PAUSED"
            return True

        return False

    async def resume_workflow(self, instance_id: str) -> bool:
        """Resume a paused workflow"""
        if instance_id not in self.workflow_instances:
            return False

        instance = self.workflow_instances[instance_id]

        if instance.status == "PAUSED":
            instance.status = "RUNNING"
            return True

        return False

    async def cancel_workflow(self, instance_id: str) -> bool:
        """Cancel a running workflow"""
        if instance_id not in self.workflow_instances:
            return False

        instance = self.workflow_instances[instance_id]

        if instance.status in ["RUNNING", "PAUSED"]:
            instance.status = "FAILED"
            instance.errors.append("Workflow cancelled by user")
            instance.completed_at = datetime.now()

            if instance.started_at:
                instance.execution_time = instance.completed_at - instance.started_at

            return True

        return False

    async def _execute_workflow_step(
        self,
        step_id: str,
        definition: WorkflowDefinition,
        instance: WorkflowInstance,
        agents: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute a single workflow step"""
        start_time = datetime.now()

        try:
            # Find the step
            step = next(s for s in definition.steps if s.step_id == step_id)

            # Prepare inputs
            step_inputs = self._prepare_step_inputs(step, instance)

            # Find suitable agent
            agent = self._find_agent_for_step(step, agents)

            if not agent:
                raise ValueError(f"No suitable agent found for step {step_id}")

            # Execute step with retry
            for attempt in range(step.retry_count + 1):
                try:
                    step_result = await self._execute_with_agent(
                        agent, step, step_inputs
                    )

                    # Update step success rate
                    self._update_step_metrics(step_id, True)

                    execution_time = datetime.now() - start_time

                    return {
                        "step_id": step_id,
                        "success": True,
                        "result": step_result,
                        "attempt": attempt + 1,
                        "execution_time": execution_time,
                        "timestamp": start_time.isoformat(),
                    }

                except Exception as e:
                    if attempt == step.retry_count:
                        # Last attempt failed
                        self._update_step_metrics(step_id, False)
                        raise e

                    # Wait before retry
                    await asyncio.sleep(step.retry_delay.total_seconds())

            # Should not reach here
            raise RuntimeError("Step execution failed after retries")

        except Exception as e:
            execution_time = datetime.now() - start_time

            return {
                "step_id": step_id,
                "success": False,
                "error": str(e),
                "execution_time": execution_time,
                "timestamp": start_time.isoformat(),
            }

    async def _execute_with_agent(
        self, agent: Any, step: WorkflowStep, inputs: Dict[str, Any]
    ) -> Any:
        """Execute a step with a specific agent"""

        # Map step type to agent method
        step_type = step.agent_type

        if step_type == "market_analyst":
            if hasattr(agent, "analyze_market_conditions"):
                return await agent.analyze_market_conditions(
                    inputs.get("symbol"), inputs.get("market_data")
                )

        elif step_type == "risk_assessor":
            if hasattr(agent, "assess_trade_risk"):
                return await agent.assess_trade_risk(
                    inputs.get("trade_signal"),
                    inputs.get("portfolio"),
                    inputs.get("market_data"),
                )

        elif step_type == "compliance_agent":
            if hasattr(agent, "check_trade_compliance"):
                return await agent.check_trade_compliance(
                    inputs.get("trade_signal"), inputs.get("portfolio")
                )

        elif step_type == "portfolio_agent":
            if hasattr(agent, "optimize_allocation"):
                return await agent.optimize_allocation(
                    inputs.get("portfolio"),
                    inputs.get("market_data"),
                    inputs.get("constraints", {}),
                )

        elif step_type == "execution_agent":
            if hasattr(agent, "execute_order"):
                return await agent.execute_order(
                    inputs.get("order"),
                    inputs.get("market_data"),
                    inputs.get("parameters"),
                )

        elif step_type == "supervisor_agent":
            if hasattr(agent, "evaluate_trade_signal"):
                return await agent.evaluate_trade_signal(
                    inputs.get("trade_signal"),
                    inputs.get("market_data"),
                    inputs.get("portfolio"),
                )

        raise ValueError(f"No execution method found for agent type {step_type}")

    def _prepare_step_inputs(
        self, step: WorkflowStep, instance: WorkflowInstance
    ) -> Dict[str, Any]:
        """Prepare inputs for a workflow step"""
        inputs = {}

        for input_key, input_source in step.inputs.items():
            if input_source.startswith("inputs."):
                # From workflow inputs
                source_key = input_source[7:]  # Remove "inputs."
                inputs[input_key] = instance.inputs.get(source_key)

            elif input_source.startswith("results."):
                # From previous step results
                source_parts = input_source[8:].split(".")  # Remove "results."
                step_id = source_parts[0]
                result_key = source_parts[1] if len(source_parts) > 1 else None

                if step_id in instance.step_results:
                    step_result = instance.step_results[step_id]
                    if result_key:
                        inputs[input_key] = step_result.get("result", {}).get(
                            result_key
                        )
                    else:
                        inputs[input_key] = step_result.get("result")

        return inputs

    def _find_agent_for_step(
        self, step: WorkflowStep, agents: Dict[str, Any]
    ) -> Optional[Any]:
        """Find a suitable agent for a step"""
        for agent_id, agent in agents.items():
            # Check agent type
            if hasattr(agent, "agent_type"):
                if agent.agent_type == step.agent_type:
                    return agent

        return None

    def _collect_workflow_outputs(
        self, definition: WorkflowDefinition, step_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Collect outputs from all workflow steps"""
        outputs = {}

        for step in definition.steps:
            if step.step_id in step_results:
                step_result = step_results[step.step_id]
                if step_result.get("success", False):
                    # Add all outputs from this step
                    for output in step.outputs:
                        if output in step_result.get("result", {}):
                            outputs[output] = step_result["result"][output]

        return outputs

    def _update_step_metrics(self, step_id: str, success: bool):
        """Update step success rate metrics"""
        if step_id not in self.metrics["step_success_rate"]:
            self.metrics["step_success_rate"][step_id] = {
                "total": 0,
                "successful": 0,
                "rate": 0.0,
            }

        metrics = self.metrics["step_success_rate"][step_id]
        metrics["total"] += 1

        if success:
            metrics["successful"] += 1

        metrics["rate"] = metrics["successful"] / metrics["total"]

    def _register_default_workflows(self):
        """Register default trading workflows"""

        # Trade Execution Workflow
        trade_execution = WorkflowDefinition(
            workflow_id="trade_execution",
            name="Trade Execution Workflow",
            description="Complete workflow for executing a trade",
            type=WorkflowType.TRADE_EXECUTION,
            steps=[
                WorkflowStep(
                    step_id="analyze_market",
                    name="Market Analysis",
                    description="Analyze current market conditions",
                    agent_type="market_analyst",
                    inputs={
                        "symbol": "inputs.symbol",
                        "market_data": "inputs.market_data",
                    },
                    outputs=["market_conditions", "trading_signal"],
                ),
                WorkflowStep(
                    step_id="assess_risk",
                    name="Risk Assessment",
                    description="Assess risk of the trade",
                    agent_type="risk_assessor",
                    inputs={
                        "trade_signal": "results.analyze_market.trading_signal",
                        "portfolio": "inputs.portfolio",
                        "market_data": "inputs.market_data",
                    },
                    outputs=["risk_score", "position_limits"],
                ),
                WorkflowStep(
                    step_id="check_compliance",
                    name="Compliance Check",
                    description="Check trade compliance",
                    agent_type="compliance_agent",
                    inputs={
                        "trade_signal": "results.analyze_market.trading_signal",
                        "portfolio": "inputs.portfolio",
                    },
                    outputs=["compliance_report", "approved"],
                ),
                WorkflowStep(
                    step_id="execute_trade",
                    name="Trade Execution",
                    description="Execute the trade",
                    agent_type="execution_agent",
                    inputs={
                        "order": "results.check_compliance.approved_order",
                        "market_data": "inputs.market_data",
                        "parameters": "inputs.execution_parameters",
                    },
                    outputs=["execution_result", "trade_confirmation"],
                ),
                WorkflowStep(
                    step_id="supervise_execution",
                    name="Execution Supervision",
                    description="Supervise trade execution",
                    agent_type="supervisor_agent",
                    inputs={
                        "trade_signal": "results.analyze_market.trading_signal",
                        "execution_result": "results.execute_trade.execution_result",
                        "portfolio": "inputs.portfolio",
                    },
                    outputs=["supervision_report", "adjustments"],
                ),
            ],
            dependencies=[
                ("assess_risk", "analyze_market"),
                ("check_compliance", "analyze_market"),
                ("execute_trade", "check_compliance"),
                ("supervise_execution", "execute_trade"),
            ],
            entry_points=["analyze_market"],
            exit_points=["supervise_execution"],
        )

        self.register_workflow(trade_execution)

        # Portfolio Rebalancing Workflow
        portfolio_rebalancing = WorkflowDefinition(
            workflow_id="portfolio_rebalancing",
            name="Portfolio Rebalancing Workflow",
            description="Workflow for portfolio rebalancing",
            type=WorkflowType.PORTFOLIO_REBALANCING,
            steps=[
                WorkflowStep(
                    step_id="analyze_portfolio",
                    name="Portfolio Analysis",
                    description="Analyze current portfolio",
                    agent_type="portfolio_agent",
                    inputs={
                        "portfolio": "inputs.portfolio",
                        "market_data": "inputs.market_data",
                    },
                    outputs=["portfolio_analysis", "rebalancing_needed"],
                ),
                WorkflowStep(
                    step_id="optimize_allocation",
                    name="Allocation Optimization",
                    description="Optimize portfolio allocation",
                    agent_type="portfolio_agent",
                    inputs={
                        "portfolio": "inputs.portfolio",
                        "market_data": "inputs.market_data",
                        "constraints": "inputs.constraints",
                    },
                    outputs=["optimization_result", "rebalancing_plan"],
                ),
                WorkflowStep(
                    step_id="check_rebalancing_compliance",
                    name="Rebalancing Compliance",
                    description="Check compliance of rebalancing plan",
                    agent_type="compliance_agent",
                    inputs={
                        "rebalancing_plan": "results.optimize_allocation.rebalancing_plan",
                        "portfolio": "inputs.portfolio",
                    },
                    outputs=["compliance_check", "approved_plan"],
                ),
                WorkflowStep(
                    step_id="execute_rebalancing",
                    name="Rebalancing Execution",
                    description="Execute rebalancing trades",
                    agent_type="execution_agent",
                    inputs={
                        "rebalancing_plan": "results.check_rebalancing_compliance.approved_plan",
                        "market_data": "inputs.market_data",
                    },
                    outputs=["execution_results", "updated_portfolio"],
                ),
            ],
            dependencies=[
                ("optimize_allocation", "analyze_portfolio"),
                ("check_rebalancing_compliance", "optimize_allocation"),
                ("execute_rebalancing", "check_rebalancing_compliance"),
            ],
            entry_points=["analyze_portfolio"],
            exit_points=["execute_rebalancing"],
        )

        self.register_workflow(portfolio_rebalancing)

    def get_workflow_manager_state(self) -> Dict[str, Any]:
        """Get current workflow manager state"""
        return {
            "registered_workflows": list(self.workflow_definitions.keys()),
            "active_instances": len(
                [
                    i
                    for i in self.workflow_instances.values()
                    if i.status in ["RUNNING", "PAUSED"]
                ]
            ),
            "total_instances": len(self.workflow_instances),
            "metrics": {
                **self.metrics,
                "avg_execution_time_seconds": self.metrics[
                    "avg_execution_time"
                ].total_seconds(),
                "step_success_rates": {
                    step_id: metrics["rate"]
                    for step_id, metrics in self.metrics["step_success_rate"].items()
                },
            },
            "timestamp": datetime.now().isoformat(),
        }
