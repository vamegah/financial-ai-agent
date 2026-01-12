"""
Parallel workflow execution for TRACE system.
Enables concurrent agent execution with synchronization points.
"""

from typing import Dict, Any, List, Optional, Set, Callable
from datetime import datetime
import asyncio
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import logging
from dataclasses import dataclass
from enum import Enum
import json

from src.agents.base_agent import BaseAgent
from src.models.validation_models import ValidationGate
from src.workflows.validation_gates import ValidationManager

logger = logging.getLogger(__name__)


class ExecutionMode(Enum):
    THREAD = "thread"
    PROCESS = "process"
    ASYNC = "async"


@dataclass
class ParallelTask:
    """Task for parallel execution"""

    name: str
    agent: BaseAgent
    input_data: Dict[str, Any]
    dependencies: Set[str]
    validation_gates: List[ValidationGate]
    timeout: int = 30

    def __post_init__(self):
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.execution_time: Optional[float] = None
        self.completed: bool = False


class ParallelWorkflow:
    """Manages parallel execution of multiple agents"""

    def __init__(
        self,
        max_workers: int = 4,
        execution_mode: ExecutionMode = ExecutionMode.ASYNC,
        enable_validation: bool = True,
    ):
        self.max_workers = max_workers
        self.execution_mode = execution_mode
        self.enable_validation = enable_validation

        self.tasks: Dict[str, ParallelTask] = {}
        self.dependency_graph: Dict[str, Set[str]] = {}
        self.validation_manager = ValidationManager()

        # Initialize executors based on mode
        if execution_mode == ExecutionMode.THREAD:
            self.executor = ThreadPoolExecutor(max_workers=max_workers)
        elif execution_mode == ExecutionMode.PROCESS:
            self.executor = ProcessPoolExecutor(max_workers=max_workers)
        else:
            self.executor = None

    def add_task(
        self,
        name: str,
        agent: BaseAgent,
        input_data: Dict[str, Any],
        dependencies: Optional[List[str]] = None,
        validation_gates: Optional[List[ValidationGate]] = None,
        timeout: int = 30,
    ) -> "ParallelWorkflow":
        """Add a task to the parallel workflow"""

        if name in self.tasks:
            raise ValueError(f"Task {name} already exists")

        dependencies_set = set(dependencies or [])

        # Check dependency existence
        for dep in dependencies_set:
            if dep not in self.tasks:
                raise ValueError(f"Dependency {dep} not found")

        task = ParallelTask(
            name=name,
            agent=agent,
            input_data=input_data,
            dependencies=dependencies_set,
            validation_gates=validation_gates or [],
            timeout=timeout,
        )

        self.tasks[name] = task
        self.dependency_graph[name] = dependencies_set

        return self

    def get_ready_tasks(self, completed: Set[str]) -> List[ParallelTask]:
        """Get tasks whose dependencies are satisfied"""
        ready = []

        for name, task in self.tasks.items():
            if (
                not task.completed
                and name not in completed
                and task.dependencies.issubset(completed)
            ):
                ready.append(task)

        return ready

    async def execute(self) -> Dict[str, Any]:
        """Execute tasks in parallel respecting dependencies"""
        logger.info(f"Starting parallel workflow with {len(self.tasks)} tasks")

        start_time = datetime.utcnow()
        completed: Set[str] = set()
        results: Dict[str, Dict[str, Any]] = {}

        try:
            while len(completed) < len(self.tasks):
                ready_tasks = self.get_ready_tasks(completed)

                if not ready_tasks:
                    # Check for deadlock
                    if not self._check_for_deadlock(completed):
                        break
                    else:
                        raise RuntimeError("Deadlock detected in workflow")

                # Execute ready tasks in parallel
                task_results = await self._execute_tasks_parallel(ready_tasks)

                # Process results
                for task_name, result in task_results.items():
                    task = self.tasks[task_name]

                    if result["status"] == "success":
                        task.completed = True
                        task.result = result["output"]
                        task.execution_time = result["execution_time"]
                        completed.add(task_name)

                        # Store result
                        results[task_name] = result

                        logger.info(f"Task {task_name} completed successfully")
                    else:
                        task.error = result["error"]
                        task.completed = True  # Mark as completed with error
                        completed.add(task_name)

                        results[task_name] = result

                        logger.error(f"Task {task_name} failed: {result['error']}")

                # Small delay to prevent busy waiting
                await asyncio.sleep(0.1)

            # Compile final results
            return self._compile_results(results, start_time)

        except Exception as e:
            logger.error(f"Parallel workflow execution failed: {str(e)}")
            return self._handle_workflow_error(e, results, start_time)

    async def _execute_tasks_parallel(
        self, tasks: List[ParallelTask]
    ) -> Dict[str, Dict[str, Any]]:
        """Execute multiple tasks in parallel"""

        if self.execution_mode == ExecutionMode.ASYNC:
            # Use asyncio.gather for async execution
            coroutines = [self._execute_task_async(task) for task in tasks]
            task_results = await asyncio.gather(*coroutines, return_exceptions=True)
        else:
            # Use executor for thread/process pool
            loop = asyncio.get_event_loop()
            futures = []

            for task in tasks:
                if self.execution_mode == ExecutionMode.THREAD:
                    future = loop.run_in_executor(
                        self.executor, self._execute_task_thread, task
                    )
                else:  # PROCESS mode
                    # Note: Agents must be serializable for process mode
                    future = loop.run_in_executor(
                        self.executor, self._execute_task_process, task
                    )
                futures.append(future)

            task_results = await asyncio.gather(*futures, return_exceptions=True)

        # Map results back to task names
        results = {}
        for task, result in zip(tasks, task_results):
            if isinstance(result, Exception):
                results[task.name] = {
                    "status": "error",
                    "error": str(result),
                    "error_type": type(result).__name__,
                }
            else:
                results[task.name] = result

        return results

    async def _execute_task_async(self, task: ParallelTask) -> Dict[str, Any]:
        """Execute task using async agent execution"""
        try:
            start_time = datetime.utcnow()

            # Execute agent
            agent_result = await task.agent.execute_async(task.input_data)
            output_data = agent_result.dict()

            # Apply validation
            if self.enable_validation and task.validation_gates:
                for gate in task.validation_gates:
                    validation_result = self.validation_manager.validate(
                        gate.gate_id, output_data
                    )

                    if not validation_result.is_valid and gate.is_blocking:
                        raise ValueError(
                            f"Validation failed for gate {gate.gate_id}: "
                            f"{validation_result.errors}"
                        )

            execution_time = (datetime.utcnow() - start_time).total_seconds()

            return {
                "status": "success",
                "output": output_data,
                "execution_time": execution_time,
                "metadata": {
                    "agent": task.agent.name,
                    "timestamp": datetime.utcnow().isoformat(),
                },
            }

        except asyncio.TimeoutError:
            return {
                "status": "error",
                "error": f"Task {task.name} timed out after {task.timeout}s",
                "error_type": "timeout",
            }
        except Exception as e:
            return {"status": "error", "error": str(e), "error_type": type(e).__name__}

    def _execute_task_thread(self, task: ParallelTask) -> Dict[str, Any]:
        """Execute task in thread pool"""
        try:
            start_time = datetime.utcnow()

            # Execute agent (blocking call)
            agent_result = task.agent.execute(task.input_data)
            output_data = agent_result.dict()

            # Apply validation
            if self.enable_validation and task.validation_gates:
                for gate in task.validation_gates:
                    validation_result = self.validation_manager.validate(
                        gate.gate_id, output_data
                    )

                    if not validation_result.is_valid and gate.is_blocking:
                        raise ValueError(
                            f"Validation failed for gate {gate.gate_id}: "
                            f"{validation_result.errors}"
                        )

            execution_time = (datetime.utcnow() - start_time).total_seconds()

            return {
                "status": "success",
                "output": output_data,
                "execution_time": execution_time,
                "metadata": {
                    "agent": task.agent.name,
                    "timestamp": datetime.utcnow().isoformat(),
                },
            }

        except Exception as e:
            return {"status": "error", "error": str(e), "error_type": type(e).__name__}

    def _execute_task_process(self, task: ParallelTask) -> Dict[str, Any]:
        """Execute task in process pool"""
        # Note: This requires agents to be pickleable
        # In practice, you might need to reinitialize agents in the subprocess
        return self._execute_task_thread(task)  # Simplified for now

    def _check_for_deadlock(self, completed: Set[str]) -> bool:
        """Check if there's a deadlock in the workflow"""
        remaining = set(self.tasks.keys()) - completed

        for task_name in remaining:
            task = self.tasks[task_name]
            if not task.dependencies.issubset(completed):
                return True  # There are tasks that could still run

        return False  # No tasks can run, but not all are completed

    def _compile_results(
        self, results: Dict[str, Dict[str, Any]], start_time: datetime
    ) -> Dict[str, Any]:
        """Compile parallel execution results"""

        successful_tasks = [
            name for name, result in results.items() if result["status"] == "success"
        ]

        failed_tasks = [
            name for name, result in results.items() if result["status"] == "error"
        ]

        execution_times = [
            result.get("execution_time", 0)
            for name, result in results.items()
            if result["status"] == "success"
        ]

        total_execution_time = sum(execution_times) if execution_times else 0
        workflow_duration = (datetime.utcnow() - start_time).total_seconds()

        # Calculate parallelism efficiency
        parallelism_efficiency = (
            total_execution_time / (workflow_duration * len(successful_tasks))
            if successful_tasks and workflow_duration > 0
            else 0
        )

        return {
            "workflow_status": "completed" if not failed_tasks else "partial",
            "successful_tasks": successful_tasks,
            "failed_tasks": failed_tasks,
            "task_results": results,
            "execution_metrics": {
                "total_tasks": len(self.tasks),
                "successful": len(successful_tasks),
                "failed": len(failed_tasks),
                "total_execution_time": total_execution_time,
                "workflow_duration": workflow_duration,
                "parallelism_efficiency": parallelism_efficiency,
                "avg_task_time": (
                    sum(execution_times) / len(execution_times)
                    if execution_times
                    else 0
                ),
                "max_task_time": max(execution_times) if execution_times else 0,
                "min_task_time": min(execution_times) if execution_times else 0,
            },
            "dependency_graph": {
                name: list(task.dependencies) for name, task in self.tasks.items()
            },
            "timestamp": datetime.utcnow().isoformat(),
        }

    def _handle_workflow_error(
        self,
        error: Exception,
        partial_results: Dict[str, Dict[str, Any]],
        start_time: datetime,
    ) -> Dict[str, Any]:
        """Handle workflow-level errors"""

        return {
            "workflow_status": "error",
            "error": str(error),
            "error_type": type(error).__name__,
            "partial_results": partial_results,
            "execution_metrics": {
                "workflow_duration": (datetime.utcnow() - start_time).total_seconds(),
                "completed_tasks": len(partial_results),
            },
            "timestamp": datetime.utcnow().isoformat(),
        }

    def clear(self):
        """Clear all tasks and results"""
        self.tasks.clear()
        self.dependency_graph.clear()
        logger.info("Parallel workflow cleared")

    def visualize_dependencies(self) -> str:
        """Generate DOT format string for dependency visualization"""
        dot_lines = ["digraph G {", "  rankdir=LR;", "  node [shape=box];"]

        for task_name, deps in self.dependency_graph.items():
            for dep in deps:
                dot_lines.append(f'  "{dep}" -> "{task_name}";')

        dot_lines.append("}")
        return "\n".join(dot_lines)


class FinancialParallelWorkflow:
    """Pre-configured parallel workflow for financial analysis"""

    @staticmethod
    def create_trace_workflow(
        fraud_agent: BaseAgent,
        sanctions_agent: BaseAgent,
        compliance_agent: BaseAgent,
        aml_agent: Optional[BaseAgent] = None,
        pep_agent: Optional[BaseAgent] = None,
        max_workers: int = 4,
    ) -> ParallelWorkflow:
        """Create TRACE parallel workflow"""

        workflow = ParallelWorkflow(
            max_workers=max_workers,
            execution_mode=ExecutionMode.ASYNC,
            enable_validation=True,
        )

        # Common validation gates
        score_validation = ValidationGate(
            gate_id="score_validation",
            stage="risk_analysis",
            required_models=["RiskAssessment"],
            validation_rules=[
                {"field": "overall_risk_score", "type": "range", "min": 0, "max": 1}
            ],
        )

        clearance_validation = ValidationGate(
            gate_id="clearance_validation",
            stage="sanctions_check",
            required_models=["SanctionsCheck"],
            validation_rules=[{"field": "is_cleared", "type": "exists"}],
        )

        # Example tasks (input_data would be populated during execution)
        workflow.add_task(
            name="fraud_analysis",
            agent=fraud_agent,
            input_data={},  # To be populated
            dependencies=set(),
            validation_gates=[score_validation],
            timeout=30,
        )

        workflow.add_task(
            name="sanctions_check",
            agent=sanctions_agent,
            input_data={},
            dependencies=set(),
            validation_gates=[clearance_validation],
            timeout=30,
        )

        workflow.add_task(
            name="compliance_audit",
            agent=compliance_agent,
            input_data={},
            dependencies=set(),
            validation_gates=[],
            timeout=30,
        )

        if aml_agent:
            workflow.add_task(
                name="aml_screening",
                agent=aml_agent,
                input_data={},
                dependencies={"sanctions_check"},  # Depends on sanctions check
                validation_gates=[],
                timeout=30,
            )

        if pep_agent:
            workflow.add_task(
                name="pep_verification",
                agent=pep_agent,
                input_data={},
                dependencies=set(),
                validation_gates=[],
                timeout=30,
            )

        return workflow

    @staticmethod
    def execute_with_transaction(
        workflow: ParallelWorkflow,
        transaction_data: Dict[str, Any],
        enrichment_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute workflow with transaction data"""

        # Prepare task inputs
        for task_name, task in workflow.tasks.items():
            # Combine transaction and enrichment data
            task_input = transaction_data.copy()
            if enrichment_data:
                task_input.update(enrichment_data)

            # Add task-specific context
            task_input.update(
                {
                    "task_name": task_name,
                    "analysis_type": task.agent.name.lower().replace(" ", "_"),
                }
            )

            task.input_data = task_input

        # Execute workflow
        return asyncio.run(workflow.execute())
