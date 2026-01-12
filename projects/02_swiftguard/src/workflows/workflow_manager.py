"""
Workflow Manager for coordinating different workflow patterns
"""

from typing import Dict, List, Any, Optional
from enum import Enum
import asyncio
from datetime import datetime


class WorkflowType(Enum):
    """Types of workflow patterns"""

    PROMPT_CHAINING = "prompt_chaining"
    ROUTING = "routing"
    PARALLELIZATION = "parallelization"
    EVALUATOR_OPTIMIZER = "evaluator_optimizer"
    ORCHESTRATOR_WORKERS = "orchestrator_workers"


class WorkflowManager:
    """Manager for coordinating different workflow patterns"""

    def __init__(self):
        self.workflows = {
            WorkflowType.PROMPT_CHAINING: None,
            WorkflowType.ROUTING: None,
            WorkflowType.PARALLELIZATION: None,
            WorkflowType.EVALUATOR_OPTIMIZER: None,
            WorkflowType.ORCHESTRATOR_WORKERS: None,
        }
        self.initialize_workflows()

    def initialize_workflows(self):
        """Initialize all workflow instances"""
        from src.workflows.prompt_chaining import PromptChainingWorkflow
        from src.workflows.routing import RoutingWorkflow
        from src.workflows.parallelization import ParallelizationWorkflow
        from src.workflows.evaluator_optimizer import EvaluatorOptimizerWorkflow
        from src.workflows.orchestrator_workers import OrchestratorWorkersWorkflow

        self.workflows[WorkflowType.PROMPT_CHAINING] = PromptChainingWorkflow()
        self.workflows[WorkflowType.ROUTING] = RoutingWorkflow()
        self.workflows[WorkflowType.PARALLELIZATION] = ParallelizationWorkflow()
        self.workflows[WorkflowType.EVALUATOR_OPTIMIZER] = EvaluatorOptimizerWorkflow()
        self.workflows[
            WorkflowType.ORCHESTRATOR_WORKERS
        ] = OrchestratorWorkersWorkflow()

    async def execute_workflow(
        self, workflow_type: WorkflowType, input_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute specific workflow"""
        workflow = self.workflows.get(workflow_type)

        if not workflow:
            return {"success": False, "error": f"Workflow {workflow_type} not found"}

        start_time = datetime.now()

        try:
            if workflow_type == WorkflowType.PROMPT_CHAINING:
                result = await workflow.execute_chain(
                    input_data.get("swift_message", ""),
                    input_data.get("message_type", "103"),
                )
            elif workflow_type == WorkflowType.ROUTING:
                result = await workflow.route_message(
                    input_data.get("swift_message", {})
                )
            elif workflow_type == WorkflowType.PARALLELIZATION:
                result = await workflow.execute_parallel_analysis(
                    input_data.get("swift_message", {})
                )
            elif workflow_type == WorkflowType.EVALUATOR_OPTIMIZER:
                result = await workflow.optimize_swift_message(
                    input_data.get("swift_message", ""),
                    input_data.get("target_quality", 0.9),
                )
            elif workflow_type == WorkflowType.ORCHESTRATOR_WORKERS:
                result = await workflow.orchestrate_processing(
                    input_data.get("swift_messages", [])
                )
            else:
                return {
                    "success": False,
                    "error": f"Unsupported workflow type: {workflow_type}",
                }

            end_time = datetime.now()

            return {
                "success": True,
                "workflow_type": workflow_type.value,
                "execution_time": (end_time - start_time).total_seconds(),
                "result": result,
                "metadata": {
                    "start_time": start_time.isoformat(),
                    "end_time": end_time.isoformat(),
                    "input_size": len(str(input_data)),
                },
            }

        except Exception as e:
            return {
                "success": False,
                "error": f"Workflow execution failed: {str(e)}",
                "workflow_type": workflow_type.value,
            }

    async def execute_multi_workflow(
        self, swift_message: Dict[str, Any], workflow_sequence: List[WorkflowType]
    ) -> Dict[str, Any]:
        """Execute multiple workflows in sequence"""

        results = []
        current_data = {"swift_message": swift_message}

        for workflow_type in workflow_sequence:
            result = await self.execute_workflow(workflow_type, current_data)
            results.append({"workflow": workflow_type.value, "result": result})

            if not result.get("success", False):
                return {
                    "success": False,
                    "error": f"Workflow {workflow_type} failed",
                    "completed_workflows": results,
                    "failed_at": workflow_type.value,
                }

            # Update data for next workflow
            if result.get("result"):
                current_data.update(result["result"])

        return {
            "success": True,
            "workflow_sequence": [w.value for w in workflow_sequence],
            "results": results,
            "final_result": current_data,
        }

    async def benchmark_workflows(
        self, test_data: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Benchmark all workflows"""
        benchmark_results = {}

        for workflow_type in WorkflowType:
            execution_times = []
            success_rates = []

            for test_case in test_data:
                start_time = datetime.now()

                result = await self.execute_workflow(workflow_type, test_case)

                end_time = datetime.now()
                execution_time = (end_time - start_time).total_seconds()

                execution_times.append(execution_time)
                success_rates.append(1 if result.get("success", False) else 0)

            if execution_times:
                benchmark_results[workflow_type.value] = {
                    "average_execution_time": sum(execution_times)
                    / len(execution_times),
                    "min_execution_time": min(execution_times),
                    "max_execution_time": max(execution_times),
                    "success_rate": sum(success_rates) / len(success_rates),
                    "total_test_cases": len(test_data),
                }

        # Determine best workflow for different scenarios
        benchmark_results["recommendations"] = self._generate_recommendations(
            benchmark_results
        )

        return benchmark_results

    def _generate_recommendations(
        self, benchmark_results: Dict[str, Any]
    ) -> Dict[str, str]:
        """Generate workflow recommendations based on benchmark results"""
        recommendations = {}

        # Find fastest workflow
        fastest = min(
            [
                (k, v["average_execution_time"])
                for k, v in benchmark_results.items()
                if k != "recommendations"
            ],
            key=lambda x: x[1],
            default=(None, float("inf")),
        )
        if fastest[0]:
            recommendations["fastest_workflow"] = fastest[0]

        # Find most reliable workflow
        most_reliable = max(
            [
                (k, v["success_rate"])
                for k, v in benchmark_results.items()
                if k != "recommendations"
            ],
            key=lambda x: x[1],
            default=(None, 0),
        )
        if most_reliable[0]:
            recommendations["most_reliable_workflow"] = most_reliable[0]

        # Scenario-based recommendations
        recommendations["scenarios"] = {
            "single_message_processing": "prompt_chaining",
            "high_volume_processing": "parallelization",
            "complex_decision_making": "evaluator_optimizer",
            "batch_processing": "orchestrator_workers",
            "dynamic_routing": "routing",
        }

        return recommendations

    def get_workflow_capabilities(self) -> Dict[str, Any]:
        """Get capabilities of all workflows"""
        capabilities = {}

        for workflow_type in WorkflowType:
            workflow = self.workflows.get(workflow_type)
            if workflow:
                capabilities[workflow_type.value] = {
                    "description": self._get_workflow_description(workflow_type),
                    "best_for": self._get_workflow_use_cases(workflow_type),
                    "complexity": self._get_workflow_complexity(workflow_type),
                    "scalability": self._get_workflow_scalability(workflow_type),
                }

        return capabilities

    def _get_workflow_description(self, workflow_type: WorkflowType) -> str:
        """Get workflow description"""
        descriptions = {
            WorkflowType.PROMPT_CHAINING: "Sequential execution of dependent tasks",
            WorkflowType.ROUTING: "Intelligent routing to specialized processing paths",
            WorkflowType.PARALLELIZATION: "Concurrent execution of independent tasks",
            WorkflowType.EVALUATOR_OPTIMIZER: "Iterative improvement through evaluation and optimization",
            WorkflowType.ORCHESTRATOR_WORKERS: "Central coordination of specialized worker agents",
        }
        return descriptions.get(workflow_type, "Unknown workflow")

    def _get_workflow_use_cases(self, workflow_type: WorkflowType) -> List[str]:
        """Get workflow use cases"""
        use_cases = {
            WorkflowType.PROMPT_CHAINING: [
                "Step-by-step validation",
                "Sequential data enrichment",
                "Multi-stage decision making",
            ],
            WorkflowType.ROUTING: [
                "Dynamic message routing",
                "Risk-based processing",
                "Priority handling",
            ],
            WorkflowType.PARALLELIZATION: [
                "High-throughput processing",
                "Independent analysis tasks",
                "Performance-critical applications",
            ],
            WorkflowType.EVALUATOR_OPTIMIZER: [
                "Quality improvement",
                "Decision optimization",
                "Error correction",
            ],
            WorkflowType.ORCHESTRATOR_WORKERS: [
                "Batch processing",
                "Resource optimization",
                "Complex multi-agent coordination",
            ],
        }
        return use_cases.get(workflow_type, [])

    def _get_workflow_complexity(self, workflow_type: WorkflowType) -> str:
        """Get workflow complexity rating"""
        complexity = {
            WorkflowType.PROMPT_CHAINING: "LOW",
            WorkflowType.ROUTING: "MEDIUM",
            WorkflowType.PARALLELIZATION: "MEDIUM",
            WorkflowType.EVALUATOR_OPTIMIZER: "HIGH",
            WorkflowType.ORCHESTRATOR_WORKERS: "HIGH",
        }
        return complexity.get(workflow_type, "UNKNOWN")

    def _get_workflow_scalability(self, workflow_type: WorkflowType) -> str:
        """Get workflow scalability rating"""
        scalability = {
            WorkflowType.PROMPT_CHAINING: "LOW",
            WorkflowType.ROUTING: "MEDIUM",
            WorkflowType.PARALLELIZATION: "HIGH",
            WorkflowType.EVALUATOR_OPTIMIZER: "MEDIUM",
            WorkflowType.ORCHESTRATOR_WORKERS: "HIGH",
        }
        return scalability.get(workflow_type, "UNKNOWN")
