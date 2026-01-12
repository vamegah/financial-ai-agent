"""
Sequential prompt chaining workflow for TRACE system.
Implements agentic reasoning through validated sequential execution.
"""

from typing import Dict, Any, List, Optional, Type
from datetime import datetime
import asyncio
import json
import logging
from pydantic import BaseModel, ValidationError

from src.models.transaction_models import Transaction, EnrichedTransaction
from src.models.validation_models import ValidationGate, ValidationResult
from src.agents.base_agent import BaseAgent
from src.workflows.validation_gates import ValidationManager

logger = logging.getLogger(__name__)


class ChainNode:
    """Node in the sequential chain"""

    def __init__(
        self,
        name: str,
        agent: BaseAgent,
        input_model: Type[BaseModel],
        output_model: Type[BaseModel],
        validation_gates: Optional[List[ValidationGate]] = None,
        depends_on: Optional[List[str]] = None,
    ):
        self.name = name
        self.agent = agent
        self.input_model = input_model
        self.output_model = output_model
        self.validation_gates = validation_gates or []
        self.depends_on = depends_on or []
        self.validation_manager = ValidationManager()

    async def execute(
        self, input_data: Dict[str, Any], context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute this node in the chain"""
        logger.info(f"Executing chain node: {self.name}")

        try:
            # Validate input
            input_model = self.input_model(**input_data)

            # Execute agent
            start_time = datetime.utcnow()
            agent_result = await self.agent.execute_async(input_model)

            # Validate output
            output_data = agent_result.model_dump()

            # Apply validation gates
            for gate in self.validation_gates:
                validation_result = self.validation_manager.validate(
                    gate.gate_id, output_data
                )

                if not validation_result.is_valid and gate.is_blocking:
                    raise ValueError(
                        f"Validation failed for gate {gate.gate_id}: "
                        f"{validation_result.errors}"
                    )
                elif not validation_result.is_valid:
                    logger.warning(
                        f"Non-blocking validation warnings for {gate.gate_id}: "
                        f"{validation_result.warnings}"
                    )

            execution_time = (datetime.utcnow() - start_time).total_seconds()

            return {
                "node_name": self.name,
                "status": "success",
                "output": output_data,
                "execution_time": execution_time,
                "metadata": {
                    "agent": self.agent.name,
                    "timestamp": datetime.utcnow().isoformat(),
                    "validation_gates_passed": len(self.validation_gates),
                },
            }

        except ValidationError as e:
            logger.error(f"Model validation failed for node {self.name}: {str(e)}")
            return {
                "node_name": self.name,
                "status": "error",
                "error": f"Model validation failed: {str(e)}",
                "error_type": "validation_error",
            }
        except Exception as e:
            logger.error(f"Execution failed for node {self.name}: {str(e)}")
            return {
                "node_name": self.name,
                "status": "error",
                "error": str(e),
                "error_type": "execution_error",
            }


class ChainingWorkflow:
    """Orchestrates sequential prompt chaining with validation"""

    def __init__(self, chain_config: Optional[Dict[str, Any]] = None):
        self.chain_config = chain_config or {}
        self.nodes: Dict[str, ChainNode] = {}
        self.execution_history: List[Dict[str, Any]] = []
        self.validation_manager = ValidationManager()

    def add_node(self, node: ChainNode) -> "ChainingWorkflow":
        """Add a node to the chain"""
        if node.name in self.nodes:
            raise ValueError(f"Node {node.name} already exists")

        # Check dependencies exist
        for dep in node.depends_on:
            if dep not in self.nodes:
                raise ValueError(f"Dependency {dep} not found for node {node.name}")

        self.nodes[node.name] = node
        return self

    def get_execution_order(self) -> List[str]:
        """Get topological order of nodes based on dependencies"""
        visited = set()
        order = []

        def dfs(node_name: str):
            if node_name in visited:
                return
            visited.add(node_name)

            for dep in self.nodes[node_name].depends_on:
                dfs(dep)

            order.append(node_name)

        # Start from nodes with no dependencies or all dependencies satisfied
        for node_name in self.nodes:
            if node_name not in visited:
                dfs(node_name)

        return order

    async def execute(self, initial_input: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the entire chain sequentially"""
        logger.info("Starting chaining workflow execution")

        execution_order = self.get_execution_order()
        logger.info(f"Execution order: {execution_order}")

        execution_context = {
            "workflow_start": datetime.utcnow().isoformat(),
            "initial_input": initial_input.copy(),
        }

        results = {}
        current_data = initial_input

        try:
            for node_name in execution_order:
                node = self.nodes[node_name]

                # Check if dependencies are satisfied
                for dep in node.depends_on:
                    if dep not in results or results[dep]["status"] != "success":
                        raise ValueError(
                            f"Dependency {dep} not satisfied for node {node_name}"
                        )

                # Prepare input data for node
                node_input = self._prepare_node_input(
                    node_name, node, current_data, results
                )

                # Execute node
                node_result = await node.execute(node_input, execution_context)

                # Store result
                results[node_name] = node_result

                # Update current data with node output if successful
                if node_result["status"] == "success":
                    current_data[node_name] = node_result["output"]

                # Record in history
                self.execution_history.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "node": node_name,
                        "result": node_result,
                    }
                )

                # Break on critical error
                if node_result["status"] == "error":
                    logger.error(f"Chain broken at node {node_name}")
                    break

            # Compile final results
            return self._compile_final_results(results, execution_context)

        except Exception as e:
            logger.error(f"Workflow execution failed: {str(e)}")
            return self._handle_workflow_error(e, results, execution_context)

    def _prepare_node_input(
        self,
        node_name: str,
        node: ChainNode,
        current_data: Dict[str, Any],
        results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Prepare input data for a node"""
        # Start with base data
        node_input = current_data.copy()

        # Add dependency outputs
        for dep in node.depends_on:
            if dep in results and results[dep]["status"] == "success":
                dep_output = results[dep]["output"]
                node_input.update(dep_output)

        return node_input

    def _compile_final_results(
        self, results: Dict[str, Any], context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Compile results from all nodes"""
        successful_nodes = [
            name for name, result in results.items() if result["status"] == "success"
        ]

        failed_nodes = [
            name for name, result in results.items() if result["status"] == "error"
        ]

        total_execution_time = sum(
            result.get("execution_time", 0)
            for result in results.values()
            if result["status"] == "success"
        )

        return {
            "workflow_status": "completed" if not failed_nodes else "partial",
            "successful_nodes": successful_nodes,
            "failed_nodes": failed_nodes,
            "node_results": results,
            "execution_summary": {
                "total_nodes": len(self.nodes),
                "successful": len(successful_nodes),
                "failed": len(failed_nodes),
                "total_execution_time": total_execution_time,
                "workflow_duration": (
                    datetime.utcnow()
                    - datetime.fromisoformat(context["workflow_start"])
                ).total_seconds(),
            },
            "execution_history": self.execution_history,
            "timestamp": datetime.utcnow().isoformat(),
        }

    def _handle_workflow_error(
        self, error: Exception, results: Dict[str, Any], context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Handle workflow-level errors"""
        return {
            "workflow_status": "error",
            "error": str(error),
            "error_type": type(error).__name__,
            "partial_results": results,
            "execution_context": context,
            "timestamp": datetime.utcnow().isoformat(),
        }

    def reset(self):
        """Reset workflow state"""
        self.execution_history = []
        logger.info("Workflow reset complete")

    def get_metrics(self) -> Dict[str, Any]:
        """Get workflow performance metrics"""
        if not self.execution_history:
            return {}

        successful_executions = [
            h for h in self.execution_history if h["result"]["status"] == "success"
        ]

        error_executions = [
            h for h in self.execution_history if h["result"]["status"] == "error"
        ]

        execution_times = [
            h["result"].get("execution_time", 0) for h in successful_executions
        ]

        return {
            "total_executions": len(self.execution_history),
            "success_rate": (
                len(successful_executions) / len(self.execution_history)
                if self.execution_history
                else 0
            ),
            "error_rate": (
                len(error_executions) / len(self.execution_history)
                if self.execution_history
                else 0
            ),
            "avg_execution_time": (
                sum(execution_times) / len(execution_times) if execution_times else 0
            ),
            "max_execution_time": max(execution_times) if execution_times else 0,
            "min_execution_time": min(execution_times) if execution_times else 0,
            "last_execution": (
                self.execution_history[-1]["timestamp"]
                if self.execution_history
                else None
            ),
        }


class FinancialChainingWorkflow:
    """Pre-configured financial workflow for TRACE"""

    @staticmethod
    def create_default_workflow(
        fraud_agent: BaseAgent,
        sanctions_agent: BaseAgent,
        compliance_agent: BaseAgent,
        risk_agent: BaseAgent,
    ) -> ChainingWorkflow:
        """Create default financial risk analysis workflow"""

        from src.models.transaction_models import Transaction, EnrichedTransaction
        from src.models.risk_models import RiskAssessment
        from src.models.compliance_models import ComplianceReport

        workflow = ChainingWorkflow()

        # Enrichment node (simulated)
        class EnrichmentNode(ChainNode):
            async def execute(self, input_data, context):
                # Simulated enrichment
                enriched = EnrichedTransaction(
                    **input_data,
                    sender_risk_score=0.3,
                    recipient_risk_score=0.4,
                    pep_status=False,
                )
                return {
                    "node_name": "enrichment",
                    "status": "success",
                    "output": enriched.model_dump(),
                    "execution_time": 0.1,
                }

        workflow.add_node(
            EnrichmentNode(
                name="enrichment",
                agent=None,  # No agent, direct execution
                input_model=Transaction,
                output_model=EnrichedTransaction,
            )
        )

        # Fraud detection node
        workflow.add_node(
            ChainNode(
                name="fraud_detection",
                agent=fraud_agent,
                input_model=EnrichedTransaction,
                output_model=RiskAssessment,
                depends_on=["enrichment"],
                validation_gates=[
                    ValidationGate(
                        gate_id="fraud_score_range",
                        stage="fraud_detection",
                        required_models=["RiskAssessment"],
                        validation_rules=[
                            {
                                "field": "overall_risk_score",
                                "type": "range",
                                "min": 0,
                                "max": 1,
                            }
                        ],
                    )
                ],
            )
        )

        # Sanctions screening node
        workflow.add_node(
            ChainNode(
                name="sanctions_screening",
                agent=sanctions_agent,
                input_model=EnrichedTransaction,
                output_model=dict,  # Simplified for this example
                depends_on=["enrichment"],
                validation_gates=[
                    ValidationGate(
                        gate_id="sanctions_clearance",
                        stage="sanctions_screening",
                        required_models=["SanctionsCheck"],
                        validation_rules=[{"field": "is_cleared", "type": "exists"}],
                    )
                ],
            )
        )

        # Compliance check node
        workflow.add_node(
            ChainNode(
                name="compliance_check",
                agent=compliance_agent,
                input_model=EnrichedTransaction,
                output_model=ComplianceReport,
                depends_on=["enrichment"],
                validation_gates=[
                    ValidationGate(
                        gate_id="compliance_status",
                        stage="compliance_check",
                        required_models=["ComplianceReport"],
                        validation_rules=[
                            {"field": "overall_status", "type": "exists"}
                        ],
                    )
                ],
            )
        )

        # Risk aggregation node
        workflow.add_node(
            ChainNode(
                name="risk_aggregation",
                agent=risk_agent,
                input_model=dict,  # Takes outputs from previous nodes
                output_model=RiskAssessment,
                depends_on=[
                    "fraud_detection",
                    "sanctions_screening",
                    "compliance_check",
                ],
                validation_gates=[
                    ValidationGate(
                        gate_id="final_decision",
                        stage="risk_aggregation",
                        required_models=["RiskAssessment"],
                        validation_rules=[
                            {
                                "field": "recommended_action",
                                "type": "in_list",
                                "values": ["approve", "review", "block", "escalate"],
                            }
                        ],
                    )
                ],
            )
        )

        return workflow
