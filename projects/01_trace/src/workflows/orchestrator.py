from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import logging

from src.models.transaction_models import Transaction, EnrichedTransaction
from src.models.risk_models import RiskAssessment
from src.models.compliance_models import ComplianceReport
from src.models.validation_models import ValidationGate, ValidationResult, WorkflowStage
from src.agents.fraud_agent import FraudDetectionAgent
from src.agents.sanctions_agent import SanctionsScreeningAgent
from src.agents.compliance_agent import ComplianceAgent
from src.agents.risk_agent import RiskAggregationAgent
from src.agents.supervisor_agent import SupervisorAgent
from src.tools.database_tools import TransactionDatabase
from src.workflows.validation_gates import ValidationManager

logger = logging.getLogger(__name__)


class TRACEOrchestrator:
    """Main orchestrator for the TRACE workflow"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.agents = self._initialize_agents()
        self.db = TransactionDatabase()
        self.validation_manager = ValidationManager()
        self.executor = ThreadPoolExecutor(max_workers=5)

        # Define workflow stages
        self.workflow_stages = [
            WorkflowStage(
                stage_id="enrichment",
                agent_type="database",
                input_model="Transaction",
                output_model="EnrichedTransaction",
                validation_gates=[
                    ValidationGate(
                        gate_id="enrichment_complete",
                        stage="enrichment",
                        required_models=["Transaction"],
                        validation_rules=[
                            {"field": "sender_risk_score", "type": "exists"},
                            {"field": "recipient_risk_score", "type": "exists"},
                        ],
                    )
                ],
            ),
            WorkflowStage(
                stage_id="parallel_analysis",
                agent_type="parallel",
                input_model="EnrichedTransaction",
                output_model="Dict[str, Any]",
                depends_on=["enrichment"],
                validation_gates=[
                    ValidationGate(
                        gate_id="parallel_complete",
                        stage="parallel_analysis",
                        required_models=[
                            "FraudAssessment",
                            "SanctionsCheck",
                            "ComplianceReport",
                        ],
                        validation_rules=[
                            {
                                "field": "overall_risk_score",
                                "type": "range",
                                "min": 0,
                                "max": 1,
                            },
                            {"field": "is_cleared", "type": "exists"},
                        ],
                    )
                ],
            ),
            WorkflowStage(
                stage_id="risk_aggregation",
                agent_type="risk_aggregation",
                input_model="Dict[str, Any]",
                output_model="RiskAssessment",
                depends_on=["parallel_analysis"],
                validation_gates=[
                    ValidationGate(
                        gate_id="aggregation_valid",
                        stage="risk_aggregation",
                        required_models=["RiskAssessment"],
                        validation_rules=[
                            {
                                "field": "overall_risk_score",
                                "type": "range",
                                "min": 0,
                                "max": 1,
                            },
                            {
                                "field": "recommended_action",
                                "type": "in_list",
                                "values": ["approve", "review", "block", "escalate"],
                            },
                        ],
                    )
                ],
            ),
            WorkflowStage(
                stage_id="supervision",
                agent_type="supervisor",
                input_model="Dict[str, Any]",
                output_model="Dict[str, Any]",
                depends_on=["risk_aggregation"],
                validation_gates=[],
            ),
        ]

    def _initialize_agents(self) -> Dict[str, Any]:
        """Initialize all specialized agents"""
        return {
            "fraud": FraudDetectionAgent(),
            "sanctions": SanctionsScreeningAgent(),
            "compliance": ComplianceAgent(),
            "risk_aggregation": RiskAggregationAgent(),
            "supervisor": SupervisorAgent(),
        }

    async def process_transaction(self, transaction: Transaction) -> Dict[str, Any]:
        """Main workflow execution"""
        workflow_id = (
            f"wf_{transaction.transaction_id}_{datetime.now(timezone.utc).timestamp()}"
        )

        logger.info(
            f"Starting workflow {workflow_id} for transaction {transaction.transaction_id}"
        )

        try:
            # Stage 1: Data Enrichment
            enriched_tx = await self._enrich_transaction(transaction)

            # Stage 2: Parallel Analysis
            parallel_results = await self._parallel_analysis(enriched_tx)

            # Stage 3: Risk Aggregation
            aggregated_risk = await self._aggregate_risk(parallel_results)

            # Stage 4: Supervision (if needed)
            if aggregated_risk.risk_level in ["high", "critical"]:
                final_decision = await self._supervise_conflict(
                    {
                        "risk_assessment": aggregated_risk,
                        "parallel_results": parallel_results,
                        "transaction": enriched_tx.dict(),
                    }
                )
            else:
                final_decision = {
                    "decision": aggregated_risk.recommended_action,
                    "confidence": 1 - aggregated_risk.false_positive_probability,
                    "risk_level": aggregated_risk.risk_level,
                }

            # Compile final report
            report = await self._compile_final_report(
                transaction,
                enriched_tx,
                parallel_results,
                aggregated_risk,
                final_decision,
            )

            # Store in database
            await self._store_results(workflow_id, report)

            logger.info(f"Workflow {workflow_id} completed successfully")
            return report

        except Exception as e:
            logger.error(f"Workflow {workflow_id} failed: {str(e)}")
            return await self._handle_failure(workflow_id, transaction, str(e))

    async def _enrich_transaction(
        self, transaction: Transaction
    ) -> EnrichedTransaction:
        """Enrich transaction with external data"""
        logger.debug(f"Enriching transaction {transaction.transaction_id}")

        # Get customer risk scores
        sender_risk = await self.db.get_customer_risk_score(transaction.sender_id)
        recipient_risk = await self.db.get_customer_risk_score(transaction.recipient_id)

        # Get transaction history
        history = await self.db.get_transaction_history(transaction.sender_id)

        # Check PEP status
        pep_status = await self.db.check_pep_status(
            transaction.sender_name, transaction.sender_country
        )

        enriched = EnrichedTransaction(
            **transaction.dict(),
            sender_risk_score=sender_risk,
            recipient_risk_score=recipient_risk,
            historical_volume=history.get("total_volume"),
            average_transaction_size=history.get("average_size"),
            pep_status=pep_status,
        )

        # Validate enrichment
        validation_result = self.validation_manager.validate(
            gate_id="enrichment_complete", data=enriched.dict()
        )

        if not validation_result.is_valid:
            raise ValueError(
                f"Enrichment validation failed: {validation_result.errors}"
            )

        return enriched

    async def _parallel_analysis(
        self, transaction: EnrichedTransaction
    ) -> Dict[str, Any]:
        """Execute parallel agent analysis"""
        logger.debug(f"Starting parallel analysis for {transaction.transaction_id}")

        # Run agents in parallel
        loop = asyncio.get_event_loop()

        fraud_future = loop.run_in_executor(
            self.executor, self.agents["fraud"].execute, transaction
        )

        sanctions_future = loop.run_in_executor(
            self.executor, self.agents["sanctions"].execute, transaction
        )

        compliance_future = loop.run_in_executor(
            self.executor, self.agents["compliance"].execute, transaction
        )

        # Wait for all results
        fraud_result, sanctions_result, compliance_result = await asyncio.gather(
            fraud_future, sanctions_future, compliance_future
        )

        results = {
            "fraud_assessment": fraud_result.dict(),
            "sanctions_check": sanctions_result.dict(),
            "compliance_report": compliance_result.dict(),
        }

        # Validate parallel results
        validation_result = self.validation_manager.validate(
            gate_id="parallel_complete", data=results
        )

        if not validation_result.is_valid:
            logger.warning(
                f"Parallel analysis validation warnings: {validation_result.warnings}"
            )

        return results

    async def _aggregate_risk(self, parallel_results: Dict[str, Any]) -> RiskAssessment:
        """Aggregate results from parallel analysis"""
        logger.debug("Aggregating risk assessments")

        risk_assessment = await asyncio.get_event_loop().run_in_executor(
            self.executor, self.agents["risk_aggregation"].execute, parallel_results
        )

        risk_assessment.transaction_id = parallel_results["fraud_assessment"].get(
            "transaction_id", ""
        )

        # Validate aggregation
        validation_result = self.validation_manager.validate(
            gate_id="aggregation_valid", data=risk_assessment.dict()
        )

        if not validation_result.is_valid:
            raise ValueError(
                f"Risk aggregation validation failed: {validation_result.errors}"
            )

        return risk_assessment

    async def _supervise_conflict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Supervisor review for high-risk cases"""
        logger.debug("Initiating supervisor review")

        supervisor_result = await asyncio.get_event_loop().run_in_executor(
            self.executor, self.agents["supervisor"].execute, data
        )

        return supervisor_result

    async def _compile_final_report(
        self,
        transaction: Transaction,
        enriched: EnrichedTransaction,
        parallel: Dict[str, Any],
        risk: RiskAssessment,
        decision: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Compile comprehensive final report"""

        return {
            "workflow_id": f"trace_{transaction.transaction_id}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "transaction": transaction.dict(),
            "enriched_data": enriched.dict(),
            "parallel_analysis": parallel,
            "risk_assessment": risk.dict(),
            "final_decision": decision,
            "regulatory_compliance": {
                "aml_compliant": risk.risk_level != "critical",
                "kyc_verified": enriched.pep_status is not None,
                "sanctions_cleared": parallel["sanctions_check"]["is_cleared"],
                "reporting_requirements": parallel["compliance_report"][
                    "regulator_notifications"
                ],
            },
            "audit_trail": self._generate_audit_trail(),
            "recommendations": self._generate_recommendations(risk, decision),
        }

    async def _store_results(self, workflow_id: str, report: Dict[str, Any]):
        """Store results in database"""
        await self.db.store_workflow_result(workflow_id, report)

    async def _handle_failure(
        self, workflow_id: str, transaction: Transaction, error: str
    ) -> Dict[str, Any]:
        """Handle workflow failure gracefully"""
        return {
            "workflow_id": workflow_id,
            "status": "failed",
            "transaction_id": transaction.transaction_id,
            "error": error,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "fallback_action": "manual_review",
            "escalation_required": True,
        }

    def _generate_audit_trail(self) -> List[Dict[str, Any]]:
        """Generate audit trail for compliance"""
        return [
            {
                "event": "workflow_started",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "user": "system",
            },
            {
                "event": "agents_executed",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "agents": list(self.agents.keys()),
            },
        ]

    def _generate_recommendations(
        self, risk: RiskAssessment, decision: Dict[str, Any]
    ) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []

        if risk.risk_level in ["high", "critical"]:
            recommendations.append("Enhanced Due Diligence required")
            recommendations.append("File Suspicious Activity Report if approved")

        if decision.get("decision") == "block":
            recommendations.append("Notify compliance officer immediately")
            recommendations.append("Review customer relationship")

        return recommendations
