"""
Orchestration Agent
"""

from datetime import datetime
from typing import Dict, Any, List, Optional
from src.agents.base_agent import BaseAgent, AgentConfiguration, AgentResponse
from src.models.swift_models import SWIFTMessage
from src.models.transaction_models import FinancialTransaction
import json
import asyncio
from enum import Enum


class WorkflowStage(Enum):
    VALIDATION = "validation"
    FRAUD_DETECTION = "fraud_detection"
    SANCTIONS_SCREENING = "sanctions_screening"
    COMPLIANCE_CHECK = "compliance_check"
    RISK_AGGREGATION = "risk_aggregation"
    FINAL_DECISION = "final_decision"


class OrchestrationAgent(BaseAgent):
    """Orchestrator agent that coordinates workflow execution"""

    def __init__(self, api_key: Optional[str] = None):
        config = AgentConfiguration(
            name="WORKFLOW_ORCHESTRATOR",
            role="Senior Workflow Orchestrator specializing in multi-agent coordination",
            model="gpt-4",
            temperature=0.1,
        )
        super().__init__(config, api_key)
        self.workflow_stages = []
        self.agent_registry = {}

    def _get_expertise_description(self) -> str:
        return """Expert in multi-agent workflow orchestration, task decomposition,
        and result aggregation. Specialized in SWIFT transaction processing,
        risk assessment workflows, and compliance automation. Proficient in
        dynamic routing, parallel execution, and feedback loop management."""

    async def process(self, input_data: Dict[str, Any]) -> AgentResponse:
        """Orchestrate the complete workflow"""
        swift_message = input_data.get("swift_message")

        if not swift_message:
            return AgentResponse(success=False, error="No SWIFT message provided")

        try:
            # Initialize workflow tracking
            workflow_result = {
                "workflow_id": f"WF_{swift_message.message_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                "stages": [],
                "overall_status": "IN_PROGRESS",
                "start_time": datetime.now().isoformat(),
            }

            # Execute workflow stages
            stages = self._determine_workflow_stages(swift_message)

            for stage in stages:
                stage_result = await self._execute_stage(
                    stage, swift_message, input_data
                )
                workflow_result["stages"].append(stage_result)

                # Check if we should stop early
                if self._should_stop_early(stage_result):
                    workflow_result["overall_status"] = "STOPPED_EARLY"
                    break

            workflow_result["end_time"] = datetime.now().isoformat()
            workflow_result["overall_status"] = "COMPLETED"

            # Make final decision
            final_decision = await self._make_final_decision(workflow_result)
            workflow_result["final_decision"] = final_decision

            return AgentResponse(
                success=True,
                data=workflow_result,
                metadata={
                    "total_stages": len(stages),
                    "completed_stages": len(workflow_result["stages"]),
                    "workflow_duration": "simulated",
                },
            )

        except Exception as e:
            return AgentResponse(
                success=False, error=f"Workflow orchestration failed: {str(e)}"
            )

    def _determine_workflow_stages(
        self, swift_message: SWIFTMessage
    ) -> List[WorkflowStage]:
        """Determine which stages to execute based on message characteristics"""
        stages = [WorkflowStage.VALIDATION]

        # Always do fraud detection for customer transfers
        if swift_message.message_type in ["103", "202"]:
            stages.append(WorkflowStage.FRAUD_DETECTION)
            stages.append(WorkflowStage.SANCTIONS_SCREENING)
            stages.append(WorkflowStage.COMPLIANCE_CHECK)

        # Add risk aggregation for all messages
        stages.append(WorkflowStage.RISK_AGGREGATION)
        stages.append(WorkflowStage.FINAL_DECISION)

        return stages

    async def _execute_stage(
        self, stage: WorkflowStage, swift_message: SWIFTMessage, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute a single workflow stage"""
        stage_start = datetime.now()

        stage_info = {
            "stage": stage.value,
            "start_time": stage_start.isoformat(),
            "status": "IN_PROGRESS",
        }

        try:
            if stage == WorkflowStage.VALIDATION:
                result = await self._execute_validation(swift_message)
            elif stage == WorkflowStage.FRAUD_DETECTION:
                result = await self._execute_fraud_detection(swift_message, context)
            elif stage == WorkflowStage.SANCTIONS_SCREENING:
                result = await self._execute_sanctions_screening(swift_message, context)
            elif stage == WorkflowStage.COMPLIANCE_CHECK:
                result = await self._execute_compliance_check(swift_message, context)
            elif stage == WorkflowStage.RISK_AGGREGATION:
                result = await self._execute_risk_aggregation(
                    context.get("stage_results", [])
                )
            elif stage == WorkflowStage.FINAL_DECISION:
                result = await self._execute_final_decision(
                    context.get("stage_results", [])
                )
            else:
                result = {"error": f"Unknown stage: {stage}"}

            stage_info.update(
                {
                    "end_time": datetime.now().isoformat(),
                    "status": "COMPLETED",
                    "result": result,
                }
            )

        except Exception as e:
            stage_info.update(
                {
                    "end_time": datetime.now().isoformat(),
                    "status": "FAILED",
                    "error": str(e),
                }
            )

        return stage_info

    async def _execute_validation(self, swift_message: SWIFTMessage) -> Dict[str, Any]:
        """Execute validation stage"""
        # This would call the ValidationAgent
        return {"validation": "simulated_result"}

    async def _execute_fraud_detection(
        self, swift_message: SWIFTMessage, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute fraud detection stage"""
        # This would call the FraudAgent
        return {"fraud_detection": "simulated_result"}

    async def _execute_sanctions_screening(
        self, swift_message: SWIFTMessage, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute sanctions screening stage"""
        # This would call the SanctionsAgent
        return {"sanctions_screening": "simulated_result"}

    async def _execute_compliance_check(
        self, swift_message: SWIFTMessage, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute compliance check stage"""
        # This would call the ComplianceAgent
        return {"compliance_check": "simulated_result"}

    async def _execute_risk_aggregation(
        self, stage_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Aggregate risks from all stages"""
        prompt = """
        Aggregate risk assessments from all workflow stages and calculate overall risk.
        
        STAGE RESULTS:
        {stage_results}
        
        Calculate:
        1. Overall risk score (0-100)
        2. Risk level (LOW, MEDIUM, HIGH, CRITICAL)
        3. Key risk factors
        4. Confidence in assessment
        
        Consider weights:
        - Fraud detection: 40%
        - Sanctions screening: 30%
        - Compliance check: 30%
        """

        # Simulated aggregation
        return {
            "overall_risk_score": 65.5,
            "risk_level": "MEDIUM",
            "key_risk_factors": ["High amount", "New beneficiary", "Cross-border"],
            "confidence": 0.85,
        }

    async def _execute_final_decision(
        self, stage_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Make final decision based on all results"""
        prompt = """
        Make final decision on SWIFT transaction based on complete analysis.
        
        ANALYSIS RESULTS:
        {stage_results}
        
        Decision options:
        - APPROVE: No significant risks
        - REVIEW: Requires human review
        - HOLD: Pending additional information
        - REJECT: High risk, do not process
        - ESCALATE: Requires senior management review
        
        Provide:
        1. Final decision with justification
        2. Required actions
        3. Audit trail summary
        4. Recommendations for future similar transactions
        """

        # Simulated decision
        return {
            "decision": "REVIEW",
            "justification": "Transaction shows moderate fraud risk and involves high-risk country",
            "required_actions": [
                "Enhanced due diligence",
                "Verify beneficiary relationship",
            ],
            "audit_trail": "All stages completed successfully",
            "recommendations": ["Implement additional monitoring for similar patterns"],
        }

    def _should_stop_early(self, stage_result: Dict[str, Any]) -> bool:
        """Determine if workflow should stop early"""
        if stage_result.get("status") == "FAILED":
            return True

        # Stop if validation failed
        if stage_result.get("stage") == "validation":
            result = stage_result.get("result", {})
            is_valid = result.get("validation", {}).get("is_valid", True)
            if is_valid is False:
                return True

        # Stop if critical sanctions hit
        if stage_result.get("stage") == "sanctions_screening" and stage_result.get(
            "result", {}
        ).get("sanctions_matches"):
            return True

        return False

    async def _make_final_decision(
        self, workflow_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Make final decision based on workflow results"""
        prompt = self._create_final_decision_prompt(workflow_result)

        # In production, would call LLM
        return {
            "decision": "APPROVE",
            "confidence": 0.92,
            "reasoning": "All checks passed with acceptable risk levels",
            "required_reports": [],
            "next_steps": ["Process transaction", "Update monitoring systems"],
        }

    def _create_final_decision_prompt(self, workflow_result: Dict[str, Any]) -> str:
        """Create prompt for final decision"""
        return f"""
        Make final decision on SWIFT transaction based on complete workflow analysis.
        
        WORKFLOW RESULTS:
        {json.dumps(workflow_result, indent=2)}
        
        Consider:
        1. Business impact of rejecting vs. approving
        2. Regulatory requirements
        3. Customer relationship
        4. Risk appetite
        5. Precedent cases
        
        Provide comprehensive final decision with:
        - Clear decision (APPROVE/REVIEW/HOLD/REJECT/ESCALATE)
        - Confidence level
        - Detailed reasoning
        - Required reports (CTR/SAR)
        - Next steps
        - Audit recommendations
        """
