"""
Prompt Chaining Workflow Pattern
"""

from typing import Dict, List, Any, Optional
from src.agents.base_agent import BaseAgent
from src.agents.agent_registry import AgentRegistry
import asyncio
from enum import Enum


class ChainStage(Enum):
    """Stages in the prompt chain"""

    PARSING = "parsing"
    VALIDATION = "validation"
    ENRICHMENT = "enrichment"
    ANALYSIS = "analysis"
    DECISION = "decision"


class PromptChainingWorkflow:
    """
    Implement Prompt Chaining pattern:
    Break down complex tasks into a sequence of smaller, dependent steps
    """

    def __init__(self):
        self.registry = AgentRegistry()
        self.chain_stages = []
        self.validation_gates = {}

    async def execute_chain(
        self, swift_message: str, message_type: str = "103"
    ) -> Dict[str, Any]:
        """Execute the complete prompt chain"""

        chain_result = {
            "workflow_type": "prompt_chaining",
            "stages": [],
            "overall_result": None,
            "errors": [],
        }

        # Stage 1: Parsing
        parsing_result = await self._execute_parsing_stage(swift_message)
        chain_result["stages"].append(
            {"stage": ChainStage.PARSING.value, "result": parsing_result}
        )

        if not parsing_result.get("success"):
            chain_result["errors"].append("Parsing failed")
            return chain_result

        # Stage 2: Validation
        validation_result = await self._execute_validation_stage(
            parsing_result["data"], message_type
        )
        chain_result["stages"].append(
            {"stage": ChainStage.VALIDATION.value, "result": validation_result}
        )

        if not validation_result.get("is_valid", False):
            chain_result["errors"].append("Validation failed")
            return chain_result

        # Stage 3: Enrichment
        enrichment_result = await self._execute_enrichment_stage(
            parsing_result["data"], validation_result
        )
        chain_result["stages"].append(
            {"stage": ChainStage.ENRICHMENT.value, "result": enrichment_result}
        )

        # Stage 4: Analysis
        analysis_result = await self._execute_analysis_stage(
            parsing_result["data"], enrichment_result
        )
        chain_result["stages"].append(
            {"stage": ChainStage.ANALYSIS.value, "result": analysis_result}
        )

        # Stage 5: Decision
        decision_result = await self._execute_decision_stage(
            parsing_result["data"],
            [validation_result, enrichment_result, analysis_result],
        )
        chain_result["stages"].append(
            {"stage": ChainStage.DECISION.value, "result": decision_result}
        )

        chain_result["overall_result"] = decision_result

        return chain_result

    async def _execute_parsing_stage(self, swift_message: str) -> Dict[str, Any]:
        """Execute parsing stage"""
        # Use specialized parsing agent or direct parsing
        from src.parsers.swift_parser import SWIFTParser

        parser = SWIFTParser()
        parse_result = parser.parse_message(swift_message)

        return {
            "success": parse_result.is_parsed,
            "data": parse_result.message.dict() if parse_result.message else None,
            "fields": [field.dict() for field in parse_result.fields],
            "errors": parse_result.parse_errors,
        }

    async def _execute_validation_stage(
        self, parsed_message: Dict[str, Any], message_type: str
    ) -> Dict[str, Any]:
        """Execute validation stage"""
        validation_agent = self.registry.get_agent("validation")

        result = await validation_agent.process(
            {
                "raw_message": parsed_message.get("raw_message", ""),
                "message_type": message_type,
            }
        )

        return (
            result.data
            if result.success
            else {"is_valid": False, "errors": [result.error]}
        )

    async def _execute_enrichment_stage(
        self, parsed_message: Dict[str, Any], validation_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute enrichment stage"""
        # Enrich with customer data, historical patterns, etc.
        enrichment_prompt = f"""
        Enrich this validated SWIFT message with additional context:
        
        PARSED MESSAGE:
        {parsed_message}
        
        VALIDATION RESULT:
        {validation_result}
        
        Add:
        1. Customer risk profile
        2. Historical transaction patterns
        3. Beneficiary relationship analysis
        4. Geographic risk assessment
        5. Industry-specific risk factors
        """

        # Simulated enrichment
        return {
            "customer_risk": "MEDIUM",
            "historical_pattern": "NORMAL",
            "beneficiary_relationship": "NEW",
            "geographic_risk": "LOW",
            "industry_risk": "FINANCIAL_SERVICES",
        }

    async def _execute_analysis_stage(
        self, parsed_message: Dict[str, Any], enrichment_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute analysis stage"""
        # Chain multiple analysis agents
        analysis_results = {}

        # Fraud analysis
        fraud_agent = self.registry.get_agent("fraud")
        fraud_result = await fraud_agent.process(
            {
                "transaction": parsed_message,
                "customer_profile": {
                    "risk_level": enrichment_result.get("customer_risk", "MEDIUM")
                },
            }
        )
        analysis_results["fraud"] = fraud_result.data if fraud_result.success else {}

        # Sanctions analysis
        sanctions_agent = self.registry.get_agent("sanctions")
        sanctions_result = await sanctions_agent.process(
            {
                "transaction": parsed_message,
                "parties": self._extract_parties(parsed_message),
            }
        )
        analysis_results["sanctions"] = (
            sanctions_result.data if sanctions_result.success else {}
        )

        # Compliance analysis
        compliance_agent = self.registry.get_agent("compliance")
        compliance_result = await compliance_agent.process(
            {"transaction": parsed_message, "customer_kyc": {"status": "VERIFIED"}}
        )
        analysis_results["compliance"] = (
            compliance_result.data if compliance_result.success else {}
        )

        return analysis_results

    async def _execute_decision_stage(
        self, parsed_message: Dict[str, Any], stage_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Execute decision stage"""
        decision_prompt = f"""
        Make final decision based on chained analysis results.
        
        ORIGINAL MESSAGE:
        {parsed_message}
        
        ANALYSIS RESULTS:
        {stage_results}
        
        Consider:
        1. Business impact
        2. Risk assessment
        3. Regulatory requirements
        4. Customer relationship
        5. Historical patterns
        
        Provide final decision with confidence score and justification.
        """

        # Simulated decision
        return {
            "decision": "APPROVE_WITH_MONITORING",
            "confidence": 0.85,
            "justification": "All checks passed with acceptable risk levels",
            "required_monitoring": ["Transaction monitoring for 30 days"],
            "next_review_date": "30 days from processing",
        }

    def _extract_parties(self, parsed_message: Dict[str, Any]) -> List[Dict[str, str]]:
        """Extract parties from parsed message"""
        parties = []

        text_block = parsed_message.get("text_block", {})

        # Extract ordering customer
        if "50A" in text_block:
            parties.append({"type": "ordering_customer", "info": text_block["50A"]})

        # Extract beneficiary
        if "59" in text_block:
            parties.append({"type": "beneficiary", "info": text_block["59"]})

        return parties
