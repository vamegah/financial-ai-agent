from src.agents.base_agent import BaseAgent
from src.models.risk_models import (
    RiskAssessment,
    RiskIndicator,
    RiskCategory,
    RiskLevel,
)
from src.models.transaction_models import EnrichedTransaction
from typing import Dict, Any, List
import json
from statistics import mean


class RiskAggregationAgent(BaseAgent):
    """Agent specializing in overall risk assessment and aggregation"""

    def __init__(self):
        super().__init__(
            name="Risk Aggregation Agent",
            role="""Chief Risk Officer with expertise in quantitative risk modeling, 
                   portfolio risk aggregation, and enterprise risk management.""",
        )

    def generate_prompt(self, inputs: Dict[str, Any]) -> str:
        """Generate risk aggregation prompt from multiple agent outputs"""
        fraud_assessment = inputs.get("fraud_assessment")
        sanctions_check = inputs.get("sanctions_check")
        compliance_report = inputs.get("compliance_report")

        prompt = f"""Aggregate and synthesize risk assessments from multiple sources:

INPUT ASSESSMENTS:

1. FRAUD DETECTION:
{self._format_assessment(fraud_assessment) if fraud_assessment else "No fraud assessment"}

2. SANCTIONS SCREENING:
{self._format_sanctions(sanctions_check) if sanctions_check else "No sanctions check"}

3. COMPLIANCE REPORT:
{self._format_compliance(compliance_report) if compliance_report else "No compliance report"}

AGGREGATION INSTRUCTIONS:
1. Synthesize findings from all sources
2. Apply weighted scoring based on:
   - Fraud risk weight: 40%
   - Sanctions risk weight: 35%
   - Compliance risk weight: 25%
3. Consider interdependencies between risk types
4. Apply risk amplification for multiple risk factors
5. Determine final risk level and action

RISK CALCULATION:
Overall Risk Score = (Fraud_Score * 0.4) + (Sanctions_Risk * 0.35) + (Compliance_Risk * 0.25)

OUTPUT FORMAT (JSON):
{{
    "overall_risk_score": float,
    "risk_level": "low"|"medium"|"high"|"critical",
    "aggregated_indicators": [
        {{
            "category": str,
            "combined_score": float,
            "contributing_factors": [str],
            "severity": "low"|"medium"|"high"
        }}
    ],
    "final_decision": "approve"|"review"|"block"|"escalate",
    "decision_confidence": float,
    "escalation_path": str,
    "risk_mitigation_recommendations": [str],
    "monitoring_requirements": [str]
}}"""

        return prompt

    def _format_assessment(self, assessment: Dict) -> str:
        return json.dumps(assessment, indent=2)

    def _format_sanctions(self, sanctions: Dict) -> str:
        return json.dumps(sanctions, indent=2)

    def _format_compliance(self, compliance: Dict) -> str:
        return json.dumps(compliance, indent=2)

    def parse_response(self, response: str) -> RiskAssessment:
        """Parse LLM response into final RiskAssessment"""
        data = json.loads(response)

        # Convert aggregated indicators to risk indicators
        indicators = []
        for agg_indicator in data.get("aggregated_indicators", []):
            indicator = RiskIndicator(
                category=RiskCategory(agg_indicator["category"].lower()),
                score=agg_indicator["combined_score"],
                reason=f"Aggregated risk factors: {', '.join(agg_indicator['contributing_factors'])}",
                evidence=agg_indicator["contributing_factors"],
                confidence=data["decision_confidence"],
            )
            indicators.append(indicator)

        return RiskAssessment(
            transaction_id="",  # Will be set by orchestrator
            overall_risk_score=data["overall_risk_score"],
            risk_level=RiskLevel(data["risk_level"]),
            indicators=indicators,
            recommended_action=data["final_decision"],
            investigation_priority=self._calculate_priority(data["risk_level"]),
            false_positive_probability=1 - data["decision_confidence"],
            chain_of_thought=[f"Risk aggregation complete: {data['final_decision']}"],
        )

    def _calculate_priority(self, risk_level: str) -> int:
        priorities = {"low": 1, "medium": 2, "high": 3, "critical": 5}
        return priorities.get(risk_level.lower(), 3)
