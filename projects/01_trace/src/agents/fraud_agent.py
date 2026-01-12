from src.agents.base_agent import BaseAgent
from src.models.transaction_models import EnrichedTransaction
from src.models.risk_models import RiskAssessment, RiskIndicator, RiskCategory
from typing import Dict, Any
import json


class FraudDetectionAgent(BaseAgent):
    """Agent specializing in fraud pattern detection"""

    def __init__(self):
        super().__init__(
            name="Fraud Detection Agent",
            role="""Expert financial fraud analyst with 15+ years experience in 
                   detecting suspicious transactions, money laundering patterns, 
                   and fraudulent behavior in banking systems.""",
        )
        self.fraud_patterns = [
            "structuring/smurfing",
            "rapid movement of funds",
            "round-dollar transactions",
            "geographic anomalies",
            "time-of-day anomalies",
            "account takeover indicators",
            "identity theft patterns",
        ]

    def generate_prompt(self, transaction: EnrichedTransaction) -> str:
        """Generate fraud detection prompt"""
        prompt = f"""Analyze this transaction for fraud indicators:

TRANSACTION DETAILS:
- Type: {transaction.type}
- Amount: {transaction.amount} {transaction.currency}
- Sender: {transaction.sender_name} ({transaction.sender_country})
- Recipient: {transaction.recipient_name} ({transaction.recipient_country})
- Description: {transaction.description or 'None'}

ENRICHED DATA:
- Sender Risk Score: {transaction.sender_risk_score or 'Unknown'}
- Recipient Risk Score: {transaction.recipient_risk_score or 'Unknown'}
- Historical Volume: {transaction.historical_volume or 'Unknown'}
- PEP Status: {transaction.pep_status or 'Unknown'}

FRAUD PATTERNS TO CHECK:
{chr(10).join(f"- {pattern}" for pattern in self.fraud_patterns)}

ANALYSIS INSTRUCTIONS:
1. Apply Chain-of-Thought: List each step of your analysis
2. Check against known fraud patterns
3. Consider transaction context and enriched data
4. Calculate risk score (0-1)
5. Provide specific evidence for any findings
6. Recommend action (approve, review, block)

OUTPUT FORMAT (JSON):
{{
    "overall_risk_score": float,
    "risk_level": "low"|"medium"|"high"|"critical",
    "indicators": [
        {{
            "category": "fraud",
            "score": float,
            "reason": str,
            "evidence": [str],
            "confidence": float
        }}
    ],
    "recommended_action": str,
    "investigation_priority": 1-5,
    "false_positive_probability": float,
    "chain_of_thought": [str]
}}"""

        return prompt

    def parse_response(self, response: str) -> RiskAssessment:
        """Parse LLM response into RiskAssessment"""
        data = json.loads(response)

        # Create risk indicators
        indicators = []
        for indicator_data in data.get("indicators", []):
            indicator = RiskIndicator(
                category=RiskCategory.FRAUD,
                score=indicator_data["score"],
                reason=indicator_data["reason"],
                evidence=indicator_data["evidence"],
                confidence=indicator_data.get("confidence", 0.8),
            )
            indicators.append(indicator)

        # Calculate risk level
        risk_level = RiskAssessment.calculate_risk_level(data["overall_risk_score"])

        return RiskAssessment(
            transaction_id="",  # Will be set by orchestrator
            overall_risk_score=data["overall_risk_score"],
            risk_level=risk_level,
            indicators=indicators,
            recommended_action=data["recommended_action"],
            investigation_priority=data["investigation_priority"],
            false_positive_probability=data["false_positive_probability"],
            chain_of_thought=data["chain_of_thought"],
        )
