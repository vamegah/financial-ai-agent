"""
Fraud Detection Agent
"""

from typing import Dict, Any, List, Optional
from src.agents.base_agent import BaseAgent, AgentConfiguration, AgentResponse
from src.models.fraud_models import FraudAnalysisResult, FraudPattern, FraudIndicator
from src.models.transaction_models import FinancialTransaction
import json
from datetime import datetime


class FraudAgent(BaseAgent):
    """Agent specializing in fraud detection"""

    def __init__(self, api_key: Optional[str] = None):
        config = AgentConfiguration(
            name="FRAUD_SENTINEL",
            role="Senior Fraud Detection Analyst specializing in SWIFT transaction monitoring",
            model="gpt-4",
            temperature=0.1,
        )
        super().__init__(config, api_key)

    def _get_expertise_description(self) -> str:
        return """Expert in detecting financial fraud patterns in SWIFT transactions.
        Specialized in account takeover, money mule networks, business email compromise,
        sanctions evasion, structuring, and sophisticated financial crime schemes.
        Proficient in behavioral analytics and anomaly detection."""

    async def process(self, input_data: Dict[str, Any]) -> AgentResponse:
        """Analyze transaction for fraud"""
        errors = self.validate_input(input_data)
        if errors:
            return AgentResponse(
                success=False, error=f"Input validation failed: {', '.join(errors)}"
            )

        transaction = input_data.get("transaction")
        customer_profile = input_data.get("customer_profile", {})
        transaction_history = input_data.get("transaction_history", [])

        try:
            prompt = self._create_fraud_analysis_prompt(
                transaction, customer_profile, transaction_history
            )

            # Call LLM for analysis
            response = await self._call_llm(prompt, FraudAnalysisResult)

            if response.success:
                # Enhance with rule-based checks
                enhanced_result = self._apply_rule_based_checks(
                    response.data, transaction, transaction_history
                )
                response.data = enhanced_result

            return response

        except Exception as e:
            return AgentResponse(
                success=False, error=f"Fraud analysis failed: {str(e)}"
            )

    def _create_fraud_analysis_prompt(
        self,
        transaction: Dict[str, Any],
        customer_profile: Dict[str, Any],
        transaction_history: List[Dict[str, Any]],
    ) -> str:
        """Create prompt for fraud analysis"""
        return f"""
        Analyze this SWIFT transaction for potential fraud using Chain-of-Thought reasoning.
        
        TRANSACTION DETAILS:
        {json.dumps(transaction, indent=2)}
        
        CUSTOMER PROFILE:
        {json.dumps(customer_profile, indent=2)}
        
        RECENT TRANSACTIONS (last 30 days):
        {json.dumps(transaction_history[:10], indent=2)}
        
        Step-by-step analysis:
        1. Check for known fraud patterns (BEC, money mule, account takeover)
        2. Analyze transaction velocity and frequency anomalies
        3. Check amount deviation from baseline
        4. Evaluate beneficiary relationship (new vs. established)
        5. Check for structuring patterns (multiple just-below-threshold transactions)
        6. Analyze timing patterns (unusual hours, weekends)
        7. Check for manipulation in field 72 (sender to receiver info)
        8. Evaluate consistency of remittance information
        
        Provide comprehensive fraud analysis with:
        - Fraud score (0.0 to 1.0)
        - Detected fraud indicators with evidence
        - Pattern matches
        - Behavioral anomalies
        - Clear decision (PASS, REVIEW, BLOCK)
        - Detailed reasoning
        
        Focus on actionable insights for fraud investigators.
        """

    def _apply_rule_based_checks(
        self,
        fraud_result: Dict[str, Any],
        transaction: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Apply rule-based checks to enhance LLM analysis"""

        # Check for velocity anomalies
        if history:
            recent_count = len(
                [
                    t
                    for t in history
                    if (datetime.now() - datetime.fromisoformat(t.get("date", ""))).days
                    <= 7
                ]
            )
            if recent_count > 5:  # More than 5 transactions in 7 days
                fraud_result["velocity_anomaly"] = True
                fraud_result["fraud_score"] = min(
                    1.0, fraud_result.get("fraud_score", 0) + 0.2
                )

        # Check for amount anomalies
        avg_amount = (
            sum(t.get("amount", 0) for t in history) / len(history) if history else 0
        )
        current_amount = transaction.get("amount", 0)

        if avg_amount > 0 and current_amount > avg_amount * 3:
            fraud_result["amount_anomaly"] = True
            fraud_result["fraud_score"] = min(
                1.0, fraud_result.get("fraud_score", 0) + 0.15
            )

        # Update risk level based on score
        score = fraud_result.get("fraud_score", 0)
        if score > 0.8:
            fraud_result["risk_level"] = "CRITICAL"
            fraud_result["decision"] = "BLOCK"
        elif score > 0.6:
            fraud_result["risk_level"] = "HIGH"
            fraud_result["decision"] = "REVIEW"
        elif score > 0.4:
            fraud_result["risk_level"] = "MEDIUM"
            fraud_result["decision"] = "REVIEW"
        else:
            fraud_result["risk_level"] = "LOW"
            fraud_result["decision"] = "PASS"

        return fraud_result

    def _get_required_input_fields(self) -> List[str]:
        return ["transaction"]
