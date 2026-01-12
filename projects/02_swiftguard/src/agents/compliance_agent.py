"""
Compliance Agent
"""

from typing import Dict, Any, List, Optional
from src.agents.base_agent import BaseAgent, AgentConfiguration, AgentResponse
from src.models.compliance_models import (
    ComplianceResult,
    ComplianceViolation,
    Regulation,
)
import json
from datetime import datetime


class ComplianceAgent(BaseAgent):
    """Agent specializing in regulatory compliance"""

    def __init__(self, api_key: Optional[str] = None):
        config = AgentConfiguration(
            name="COMPLIANCE_AUDITOR",
            role="Chief Compliance Officer with expertise in AML/CFT regulations",
            model="gpt-4",
            temperature=0.0,  # Strict compliance
        )
        super().__init__(config, api_key)

    def _get_expertise_description(self) -> str:
        return """Expert in financial regulations including AML, CFT, OFAC, FATCA, GDPR, PSD2.
        Specialized in regulatory reporting (CTR, SAR), KYC requirements, and compliance program management.
        Proficient in cross-border transaction regulations and sanctions compliance."""

    async def process(self, input_data: Dict[str, Any]) -> AgentResponse:
        """Check transaction for regulatory compliance"""
        errors = self.validate_input(input_data)
        if errors:
            return AgentResponse(
                success=False, error=f"Input validation failed: {', '.join(errors)}"
            )

        transaction = input_data.get("transaction")
        customer_kyc = input_data.get("customer_kyc", {})
        regulatory_rules = input_data.get("regulatory_rules", {})

        try:
            prompt = self._create_compliance_prompt(
                transaction, customer_kyc, regulatory_rules
            )
            response = await self._call_llm(prompt, ComplianceResult)

            if response.success:
                # Apply rule-based compliance checks
                rule_based_results = self._apply_rule_based_compliance(transaction)
                response.data = self._merge_compliance_results(
                    response.data, rule_based_results
                )

            return response

        except Exception as e:
            return AgentResponse(
                success=False, error=f"Compliance check failed: {str(e)}"
            )

    def _create_compliance_prompt(
        self,
        transaction: Dict[str, Any],
        customer_kyc: Dict[str, Any],
        regulatory_rules: Dict[str, Any],
    ) -> str:
        """Create prompt for compliance analysis"""
        return f"""
        Analyze this transaction for regulatory compliance using Chain-of-Thought reasoning.
        
        TRANSACTION:
        {json.dumps(transaction, indent=2)}
        
        CUSTOMER KYC INFORMATION:
        {json.dumps(customer_kyc, indent=2)}
        
        APPLICABLE REGULATIONS:
        {json.dumps(regulatory_rules, indent=2)}
        
        Step-by-step compliance assessment:
        1. AML/CFT Compliance
           - Check for suspicious activity patterns
           - Verify customer due diligence
           - Assess money laundering risk
        
        2. OFAC/Sanctions Compliance
           - Verify no sanctioned parties
           - Check for embargoed countries
           - Assess sanctions evasion attempts
        
        3. Reporting Requirements
           - Determine if CTR is required (>$10,000)
           - Assess if SAR filing is needed
           - Check travel rule requirements
        
        4. Cross-Border Compliance
           - Verify compliance with local regulations
           - Check tax reporting (FATCA/CRS)
           - Assess data privacy (GDPR)
        
        5. KYC/EDD Requirements
           - Verify customer identification
           - Assess beneficial ownership
           - Check source of funds
        
        Provide comprehensive compliance assessment with:
        - Compliance violations with specific regulations
        - Reporting requirements
        - Risk assessment
        - Clear decision (PASS, HOLD, REJECT)
        - Detailed reasoning and regulatory citations
        """

    def _apply_rule_based_compliance(
        self, transaction: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Apply rule-based compliance checks"""
        violations = []
        reporting_required = {
            "ctr_required": False,
            "sar_required": False,
            "travel_rule": False,
        }

        amount = transaction.get("amount", 0)

        # CTR check (Currency Transaction Report)
        if amount >= 10000:
            reporting_required["ctr_required"] = True
            violations.append(
                {
                    "regulation": Regulation.AML,
                    "rule_id": "CTR-001",
                    "description": "Transaction exceeds $10,000 CTR threshold",
                    "severity": "MEDIUM",
                    "required_action": "File Currency Transaction Report",
                }
            )

        # High-risk amount check
        if amount >= 100000:
            reporting_required["sar_required"] = True
            violations.append(
                {
                    "regulation": Regulation.AML,
                    "rule_id": "SAR-001",
                    "description": "High-value transaction requiring enhanced due diligence",
                    "severity": "HIGH",
                    "required_action": "Consider SAR filing and enhanced review",
                }
            )

        # Travel rule check for crypto
        if transaction.get("transaction_type") == "crypto" and amount >= 1000:
            reporting_required["travel_rule"] = True
            violations.append(
                {
                    "regulation": Regulation.FATF,
                    "rule_id": "TRAVEL-001",
                    "description": "Crypto transaction requires travel rule compliance",
                    "severity": "MEDIUM",
                    "required_action": "Collect and transmit beneficiary information",
                }
            )

        return {
            "violations": violations,
            "reporting_requirements": reporting_required,
            "high_risk_countries": self._check_high_risk_countries(transaction),
        }

    def _check_high_risk_countries(self, transaction: Dict[str, Any]) -> List[str]:
        """Check for high-risk countries"""
        high_risk_countries = ["IR", "KP", "SY", "VE", "ZW", "MM", "SD", "BY", "CU"]
        involved_countries = []

        # Extract countries from transaction
        # This is simplified - in reality would parse BICs and addresses
        if transaction.get("beneficiary_country"):
            involved_countries.append(transaction["beneficiary_country"])
        if transaction.get("ordering_country"):
            involved_countries.append(transaction["ordering_country"])

        return [c for c in involved_countries if c in high_risk_countries]

    def _merge_compliance_results(
        self, llm_results: Dict[str, Any], rule_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Merge LLM and rule-based results"""
        merged = llm_results.copy()

        # Merge violations
        merged["violations"].extend(rule_results.get("violations", []))

        # Update reporting requirements
        merged["ctr_required"] = rule_results.get("reporting_requirements", {}).get(
            "ctr_required", False
        )
        merged["sar_required"] = rule_results.get("reporting_requirements", {}).get(
            "sar_required", False
        )
        merged["travel_rule_applies"] = rule_results.get(
            "reporting_requirements", {}
        ).get("travel_rule", False)

        # Add high-risk countries
        if "high_risk_countries" not in merged:
            merged["high_risk_countries"] = []
        merged["high_risk_countries"].extend(
            rule_results.get("high_risk_countries", [])
        )

        # Update decision if violations found
        if merged["violations"]:
            merged["is_compliant"] = False
            merged["decision"] = "HOLD"
            merged["compliance_score"] = max(
                0.0, 1.0 - (len(merged["violations"]) * 0.1)
            )

        return merged

    def _get_required_input_fields(self) -> List[str]:
        return ["transaction"]
