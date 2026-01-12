from src.agents.base_agent import BaseAgent
from src.models.transaction_models import EnrichedTransaction
from src.models.compliance_models import (
    ComplianceReport,
    ComplianceCheck,
    Regulation,
    ComplianceStatus,
)
from typing import Dict, Any
import json


class ComplianceAgent(BaseAgent):
    """Agent specializing in regulatory compliance checks"""

    def __init__(self):
        super().__init__(
            name="Compliance Agent",
            role="""Senior compliance officer with expertise in AML/CFT regulations, 
                   KYC requirements, FATF recommendations, and global banking regulations.""",
        )
        self.regulations = {
            "AML": "Anti-Money Laundering requirements",
            "KYC": "Know Your Customer verification",
            "OFAC": "Office of Foreign Assets Control sanctions",
            "FATF": "Financial Action Task Force recommendations",
            "GDPR": "General Data Protection Regulation",
            "PCI_DSS": "Payment Card Industry Data Security Standard",
        }

    def generate_prompt(self, transaction: EnrichedTransaction) -> str:
        """Generate compliance check prompt"""
        prompt = f"""Perform comprehensive compliance checks on this transaction:

TRANSACTION CONTEXT:
- Type: {transaction.type}
- Amount: {transaction.amount} {transaction.currency}
- Countries: {transaction.sender_country} → {transaction.recipient_country}
- Customer Risk: Sender={transaction.sender_risk_score}, Recipient={transaction.recipient_risk_score}

REGULATIONS TO CHECK:
{chr(10).join(f"- {reg}: {desc}" for reg, desc in self.regulations.items())}

COMPLIANCE FRAMEWORK:
1. AML/CFT Requirements:
   - Customer Due Diligence (CDD)
   - Suspicious Activity Reporting (SAR)
   - Transaction Monitoring
   - Record Keeping

2. KYC Requirements:
   - Identity Verification
   - Beneficial Ownership
   - Source of Funds
   - Business Purpose

3. Sanctions Compliance:
   - Prohibited jurisdictions
   - Restricted parties
   - Embargoed countries

ANALYSIS INSTRUCTIONS:
1. Check each regulation systematically
2. Identify specific requirements not met
3. Provide evidence for findings
4. Recommend corrective actions
5. Determine overall compliance status

OUTPUT FORMAT (JSON):
{{
    "overall_status": "pass"|"warning"|"fail"|"manual_review",
    "checks": [
        {{
            "regulation": str,
            "status": "pass"|"warning"|"fail",
            "requirements": [str],
            "findings": [str],
            "evidence": [str],
            "rule_violations": [str]
        }}
    ],
    "recommendations": [str],
    "required_documentation": [str],
    "regulator_notifications": [str]
}}"""

        return prompt

    def parse_response(self, response: str) -> ComplianceReport:
        """Parse LLM response into ComplianceReport"""
        data = json.loads(response)

        # Create compliance checks
        checks = []
        for check_data in data.get("checks", []):
            check = ComplianceCheck(
                regulation=Regulation(check_data["regulation"].lower()),
                status=ComplianceStatus(check_data["status"]),
                requirements=check_data["requirements"],
                findings=check_data.get("findings", []),
                evidence=check_data.get("evidence", []),
                rule_violations=check_data.get("rule_violations", []),
            )
            checks.append(check)

        return ComplianceReport(
            transaction_id="",  # Will be set by orchestrator
            overall_status=ComplianceStatus(data["overall_status"]),
            checks=checks,
            recommendations=data.get("recommendations", []),
            required_documentation=data.get("required_documentation", []),
            regulator_notifications=data.get("regulator_notifications", []),
        )
