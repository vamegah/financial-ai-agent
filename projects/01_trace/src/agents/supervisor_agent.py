from src.agents.base_agent import BaseAgent
from src.models.risk_models import RiskAssessment
from src.models.compliance_models import ComplianceReport
from typing import Dict, Any, List, Optional
import json


class SupervisorAgent(BaseAgent):
    """Agent that supervises and resolves conflicts between other agents"""

    def __init__(self):
        super().__init__(
            name="Supervisor Agent",
            role="""Senior financial crime investigator and compliance supervisor 
                   with authority to override automated decisions and provide 
                   final adjudication on complex cases.""",
        )

    def generate_prompt(self, conflict_data: Dict[str, Any]) -> str:
        """Generate conflict resolution prompt"""
        conflicting_assessments = conflict_data.get("conflicting_assessments", [])
        transaction_context = conflict_data.get("transaction_context", {})

        prompt = f"""Resolve conflicting risk assessments and provide final adjudication:

CONFLICTING ASSESSMENTS:
{chr(10).join(f'Assessment {i+1}: {json.dumps(assess, indent=2)}' 
              for i, assess in enumerate(conflicting_assessments))}

TRANSACTION CONTEXT:
{json.dumps(transaction_context, indent=2)}

CONFLICT RESOLUTION FRAMEWORK:
1. Analyze each assessment's:
   - Evidence quality
   - Reasoning chain
   - Confidence scores
   - Regulatory alignment
2. Identify common ground and points of divergence
3. Apply regulatory precedence
4. Consider business impact
5. Apply "reasonable person" standard

DECISION CRITERIA:
- Regulatory requirements take precedence
- Stronger evidence overrides weaker evidence
- When in doubt, favor compliance over convenience
- Consider cumulative risk vs. individual factors

OUTPUT FORMAT (JSON):
{{
    "resolved_decision": "approve"|"review"|"block"|"escalate",
    "decision_justification": str,
    "overridden_assessments": [str],
    "accepted_assessments": [str],
    "supervisor_confidence": float,
    "additional_investigation_needed": bool,
    "investigation_areas": [str],
    "regulatory_documentation_required": [str],
    "audit_notes": str,
    "feedback_for_agents": {{
        "agent_name": "feedback_message"
    }}
}}"""

        return prompt

    def parse_response(self, response: str) -> Dict[str, Any]:
        """Parse supervisor decision"""
        return json.loads(response)

    def provide_feedback(
        self, agent_name: str, assessment: Any, feedback: str
    ) -> Dict[str, Any]:
        """Provide feedback to improve agent performance"""
        return {
            "agent": agent_name,
            "original_assessment": assessment,
            "feedback": feedback,
            "improvement_suggestions": self._generate_improvements(
                assessment, feedback
            ),
        }

    def _generate_improvements(self, assessment: Any, feedback: str) -> List[str]:
        """Generate specific improvement suggestions"""
        suggestions = []

        if "confidence" in feedback.lower():
            suggestions.append(
                "Increase evidence collection for higher confidence scoring"
            )

        if "evidence" in feedback.lower():
            suggestions.append("Include more specific transaction details as evidence")

        if "regulatory" in feedback.lower():
            suggestions.append("Cite specific regulation articles in findings")

        return suggestions
