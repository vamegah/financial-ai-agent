"""
Evaluator-Optimizer Workflow Pattern
"""

from typing import Dict, List, Any, Optional
from enum import Enum
import asyncio
from src.agents.base_agent import BaseAgent


class EvaluationCriteria(Enum):
    """Criteria for evaluation"""

    ACCURACY = "accuracy"
    COMPLETENESS = "completeness"
    CONSISTENCY = "consistency"
    COMPLIANCE = "compliance"
    CLARITY = "clarity"
    ACTIONABILITY = "actionability"


class EvaluatorOptimizerWorkflow:
    """
    Implement Evaluator-Optimizer pattern:
    Iterative process of generation, critique, and refinement
    """

    def __init__(self, max_iterations: int = 3):
        self.max_iterations = max_iterations
        self.evaluation_criteria = [
            EvaluationCriteria.ACCURACY,
            EvaluationCriteria.COMPLETENESS,
            EvaluationCriteria.CONSISTENCY,
            EvaluationCriteria.COMPLIANCE,
            EvaluationCriteria.ACTIONABILITY,
        ]

    async def optimize_swift_message(
        self, swift_message: str, target_quality: float = 0.9
    ) -> Dict[str, Any]:
        """Optimize SWIFT message through iterative evaluation and refinement"""

        iterations = []
        current_message = swift_message
        current_quality = 0.0

        for iteration in range(self.max_iterations):
            iteration_result = {
                "iteration": iteration + 1,
                "input_message": current_message,
                "evaluation": None,
                "optimization": None,
                "output_message": None,
                "quality_score": 0.0,
            }

            # Step 1: Evaluate current message
            evaluation = await self._evaluate_message(current_message)
            iteration_result["evaluation"] = evaluation

            current_quality = evaluation.get("overall_score", 0.0)
            iteration_result["quality_score"] = current_quality

            # Check if quality target met
            if current_quality >= target_quality:
                iteration_result["optimization"] = "Target quality achieved"
                iteration_result["output_message"] = current_message
                iterations.append(iteration_result)
                break

            # Step 2: Generate optimizations
            optimization = await self._optimize_message(current_message, evaluation)
            iteration_result["optimization"] = optimization

            # Step 3: Apply optimizations
            current_message = optimization.get("optimized_message", current_message)
            iteration_result["output_message"] = current_message

            iterations.append(iteration_result)

        return {
            "workflow_type": "evaluator_optimizer",
            "iterations": iterations,
            "final_quality": current_quality,
            "quality_improvement": current_quality - 0.0,  # From initial
            "target_achieved": current_quality >= target_quality,
            "optimization_summary": self._generate_optimization_summary(iterations),
        }

    async def _evaluate_message(self, swift_message: str) -> Dict[str, Any]:
        """Evaluate SWIFT message against criteria"""

        evaluation_prompt = f"""
        Evaluate this SWIFT message against quality criteria:
        
        MESSAGE:
        {swift_message}
        
        Evaluation Criteria:
        1. ACCURACY: Are all fields correct and properly formatted?
        2. COMPLETENESS: Are all mandatory fields present?
        3. CONSISTENCY: Are field values consistent with each other?
        4. COMPLIANCE: Does the message comply with SWIFT standards?
        5. CLARITY: Is the message clear and unambiguous?
        6. ACTIONABILITY: Can the message be processed without clarification?
        
        For each criterion, provide:
        - Score (0.0 to 1.0)
        - Strengths
        - Weaknesses
        - Specific issues found
        - Recommendations for improvement
        
        Calculate overall score as weighted average.
        """

        # Simulated evaluation
        return {
            "overall_score": 0.75,
            "criteria_scores": {
                "accuracy": 0.8,
                "completeness": 0.9,
                "consistency": 0.7,
                "compliance": 0.8,
                "clarity": 0.6,
                "actionability": 0.7,
            },
            "strengths": [
                "Complete mandatory fields",
                "Proper SWIFT formatting",
                "Valid currency and amount",
            ],
            "weaknesses": [
                "Ambiguous beneficiary information",
                "Missing intermediary details",
                "Unclear remittance information",
            ],
            "issues": [
                {
                    "field": "59",
                    "issue": "Beneficiary name incomplete",
                    "severity": "MEDIUM",
                },
                {"field": "72", "issue": "Sender info ambiguous", "severity": "LOW"},
            ],
            "recommendations": [
                "Add full beneficiary name and address",
                "Clarify sender instructions in field 72",
                "Include intermediary bank details if applicable",
            ],
        }

    async def _optimize_message(
        self, swift_message: str, evaluation: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate optimized version of SWIFT message"""

        optimization_prompt = f"""
        Optimize this SWIFT message based on evaluation feedback:
        
        ORIGINAL MESSAGE:
        {swift_message}
        
        EVALUATION FEEDBACK:
        {evaluation}
        
        Generate optimized message that addresses all issues and weaknesses.
        Preserve all correct information while fixing identified problems.
        
        Provide:
        1. Optimized SWIFT message
        2. Changes made with justifications
        3. Expected quality improvement
        4. Remaining limitations
        """

        # Simulated optimization
        optimized_message = swift_message.replace(
            ":59:ACME CORP",
            ":59:/123456789\nACME CORPORATION\n123 BUSINESS ST\nNEW YORK, NY 10001",
        )

        return {
            "optimized_message": optimized_message,
            "changes_made": [
                {
                    "field": "59",
                    "change": "Added account number and full address",
                    "justification": "Improves clarity and actionability",
                }
            ],
            "expected_improvement": 0.15,
            "remaining_limitations": [
                "Field 72 still somewhat ambiguous",
                "Could benefit from more detailed remittance info",
            ],
        }

    def _generate_optimization_summary(
        self, iterations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate summary of optimization process"""
        if not iterations:
            return {}

        first_iteration = iterations[0]
        last_iteration = iterations[-1]

        initial_quality = first_iteration.get("quality_score", 0.0)
        final_quality = last_iteration.get("quality_score", 0.0)

        all_issues = []
        all_fixes = []

        for iteration in iterations:
            evaluation = iteration.get("evaluation", {})
            optimization = iteration.get("optimization", {})

            if evaluation:
                all_issues.extend(evaluation.get("issues", []))

            if optimization and isinstance(optimization, dict):
                all_fixes.extend(optimization.get("changes_made", []))

        return {
            "iterations_performed": len(iterations),
            "initial_quality": initial_quality,
            "final_quality": final_quality,
            "quality_improvement": final_quality - initial_quality,
            "total_issues_identified": len(all_issues),
            "total_fixes_applied": len(all_fixes),
            "most_common_issue": self._find_most_common_issue(all_issues),
            "most_impactful_fix": self._find_most_impactful_fix(all_fixes),
        }

    def _find_most_common_issue(self, issues: List[Dict[str, Any]]) -> Optional[str]:
        """Find the most common issue"""
        if not issues:
            return None

        field_counts = {}
        for issue in issues:
            field = issue.get("field", "unknown")
            field_counts[field] = field_counts.get(field, 0) + 1

        most_common = max(field_counts.items(), key=lambda x: x[1], default=(None, 0))
        return most_common[0] if most_common[0] else None

    def _find_most_impactful_fix(self, fixes: List[Dict[str, Any]]) -> Optional[str]:
        """Find the most impactful fix"""
        if not fixes:
            return None

        # Simple heuristic: fixes with "clarity" or "completeness" in justification
        impactful_keywords = ["clarity", "completeness", "accuracy", "compliance"]

        for fix in fixes:
            justification = fix.get("justification", "").lower()
            if any(keyword in justification for keyword in impactful_keywords):
                return fix.get("field", "unknown")

        return fixes[0].get("field", "unknown") if fixes else None

    async def optimize_transaction_decision(
        self, transaction_data: Dict[str, Any], initial_decision: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Optimize transaction decision through iterative evaluation"""

        iterations = []
        current_decision = initial_decision
        current_confidence = initial_decision.get("confidence", 0.0)

        for iteration in range(self.max_iterations):
            # Evaluate decision quality
            evaluation = await self._evaluate_decision(
                current_decision, transaction_data
            )

            # Check if decision is optimal
            if evaluation.get("is_optimal", False):
                break

            # Generate improved decision
            optimization = await self._optimize_decision(
                current_decision, evaluation, transaction_data
            )

            current_decision = optimization.get("optimized_decision", current_decision)
            current_confidence = current_decision.get("confidence", current_confidence)

            iterations.append(
                {
                    "iteration": iteration + 1,
                    "evaluation": evaluation,
                    "optimization": optimization,
                    "decision": current_decision,
                    "confidence": current_confidence,
                }
            )

        return {
            "final_decision": current_decision,
            "iterations": iterations,
            "final_confidence": current_confidence,
            "improvement_achieved": current_confidence
            - initial_decision.get("confidence", 0.0),
        }

    async def _evaluate_decision(
        self, decision: Dict[str, Any], transaction_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Evaluate decision quality"""
        evaluation_prompt = f"""
        Evaluate transaction decision quality:
        
        TRANSACTION:
        {transaction_data}
        
        DECISION:
        {decision}
        
        Evaluate:
        1. Decision consistency with transaction details
        2. Risk assessment accuracy
        3. Regulatory compliance
        4. Business impact consideration
        5. Actionability of recommendations
        6. Confidence justification
        
        Provide detailed evaluation with improvement suggestions.
        """

        # Simulated evaluation
        return {
            "overall_score": 0.8,
            "strengths": ["Comprehensive risk assessment", "Clear recommendations"],
            "weaknesses": [
                "Limited consideration of business impact",
                "Vague escalation path",
            ],
            "is_optimal": False,
            "improvement_suggestions": [
                "Add specific business impact analysis",
                "Define clear escalation procedures",
                "Include customer relationship considerations",
            ],
        }

    async def _optimize_decision(
        self,
        decision: Dict[str, Any],
        evaluation: Dict[str, Any],
        transaction_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Optimize decision based on evaluation"""
        optimization_prompt = f"""
        Optimize transaction decision based on evaluation:
        
        ORIGINAL DECISION:
        {decision}
        
        EVALUATION:
        {evaluation}
        
        TRANSACTION:
        {transaction_data}
        
        Generate optimized decision that addresses all weaknesses
        while preserving strengths.
        """

        # Simulated optimization
        optimized_decision = decision.copy()
        optimized_decision["confidence"] = min(
            1.0, decision.get("confidence", 0.0) + 0.1
        )
        optimized_decision["improvements"] = evaluation.get(
            "improvement_suggestions", []
        )

        return {
            "optimized_decision": optimized_decision,
            "improvements_made": evaluation.get("improvement_suggestions", [])[:2],
            "expected_impact": "Higher confidence and better business alignment",
        }
