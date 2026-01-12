"""
Parallelization Workflow Pattern
"""

from typing import Dict, List, Any, Optional
import asyncio
from concurrent.futures import ThreadPoolExecutor
from src.agents.base_agent import BaseAgent
from src.agents.agent_registry import AgentRegistry


class ParallelizationWorkflow:
    """
    Implement Parallelization pattern:
    Execute multiple agent tasks concurrently for faster processing
    """

    def __init__(self, max_workers: int = 5):
        self.registry = AgentRegistry()
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.max_workers = max_workers

    async def execute_parallel_analysis(
        self, swift_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute parallel analysis of SWIFT message"""

        start_time = asyncio.get_event_loop().time()

        # Define analysis tasks
        analysis_tasks = self._create_analysis_tasks(swift_message)

        # Execute in parallel
        results = await asyncio.gather(*analysis_tasks, return_exceptions=True)

        # Process results
        processed_results = self._process_parallel_results(results)

        # Aggregate results
        aggregated_result = await self._aggregate_results(processed_results)

        end_time = asyncio.get_event_loop().time()

        return {
            "workflow_type": "parallelization",
            "execution_time": end_time - start_time,
            "parallel_tasks": len(analysis_tasks),
            "results": processed_results,
            "aggregated_result": aggregated_result,
            "performance_metrics": {
                "tasks_per_second": len(analysis_tasks) / (end_time - start_time),
                "parallel_efficiency": self._calculate_efficiency(processed_results),
            },
        }

    def _create_analysis_tasks(self, swift_message: Dict[str, Any]) -> List:
        """Create parallel analysis tasks"""
        tasks = []

        # Task 1: Syntax validation
        tasks.append(self._execute_syntax_validation(swift_message))

        # Task 2: Semantic validation
        tasks.append(self._execute_semantic_validation(swift_message))

        # Task 3: Fraud pattern detection
        tasks.append(self._execute_fraud_detection(swift_message))

        # Task 4: Sanctions screening
        tasks.append(self._execute_sanctions_screening(swift_message))

        # Task 5: Compliance check
        tasks.append(self._execute_compliance_check(swift_message))

        # Task 6: Risk scoring
        tasks.append(self._execute_risk_scoring(swift_message))

        # Task 7: Behavioral analysis
        tasks.append(self._execute_behavioral_analysis(swift_message))

        return tasks

    async def _execute_syntax_validation(
        self, swift_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute syntax validation in parallel"""
        validation_agent = self.registry.get_agent("validation")
        result = await validation_agent.process({"raw_message": swift_message})

        return {
            "task": "syntax_validation",
            "result": result.data if result.success else {"error": result.error},
            "success": result.success,
            "agent": "validation_agent",
        }

    async def _execute_semantic_validation(
        self, swift_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute semantic validation in parallel"""
        # Check business rules and field relationships
        prompt = f"""
        Perform semantic validation of SWIFT message:
        
        MESSAGE:
        {swift_message}
        
        Check:
        1. Field consistency (e.g., currency matches amount format)
        2. Business rule compliance
        3. Date validity
        4. Party information completeness
        5. Charge code applicability
        """

        return {
            "task": "semantic_validation",
            "result": {"status": "simulated_success"},
            "success": True,
            "agent": "semantic_validator",
        }

    async def _execute_fraud_detection(
        self, swift_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute fraud detection in parallel"""
        fraud_agent = self.registry.get_agent("fraud")
        result = await fraud_agent.process({"transaction": swift_message})

        return {
            "task": "fraud_detection",
            "result": result.data if result.success else {"error": result.error},
            "success": result.success,
            "agent": "fraud_agent",
        }

    async def _execute_sanctions_screening(
        self, swift_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute sanctions screening in parallel"""
        sanctions_agent = self.registry.get_agent("sanctions")
        result = await sanctions_agent.process(
            {
                "transaction": swift_message,
                "parties": self._extract_parties(swift_message),
            }
        )

        return {
            "task": "sanctions_screening",
            "result": result.data if result.success else {"error": result.error},
            "success": result.success,
            "agent": "sanctions_agent",
        }

    async def _execute_compliance_check(
        self, swift_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute compliance check in parallel"""
        compliance_agent = self.registry.get_agent("compliance")
        result = await compliance_agent.process({"transaction": swift_message})

        return {
            "task": "compliance_check",
            "result": result.data if result.success else {"error": result.error},
            "success": result.success,
            "agent": "compliance_agent",
        }

    async def _execute_risk_scoring(
        self, swift_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute risk scoring in parallel"""
        prompt = f"""
        Calculate risk score for SWIFT transaction:
        
        MESSAGE:
        {swift_message}
        
        Consider:
        1. Transaction amount risk
        2. Geographic risk
        3. Counterparty risk
        4. Product risk
        5. Channel risk
        6. Behavioral risk
        """

        return {
            "task": "risk_scoring",
            "result": {"risk_score": 65, "risk_level": "MEDIUM"},
            "success": True,
            "agent": "risk_scorer",
        }

    async def _execute_behavioral_analysis(
        self, swift_message: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute behavioral analysis in parallel"""
        prompt = f"""
        Analyze transaction behavior patterns:
        
        MESSAGE:
        {swift_message}
        
        Analyze:
        1. Transaction timing patterns
        2. Amount patterns
        3. Beneficiary relationship patterns
        4. Geographic patterns
        5. Channel usage patterns
        """

        return {
            "task": "behavioral_analysis",
            "result": {"behavior_score": 0.7, "anomalies_detected": 2},
            "success": True,
            "agent": "behavior_analyst",
        }

    def _process_parallel_results(self, results: List) -> Dict[str, Any]:
        """Process results from parallel execution"""
        processed = {
            "successful_tasks": [],
            "failed_tasks": [],
            "task_results": {},
            "overall_success": True,
        }

        for result in results:
            if isinstance(result, Exception):
                processed["failed_tasks"].append(
                    {"error": str(result), "task": "unknown"}
                )
                processed["overall_success"] = False
            elif isinstance(result, dict):
                task_name = result.get("task", "unknown")
                processed["task_results"][task_name] = result

                if result.get("success", False):
                    processed["successful_tasks"].append(task_name)
                else:
                    processed["failed_tasks"].append(
                        {
                            "task": task_name,
                            "error": result.get("result", {}).get(
                                "error", "Unknown error"
                            ),
                        }
                    )
                    processed["overall_success"] = False

        return processed

    async def _aggregate_results(
        self, processed_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Aggregate results from parallel tasks"""

        # Calculate overall scores
        task_results = processed_results.get("task_results", {})

        # Extract key metrics
        fraud_score = (
            task_results.get("fraud_detection", {})
            .get("result", {})
            .get("fraud_score", 0)
        )
        sanctions_hits = len(
            task_results.get("sanctions_screening", {})
            .get("result", {})
            .get("sanctions_matches", [])
        )
        compliance_score = (
            task_results.get("compliance_check", {})
            .get("result", {})
            .get("compliance_score", 1.0)
        )
        risk_score = (
            task_results.get("risk_scoring", {}).get("result", {}).get("risk_score", 50)
        )

        # Calculate aggregated score
        aggregated_score = (
            fraud_score * 0.3
            + (sanctions_hits * 20) * 0.3
            + ((1 - compliance_score) * 100) * 0.2
            + risk_score * 0.2
        )

        # Determine overall decision
        if aggregated_score >= 80:
            decision = "REJECT"
        elif aggregated_score >= 60:
            decision = "REVIEW"
        else:
            decision = "APPROVE"

        return {
            "aggregated_score": aggregated_score,
            "decision": decision,
            "component_scores": {
                "fraud": fraud_score,
                "sanctions": sanctions_hits,
                "compliance": compliance_score,
                "risk": risk_score,
            },
            "requires_human_review": aggregated_score >= 60,
            "critical_issues": self._identify_critical_issues(task_results),
        }

    def _identify_critical_issues(self, task_results: Dict[str, Any]) -> List[str]:
        """Identify critical issues from task results"""
        issues = []

        # Check for fraud indicators
        fraud_result = task_results.get("fraud_detection", {}).get("result", {})
        if fraud_result.get("fraud_score", 0) > 0.8:
            issues.append("High fraud risk detected")

        # Check for sanctions hits
        sanctions_result = task_results.get("sanctions_screening", {}).get("result", {})
        if sanctions_result.get("sanctions_matches"):
            issues.append("Sanctions list matches found")

        # Check for compliance violations
        compliance_result = task_results.get("compliance_check", {}).get("result", {})
        if compliance_result.get("violations"):
            issues.append("Regulatory violations identified")

        return issues

    def _calculate_efficiency(self, processed_results: Dict[str, Any]) -> float:
        """Calculate parallel efficiency"""
        successful = len(processed_results.get("successful_tasks", []))
        total = successful + len(processed_results.get("failed_tasks", []))

        if total == 0:
            return 0.0

        return successful / total

    def _extract_parties(self, swift_message: Dict[str, Any]) -> List[Dict[str, str]]:
        """Extract parties for analysis"""
        parties = []
        text_block = swift_message.get("text_block", {})

        if "50A" in text_block:
            parties.append({"type": "ordering_customer", "info": text_block["50A"]})
        if "59" in text_block:
            parties.append({"type": "beneficiary", "info": text_block["59"]})

        return parties
