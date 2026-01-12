"""
Orchestrator-Workers Workflow Pattern
"""

from typing import Dict, List, Any, Optional
import asyncio
from enum import Enum
from src.agents.base_agent import BaseAgent
from src.agents.agent_registry import AgentRegistry


class WorkerType(Enum):
    """Types of worker agents"""

    PARSER = "parser"
    VALIDATOR = "validator"
    FRAUD_ANALYST = "fraud_analyst"
    SANCTIONS_EXPERT = "sanctions_expert"
    COMPLIANCE_OFFICER = "compliance_officer"
    RISK_ANALYST = "risk_analyst"
    REPORT_GENERATOR = "report_generator"


class TaskPriority(Enum):
    """Task priorities"""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class OrchestratorWorkersWorkflow:
    """
    Implement Orchestrator-Workers pattern:
    Central agent dynamically plans, delegates, and synthesizes work of specialized workers
    """

    def __init__(self, max_workers: int = 10):
        self.registry = AgentRegistry()
        self.workers = {}
        self.task_queue = asyncio.Queue()
        self.worker_pool = []
        self.max_workers = max_workers
        self._initialize_workers()

    def _initialize_workers(self):
        """Initialize worker agents"""
        self.workers = {
            WorkerType.PARSER: {
                "agent": self.registry.get_agent("validation"),
                "capacity": 5,
                "specialization": "SWIFT message parsing",
            },
            WorkerType.VALIDATOR: {
                "agent": self.registry.get_agent("validation"),
                "capacity": 3,
                "specialization": "Message validation",
            },
            WorkerType.FRAUD_ANALYST: {
                "agent": self.registry.get_agent("fraud"),
                "capacity": 4,
                "specialization": "Fraud detection",
            },
            WorkerType.SANCTIONS_EXPERT: {
                "agent": self.registry.get_agent("sanctions"),
                "capacity": 2,
                "specialization": "Sanctions screening",
            },
            WorkerType.COMPLIANCE_OFFICER: {
                "agent": self.registry.get_agent("compliance"),
                "capacity": 3,
                "specialization": "Regulatory compliance",
            },
        }

    async def orchestrate_processing(
        self, swift_messages: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Orchestrate processing of multiple SWIFT messages"""

        orchestrator_plan = await self._create_processing_plan(swift_messages)

        # Distribute tasks to workers
        worker_tasks = self._distribute_tasks(orchestrator_plan)

        # Execute tasks
        task_results = await self._execute_worker_tasks(worker_tasks)

        # Synthesize results
        synthesized_result = await self._synthesize_results(
            task_results, orchestrator_plan
        )

        return {
            "workflow_type": "orchestrator_workers",
            "orchestrator_plan": orchestrator_plan,
            "worker_tasks": worker_tasks,
            "task_results": task_results,
            "synthesized_result": synthesized_result,
            "performance_metrics": self._calculate_performance_metrics(task_results),
        }

    async def _create_processing_plan(
        self, swift_messages: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Create processing plan as orchestrator"""

        plan_prompt = f"""
        Create optimal processing plan for {len(swift_messages)} SWIFT messages.
        
        MESSAGES SUMMARY:
        {self._summarize_messages(swift_messages)}
        
        Create plan that:
        1. Prioritizes urgent/high-risk messages
        2. Allocates appropriate workers based on message complexity
        3. Optimizes for throughput and quality
        4. Balances worker workloads
        5. Includes contingency for failures
        
        Provide detailed plan with:
        - Message prioritization
        - Worker assignments
        - Expected timelines
        - Quality checkpoints
        - Risk mitigation strategies
        """

        # Simulated planning
        plan = {
            "total_messages": len(swift_messages),
            "prioritized_messages": self._prioritize_messages(swift_messages),
            "worker_assignments": {},
            "processing_stages": [
                {"stage": "parsing", "workers": [WorkerType.PARSER], "batch_size": 10},
                {
                    "stage": "validation",
                    "workers": [WorkerType.VALIDATOR],
                    "batch_size": 5,
                },
                {
                    "stage": "analysis",
                    "workers": [
                        WorkerType.FRAUD_ANALYST,
                        WorkerType.SANCTIONS_EXPERT,
                        WorkerType.COMPLIANCE_OFFICER,
                    ],
                    "parallel": True,
                },
                {"stage": "synthesis", "workers": ["orchestrator"], "batch_size": 1},
            ],
            "quality_gates": [
                {"stage": "after_parsing", "quality_threshold": 0.8},
                {"stage": "after_validation", "quality_threshold": 0.9},
                {"stage": "final", "quality_threshold": 0.95},
            ],
            "estimated_timeline": f"{len(swift_messages) * 0.5} seconds",
        }

        return plan

    def _summarize_messages(self, swift_messages: List[Dict[str, Any]]) -> str:
        """Create summary of messages for planning"""
        message_types = {}
        priorities = {}
        amounts = []

        for msg in swift_messages:
            msg_type = msg.get("message_type", "unknown")
            message_types[msg_type] = message_types.get(msg_type, 0) + 1

            priority = msg.get("message_priority", "N")
            priorities[priority] = priorities.get(priority, 0) + 1

            # Extract amount if available
            amount = self._extract_amount(msg)
            if amount:
                amounts.append(amount)

        summary = f"""
        Message Types: {message_types}
        Priorities: {priorities}
        Total Messages: {len(swift_messages)}
        Average Amount: {sum(amounts)/len(amounts) if amounts else 0}
        Max Amount: {max(amounts) if amounts else 0}
        Min Amount: {min(amounts) if amounts else 0}
        """

        return summary

    def _prioritize_messages(
        self, swift_messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Prioritize messages for processing"""
        prioritized = []

        for msg in swift_messages:
            priority_score = 0

            # Urgent messages first
            if msg.get("message_priority") in ["U", "S"]:
                priority_score += 100

            # High-value transactions
            amount = self._extract_amount(msg)
            if amount and amount >= 100000:
                priority_score += 50

            # High-risk message types
            if msg.get("message_type") in ["103", "202"]:
                priority_score += 30

            # High-risk countries
            if self._is_high_risk_country(msg):
                priority_score += 40

            prioritized.append(
                {
                    "message": msg,
                    "priority_score": priority_score,
                    "assigned_priority": self._score_to_priority(priority_score),
                }
            )

        # Sort by priority score (descending)
        prioritized.sort(key=lambda x: x["priority_score"], reverse=True)

        return prioritized

    def _extract_amount(self, swift_message: Dict[str, Any]) -> Optional[float]:
        """Extract amount from message"""
        text_block = swift_message.get("text_block", {})
        if "32A" in text_block:
            try:
                amount_str = text_block["32A"][9:].replace(",", "")
                return float(amount_str)
            except:
                return None
        return None

    def _is_high_risk_country(self, swift_message: Dict[str, Any]) -> bool:
        """Check if message involves high-risk country"""
        # Simplified check
        high_risk_countries = ["IR", "KP", "SY", "VE", "ZW"]

        # Check sender BIC country code (positions 5-6)
        sender_bic = swift_message.get("sender_bic", "")
        if len(sender_bic) >= 6:
            country_code = sender_bic[4:6]
            if country_code in high_risk_countries:
                return True

        # Check receiver BIC country code
        receiver_bic = swift_message.get("receiver_bic", "")
        if len(receiver_bic) >= 6:
            country_code = receiver_bic[4:6]
            if country_code in high_risk_countries:
                return True

        return False

    def _score_to_priority(self, score: int) -> TaskPriority:
        """Convert score to priority level"""
        if score >= 100:
            return TaskPriority.CRITICAL
        elif score >= 70:
            return TaskPriority.HIGH
        elif score >= 40:
            return TaskPriority.MEDIUM
        else:
            return TaskPriority.LOW

    def _distribute_tasks(
        self, plan: Dict[str, Any]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Distribute tasks to workers based on plan"""
        tasks = {worker_type.value: [] for worker_type in WorkerType}

        prioritized_messages = plan.get("prioritized_messages", [])

        for i, item in enumerate(prioritized_messages):
            message = item["message"]
            priority = item["assigned_priority"]

            # Create parsing task
            tasks[WorkerType.PARSER.value].append(
                {
                    "task_id": f"parse_{i}",
                    "message": message,
                    "priority": priority,
                    "stage": "parsing",
                }
            )

            # Create analysis tasks (will be executed after parsing)
            if message.get("message_type") in ["103", "202"]:
                tasks[WorkerType.FRAUD_ANALYST.value].append(
                    {
                        "task_id": f"fraud_{i}",
                        "message": message,
                        "priority": priority,
                        "stage": "analysis",
                        "depends_on": f"parse_{i}",
                    }
                )

                tasks[WorkerType.SANCTIONS_EXPERT.value].append(
                    {
                        "task_id": f"sanctions_{i}",
                        "message": message,
                        "priority": priority,
                        "stage": "analysis",
                        "depends_on": f"parse_{i}",
                    }
                )

                tasks[WorkerType.COMPLIANCE_OFFICER.value].append(
                    {
                        "task_id": f"compliance_{i}",
                        "message": message,
                        "priority": priority,
                        "stage": "analysis",
                        "depends_on": f"parse_{i}",
                    }
                )

        return tasks

    async def _execute_worker_tasks(
        self, worker_tasks: Dict[str, List[Dict[str, Any]]]
    ) -> Dict[str, Any]:
        """Execute tasks using worker agents"""
        results = {}

        # Execute tasks for each worker type
        for worker_type_str, tasks in worker_tasks.items():
            if not tasks:
                continue

            worker_type = WorkerType(worker_type_str)
            worker_info = self.workers.get(worker_type)

            if not worker_info:
                continue

            worker_results = []

            # Execute tasks in batches based on worker capacity
            batch_size = worker_info["capacity"]
            for i in range(0, len(tasks), batch_size):
                batch = tasks[i : i + batch_size]

                # Execute batch tasks
                batch_results = await self._execute_task_batch(
                    worker_info["agent"], batch, worker_type
                )
                worker_results.extend(batch_results)

            results[worker_type.value] = worker_results

        return results

    async def _execute_task_batch(
        self, agent: BaseAgent, tasks: List[Dict[str, Any]], worker_type: WorkerType
    ) -> List[Dict[str, Any]]:
        """Execute a batch of tasks with a worker agent"""
        results = []

        # Create tasks for async execution
        coroutines = []
        for task in tasks:
            if worker_type == WorkerType.PARSER or worker_type == WorkerType.VALIDATOR:
                coro = agent.process({"raw_message": task["message"]})
            else:
                coro = agent.process({"transaction": task["message"]})
            coroutines.append(coro)

        # Execute in parallel
        batch_results = await asyncio.gather(*coroutines, return_exceptions=True)

        # Process results
        for task, result in zip(tasks, batch_results):
            if isinstance(result, Exception):
                task_result = {
                    "task_id": task["task_id"],
                    "success": False,
                    "error": str(result),
                    "worker": worker_type.value,
                }
            else:
                task_result = {
                    "task_id": task["task_id"],
                    "success": result.success,
                    "result": (
                        result.data if result.success else {"error": result.error}
                    ),
                    "processing_time": result.processing_time,
                    "worker": worker_type.value,
                }

            results.append(task_result)

        return results

    async def _synthesize_results(
        self, task_results: Dict[str, Any], plan: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Synthesize results from all workers"""

        synthesis_prompt = f"""
        Synthesize results from multi-agent processing of SWIFT messages.
        
        PROCESSING PLAN:
        {plan}
        
        WORKER RESULTS:
        {task_results}
        
        Create comprehensive synthesis including:
        1. Overall processing status
        2. Quality assessment
        3. Risk summary
        4. Exception handling report
        5. Performance analysis
        6. Recommendations for process improvement
        
        Focus on actionable insights and decision support.
        """

        # Calculate overall metrics
        total_tasks = 0
        successful_tasks = 0
        total_processing_time = 0

        for worker_results in task_results.values():
            for result in worker_results:
                total_tasks += 1
                if result.get("success", False):
                    successful_tasks += 1
                total_processing_time += result.get("processing_time", 0)

        # Extract key findings
        key_findings = self._extract_key_findings(task_results)

        # Generate recommendations
        recommendations = self._generate_recommendations(task_results, plan)

        return {
            "synthesis_summary": {
                "total_messages_processed": plan.get("total_messages", 0),
                "total_tasks_executed": total_tasks,
                "success_rate": (
                    successful_tasks / total_tasks if total_tasks > 0 else 0
                ),
                "average_processing_time": (
                    total_processing_time / total_tasks if total_tasks > 0 else 0
                ),
                "overall_quality_score": self._calculate_overall_quality(task_results),
            },
            "key_findings": key_findings,
            "risk_assessment": self._assemble_risk_assessment(task_results),
            "exception_report": self._generate_exception_report(task_results),
            "recommendations": recommendations,
            "next_steps": [
                "Review high-risk transactions",
                "Update monitoring rules based on findings",
                "Optimize worker allocation for future batches",
            ],
        }

    def _extract_key_findings(self, task_results: Dict[str, Any]) -> List[str]:
        """Extract key findings from task results"""
        findings = []

        # Check for fraud findings
        fraud_results = task_results.get(WorkerType.FRAUD_ANALYST.value, [])
        for result in fraud_results:
            if (
                result.get("success")
                and result.get("result", {}).get("fraud_score", 0) > 0.7
            ):
                findings.append(f"High fraud risk detected in transaction")

        # Check for sanctions hits
        sanctions_results = task_results.get(WorkerType.SANCTIONS_EXPERT.value, [])
        for result in sanctions_results:
            if result.get("success") and result.get("result", {}).get(
                "sanctions_matches"
            ):
                findings.append("Sanctions list matches found")

        # Check for compliance violations
        compliance_results = task_results.get(WorkerType.COMPLIANCE_OFFICER.value, [])
        for result in compliance_results:
            if result.get("success") and result.get("result", {}).get("violations"):
                findings.append("Regulatory compliance violations identified")

        return findings

    def _assemble_risk_assessment(self, task_results: Dict[str, Any]) -> Dict[str, Any]:
        """Assemble overall risk assessment"""
        risk_scores = []

        for worker_type, results in task_results.items():
            for result in results:
                if result.get("success") and result.get("result"):
                    # Extract risk score based on worker type
                    if worker_type == WorkerType.FRAUD_ANALYST.value:
                        risk_scores.append(result["result"].get("fraud_score", 0) * 100)
                    elif worker_type == WorkerType.COMPLIANCE_OFFICER.value:
                        compliance_score = result["result"].get("compliance_score", 1.0)
                        risk_scores.append((1 - compliance_score) * 100)

        if risk_scores:
            avg_risk = sum(risk_scores) / len(risk_scores)
            max_risk = max(risk_scores)
            min_risk = min(risk_scores)
        else:
            avg_risk = max_risk = min_risk = 0

        return {
            "average_risk_score": avg_risk,
            "maximum_risk_score": max_risk,
            "minimum_risk_score": min_risk,
            "risk_distribution": self._categorize_risk_scores(risk_scores),
            "overall_risk_level": self._determine_risk_level(avg_risk),
        }

    def _categorize_risk_scores(self, risk_scores: List[float]) -> Dict[str, int]:
        """Categorize risk scores"""
        categories = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}

        for score in risk_scores:
            if score >= 80:
                categories["CRITICAL"] += 1
            elif score >= 60:
                categories["HIGH"] += 1
            elif score >= 40:
                categories["MEDIUM"] += 1
            else:
                categories["LOW"] += 1

        return categories

    def _determine_risk_level(self, avg_risk: float) -> str:
        """Determine overall risk level"""
        if avg_risk >= 80:
            return "CRITICAL"
        elif avg_risk >= 60:
            return "HIGH"
        elif avg_risk >= 40:
            return "MEDIUM"
        else:
            return "LOW"

    def _generate_exception_report(
        self, task_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate exception report"""
        exceptions = []

        for worker_type, results in task_results.items():
            for result in results:
                if not result.get("success", False):
                    exceptions.append(
                        {
                            "worker": worker_type,
                            "task_id": result.get("task_id", "unknown"),
                            "error": result.get("error", "Unknown error"),
                            "timestamp": "simulated",
                        }
                    )

        return {
            "total_exceptions": len(exceptions),
            "exceptions_by_worker": self._group_exceptions_by_worker(exceptions),
            "common_error_patterns": self._identify_error_patterns(exceptions),
            "resolution_recommendations": self._generate_exception_resolutions(
                exceptions
            ),
        }

    def _group_exceptions_by_worker(
        self, exceptions: List[Dict[str, Any]]
    ) -> Dict[str, int]:
        """Group exceptions by worker type"""
        groups = {}
        for exc in exceptions:
            worker = exc.get("worker", "unknown")
            groups[worker] = groups.get(worker, 0) + 1
        return groups

    def _identify_error_patterns(self, exceptions: List[Dict[str, Any]]) -> List[str]:
        """Identify common error patterns"""
        error_messages = [exc.get("error", "") for exc in exceptions]

        patterns = []
        if any("timeout" in err.lower() for err in error_messages):
            patterns.append("Timeout errors - consider increasing timeout settings")
        if any("connection" in err.lower() for err in error_messages):
            patterns.append("Connection errors - check network connectivity")
        if any("validation" in err.lower() for err in error_messages):
            patterns.append("Validation errors - review message formats")

        return patterns

    def _generate_exception_resolutions(
        self, exceptions: List[Dict[str, Any]]
    ) -> List[str]:
        """Generate resolution recommendations for exceptions"""
        resolutions = []

        if len(exceptions) > 0:
            resolutions.append(f"Review and retry {len(exceptions)} failed tasks")

        timeout_count = sum(
            1 for exc in exceptions if "timeout" in exc.get("error", "").lower()
        )
        if timeout_count > 0:
            resolutions.append(
                f"Adjust timeout settings for {timeout_count} timeout-prone tasks"
            )

        return resolutions

    def _calculate_overall_quality(self, task_results: Dict[str, Any]) -> float:
        """Calculate overall quality score"""
        quality_scores = []

        for worker_type, results in task_results.items():
            for result in results:
                if result.get("success", False):
                    # Different quality metrics per worker type
                    if worker_type == WorkerType.VALIDATOR.value:
                        if result.get("result", {}).get("is_valid", False):
                            quality_scores.append(1.0)
                        else:
                            quality_scores.append(0.5)
                    else:
                        # Default quality score for successful tasks
                        quality_scores.append(0.9)
                else:
                    quality_scores.append(0.1)

        return sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    def _generate_recommendations(
        self, task_results: Dict[str, Any], plan: Dict[str, Any]
    ) -> List[str]:
        """Generate recommendations based on processing results"""
        recommendations = []

        # Check worker utilization
        for worker_type, results in task_results.items():
            if len(results) == 0:
                recommendations.append(f"Consider reducing {worker_type} capacity")

        # Check error rates
        total_tasks = sum(len(results) for results in task_results.values())
        failed_tasks = sum(
            1
            for results in task_results.values()
            for result in results
            if not result.get("success", False)
        )

        if failed_tasks / total_tasks > 0.1:
            recommendations.append(
                "High failure rate - review error patterns and retry logic"
            )

        # Check processing time
        processing_times = [
            result.get("processing_time", 0)
            for results in task_results.values()
            for result in results
        ]

        if processing_times:
            avg_time = sum(processing_times) / len(processing_times)
            if avg_time > 5:  # seconds
                recommendations.append(
                    f"High average processing time ({avg_time:.2f}s) - optimize worker performance"
                )

        return recommendations

    def _calculate_performance_metrics(
        self, task_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate performance metrics"""
        metrics = {
            "total_tasks": 0,
            "successful_tasks": 0,
            "failed_tasks": 0,
            "total_processing_time": 0,
            "tasks_by_worker": {},
            "success_rate_by_worker": {},
        }

        for worker_type, results in task_results.items():
            worker_metrics = {
                "total": len(results),
                "successful": sum(1 for r in results if r.get("success", False)),
                "failed": sum(1 for r in results if not r.get("success", False)),
                "total_time": sum(r.get("processing_time", 0) for r in results),
            }

            metrics["tasks_by_worker"][worker_type] = worker_metrics
            metrics["total_tasks"] += worker_metrics["total"]
            metrics["successful_tasks"] += worker_metrics["successful"]
            metrics["failed_tasks"] += worker_metrics["failed"]
            metrics["total_processing_time"] += worker_metrics["total_time"]

            if worker_metrics["total"] > 0:
                metrics["success_rate_by_worker"][worker_type] = (
                    worker_metrics["successful"] / worker_metrics["total"]
                )

        if metrics["total_tasks"] > 0:
            metrics["overall_success_rate"] = (
                metrics["successful_tasks"] / metrics["total_tasks"]
            )
            metrics["average_processing_time"] = (
                metrics["total_processing_time"] / metrics["total_tasks"]
            )
        else:
            metrics["overall_success_rate"] = 0
            metrics["average_processing_time"] = 0

        return metrics
