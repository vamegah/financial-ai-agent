# src/evaluation/evaluator.py
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
import json
import asyncio
from enum import Enum


class EvaluationMetric(str, Enum):
    ACCURACY = "accuracy"
    RELEVANCE = "relevance"
    COMPLETENESS = "completeness"
    COHERENCE = "coherence"
    CONFIDENCE = "confidence"
    RESPONSE_TIME = "response_time"
    TOOL_USAGE = "tool_usage"
    COST_EFFECTIVENESS = "cost_effectiveness"


@dataclass
class EvaluationResult:
    """Result of a single evaluation"""

    metric: EvaluationMetric
    value: float
    min_score: float = 0.0
    max_score: float = 10.0
    weight: float = 1.0
    explanation: str = ""
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def normalized_score(self) -> float:
        """Normalize score to 0-1 range"""
        return (self.value - self.min_score) / (self.max_score - self.min_score)

    @property
    def weighted_score(self) -> float:
        """Calculate weighted score"""
        return self.normalized_score * self.weight


@dataclass
class TestCase:
    """Test case for evaluation"""

    id: str
    input: str
    expected_output: Optional[Any] = None
    context: Optional[Dict[str, Any]] = None
    category: str = "general"
    difficulty: str = "medium"
    max_response_time: float = 30.0  # seconds

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "input": self.input,
            "expected_output": self.expected_output,
            "context": self.context,
            "category": self.category,
            "difficulty": self.difficulty,
        }


class AgentEvaluator:
    """Evaluator for agent performance"""

    def __init__(self, agent):
        self.agent = agent
        self.metrics_registry: Dict[EvaluationMetric, Callable] = {}
        self.test_cases: List[TestCase] = []

        # Register default metrics
        self._register_default_metrics()

    def _register_default_metrics(self):
        """Register default evaluation metrics"""
        self.metrics_registry[EvaluationMetric.ACCURACY] = self.evaluate_accuracy
        self.metrics_registry[EvaluationMetric.RELEVANCE] = self.evaluate_relevance
        self.metrics_registry[
            EvaluationMetric.COMPLETENESS
        ] = self.evaluate_completeness
        self.metrics_registry[
            EvaluationMetric.RESPONSE_TIME
        ] = self.evaluate_response_time

    def add_test_case(self, test_case: TestCase):
        """Add a test case"""
        self.test_cases.append(test_case)

    def load_test_cases_from_file(self, file_path: str):
        """Load test cases from JSON file"""
        with open(file_path, "r") as f:
            data = json.load(f)

        for item in data:
            test_case = TestCase(
                id=item.get("id", str(len(self.test_cases))),
                input=item["input"],
                expected_output=item.get("expected_output"),
                context=item.get("context"),
                category=item.get("category", "general"),
                difficulty=item.get("difficulty", "medium"),
            )
            self.add_test_case(test_case)

    async def evaluate_single(
        self, test_case: TestCase, metrics: List[EvaluationMetric] = None
    ) -> Dict[str, Any]:
        """Evaluate agent on a single test case"""

        if metrics is None:
            metrics = list(self.metrics_registry.keys())

        results = []
        agent_response = None
        processing_time = None

        try:
            # Run agent on test case
            start_time = datetime.now()

            # Prepare agent message
            message = {
                "id": test_case.id,
                "sender": "evaluator",
                "recipient": self.agent.name,
                "content": test_case.input,
                "metadata": {
                    "test_case": test_case.to_dict(),
                    "context": test_case.context,
                },
            }

            agent_response = await self.agent.process_message(message)
            processing_time = (datetime.now() - start_time).total_seconds()

            # Check if response time exceeded limit
            if processing_time > test_case.max_response_time:
                results.append(
                    EvaluationResult(
                        metric=EvaluationMetric.RESPONSE_TIME,
                        value=0.0,
                        explanation=f"Response time {processing_time:.2f}s exceeded limit of {test_case.max_response_time}s",
                    )
                )

            # Evaluate each metric
            for metric in metrics:
                if metric in self.metrics_registry:
                    try:
                        metric_func = self.metrics_registry[metric]
                        result = await metric_func(
                            test_case=test_case,
                            agent_response=agent_response,
                            processing_time=processing_time,
                        )
                        results.append(result)
                    except Exception as e:
                        results.append(
                            EvaluationResult(
                                metric=metric,
                                value=0.0,
                                explanation=f"Metric evaluation failed: {str(e)}",
                            )
                        )

            return {
                "test_case_id": test_case.id,
                "success": True,
                "agent_response": agent_response.content if agent_response else None,
                "processing_time": processing_time,
                "results": [r.__dict__ for r in results],
                "overall_score": self._calculate_overall_score(results),
            }

        except Exception as e:
            return {
                "test_case_id": test_case.id,
                "success": False,
                "error": str(e),
                "results": [],
                "overall_score": 0.0,
            }

    async def evaluate_batch(
        self,
        test_cases: Optional[List[TestCase]] = None,
        metrics: Optional[List[EvaluationMetric]] = None,
        parallel: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate agent on multiple test cases"""

        if test_cases is None:
            test_cases = self.test_cases

        if not test_cases:
            return {"error": "No test cases provided"}

        print(f"[TEST] Evaluating {len(test_cases)} test cases...")

        # Run evaluations
        evaluations = []

        if parallel:
            # Run in parallel
            tasks = []
            for test_case in test_cases:
                task = self.evaluate_single(test_case, metrics)
                tasks.append(task)

            evaluations = await asyncio.gather(*tasks, return_exceptions=True)

            # Filter out exceptions
            evaluations = [e for e in evaluations if not isinstance(e, Exception)]
        else:
            # Run sequentially
            for test_case in test_cases:
                result = await self.evaluate_single(test_case, metrics)
                evaluations.append(result)

        # Calculate aggregate statistics
        stats = self._calculate_aggregate_stats(evaluations)

        return {
            "total_cases": len(test_cases),
            "evaluated_cases": len(evaluations),
            "evaluations": evaluations,
            "statistics": stats,
            "timestamp": datetime.now().isoformat(),
        }

    async def evaluate_accuracy(
        self, test_case: TestCase, agent_response: Any, processing_time: float
    ) -> EvaluationResult:
        """Evaluate accuracy of response"""

        if not test_case.expected_output:
            # If no expected output, use LLM to evaluate
            return await self._evaluate_accuracy_with_llm(test_case, agent_response)

        # Simple string matching for now
        # In production, would use more sophisticated comparison
        response_text = str(agent_response.content).lower()
        expected_text = str(test_case.expected_output).lower()

        # Calculate similarity
        similarity = self._calculate_text_similarity(response_text, expected_text)

        return EvaluationResult(
            metric=EvaluationMetric.ACCURACY,
            value=similarity * 10,  # Scale to 0-10
            explanation=f"Text similarity: {similarity:.2%}",
        )

    async def evaluate_relevance(
        self, test_case: TestCase, agent_response: Any, processing_time: float
    ) -> EvaluationResult:
        """Evaluate relevance of response to query"""

        # Use LLM to evaluate relevance
        prompt = f"""
        Evaluate how relevant this response is to the original query.
        
        Query: {test_case.input}
        Response: {agent_response.content}
        
        Score from 0-10 where:
        - 10: Perfectly relevant, directly addresses the query
        - 7-9: Mostly relevant, with minor tangents
        - 4-6: Somewhat relevant, but missing key aspects
        - 1-3: Barely relevant, mostly off-topic
        - 0: Completely irrelevant
        
        Provide score and brief explanation.
        """

        messages = [
            {"role": "system", "content": "You are an evaluation assistant."},
            {"role": "user", "content": prompt},
        ]

        response = await self.agent.call_llm(messages)

        # Parse score from response
        score = self._extract_score_from_text(response["content"])

        return EvaluationResult(
            metric=EvaluationMetric.RELEVANCE,
            value=score,
            explanation=f"Relevance score: {score}/10",
        )

    async def evaluate_completeness(
        self, test_case: TestCase, agent_response: Any, processing_time: float
    ) -> EvaluationResult:
        """Evaluate completeness of response"""

        # Check if response addresses all aspects of the query
        prompt = f"""
        Evaluate how complete this response is in addressing the query.
        
        Query: {test_case.input}
        Response: {agent_response.content}
        
        Consider:
        1. Does it answer all parts of the question?
        2. Does it provide sufficient detail?
        3. Does it address implicit questions?
        
        Score from 0-10 where:
        - 10: Completely addresses all aspects
        - 7-9: Addresses most aspects, minor omissions
        - 4-6: Addresses some aspects, significant omissions
        - 1-3: Addresses few aspects, mostly incomplete
        - 0: Does not address the query
        
        Provide score and brief explanation.
        """

        messages = [
            {"role": "system", "content": "You are an evaluation assistant."},
            {"role": "user", "content": prompt},
        ]

        response = await self.agent.call_llm(messages)
        score = self._extract_score_from_text(response["content"])

        return EvaluationResult(
            metric=EvaluationMetric.COMPLETENESS,
            value=score,
            explanation=f"Completeness score: {score}/10",
        )

    async def evaluate_response_time(
        self, test_case: TestCase, agent_response: Any, processing_time: float
    ) -> EvaluationResult:
        """Evaluate response time"""

        # Score based on processing time
        # Lower time = higher score
        if processing_time < 5:
            score = 10
        elif processing_time < 10:
            score = 8
        elif processing_time < 20:
            score = 6
        elif processing_time < 30:
            score = 4
        else:
            score = 2

        return EvaluationResult(
            metric=EvaluationMetric.RESPONSE_TIME,
            value=score,
            explanation=f"Response time: {processing_time:.2f}s, score: {score}/10",
        )

    async def _evaluate_accuracy_with_llm(
        self, test_case: TestCase, agent_response: Any
    ) -> EvaluationResult:
        """Evaluate accuracy using LLM when no expected output"""

        prompt = f"""
        Evaluate the factual accuracy of this response.
        
        Query: {test_case.input}
        Response: {agent_response.content}
        
        Based on general financial knowledge, score the accuracy from 0-10 where:
        - 10: Completely accurate, all facts correct
        - 7-9: Mostly accurate, minor inaccuracies
        - 4-6: Somewhat accurate, several inaccuracies
        - 1-3: Mostly inaccurate
        - 0: Completely inaccurate
        
        Provide score and brief explanation.
        """

        messages = [
            {"role": "system", "content": "You are a financial accuracy evaluator."},
            {"role": "user", "content": prompt},
        ]

        response = await self.agent.call_llm(messages)
        score = self._extract_score_from_text(response["content"])

        return EvaluationResult(
            metric=EvaluationMetric.ACCURACY,
            value=score,
            explanation=f"LLM-evaluated accuracy: {score}/10",
        )

    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate text similarity using simple metrics"""

        # Simple word overlap
        words1 = set(text1.split())
        words2 = set(text2.split())

        if not words1 or not words2:
            return 0.0

        intersection = words1.intersection(words2)
        union = words1.union(words2)

        jaccard = len(intersection) / len(union)

        return jaccard

    def _extract_score_from_text(self, text: str) -> float:
        """Extract numerical score from text"""
        import re

        # Look for scores like "8/10", "score: 7", etc.
        patterns = [
            r"(\d+)/10",
            r"score[: ]*(\d+)",
            r"(\d+) out of 10",
            r"rating[: ]*(\d+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    score = float(match.group(1))
                    return min(max(score, 0), 10)  # Clamp to 0-10
                except:
                    continue

        # Default score if none found
        return 5.0

    def _calculate_overall_score(self, results: List[EvaluationResult]) -> float:
        """Calculate overall score from individual metric results"""

        if not results:
            return 0.0

        weighted_sum = sum(r.weighted_score for r in results)
        total_weight = sum(r.weight for r in results)

        if total_weight == 0:
            return 0.0

        overall = weighted_sum / total_weight
        return round(overall, 2)

    def _calculate_aggregate_stats(
        self, evaluations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Calculate aggregate statistics from evaluations"""

        if not evaluations:
            return {}

        successful = [e for e in evaluations if e.get("success", False)]
        failed = [e for e in evaluations if not e.get("success", False)]

        # Calculate scores
        overall_scores = [e.get("overall_score", 0) for e in successful]

        # Calculate by category
        categories = {}
        for eval_result in successful:
            test_case = next(
                (tc for tc in self.test_cases if tc.id == eval_result["test_case_id"]),
                None,
            )
            if test_case:
                category = test_case.category
                if category not in categories:
                    categories[category] = []
                categories[category].append(eval_result["overall_score"])

        # Calculate statistics
        stats = {
            "total": len(evaluations),
            "successful": len(successful),
            "failed": len(failed),
            "success_rate": len(successful) / len(evaluations) if evaluations else 0,
            "overall_score": {
                "mean": (
                    sum(overall_scores) / len(overall_scores) if overall_scores else 0
                ),
                "min": min(overall_scores) if overall_scores else 0,
                "max": max(overall_scores) if overall_scores else 0,
                "std": self._calculate_std(overall_scores) if overall_scores else 0,
            },
            "by_category": {},
        }

        for category, scores in categories.items():
            stats["by_category"][category] = {
                "count": len(scores),
                "mean": sum(scores) / len(scores),
                "min": min(scores),
                "max": max(scores),
            }

        return stats

    def _calculate_std(self, values: List[float]) -> float:
        """Calculate standard deviation"""
        if len(values) < 2:
            return 0.0

        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance**0.5

    def generate_report(self, evaluation_results: Dict[str, Any]) -> str:
        """Generate evaluation report"""

        stats = evaluation_results.get("statistics", {})

        report = f"""
        AGENT EVALUATION REPORT
        =======================
        
        Evaluation Summary:
        - Total Test Cases: {stats.get('total', 0)}
        - Successful: {stats.get('successful', 0)}
        - Failed: {stats.get('failed', 0)}
        - Success Rate: {stats.get('success_rate', 0):.1%}
        - Overall Score: {stats.get('overall_score', {}).get('mean', 0):.2f}/10
        
        Performance by Category:
        """

        for category, cat_stats in stats.get("by_category", {}).items():
            report += f"\n  {category.upper()}:"
            report += f"\n    Count: {cat_stats.get('count', 0)}"
            report += f"\n    Average Score: {cat_stats.get('mean', 0):.2f}/10"
            report += f"\n    Range: {cat_stats.get('min', 0):.2f} - {cat_stats.get('max', 0):.2f}"

        # Add recommendations
        overall_mean = stats.get("overall_score", {}).get("mean", 0)

        report += "\n\nRECOMMENDATIONS:\n"

        if overall_mean >= 8:
            report += "[OK] Excellent performance. Agent is ready for production use.\n"
        elif overall_mean >= 6:
            report += "[WARN] Good performance. Consider minor improvements in weaker areas.\n"
        elif overall_mean >= 4:
            report += "[WARN] Average performance. Significant improvements needed before production use.\n"
        else:
            report += "[ERROR] Poor performance. Major improvements required.\n"

        report += f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

        return report
