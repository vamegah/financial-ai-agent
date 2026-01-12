# src/evaluation/metrics.py
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import asyncio
import statistics
from collections import defaultdict
import json
import numpy as np

from src.models.conversation_models import AgentResponse, ToolUsage


@dataclass
class AgentMetrics:
    """Comprehensive agent metrics collection"""

    # Response metrics
    total_queries: int = 0
    successful_responses: int = 0
    failed_responses: int = 0
    average_response_time: float = 0.0
    response_time_history: List[float] = field(default_factory=list)

    # Tool usage metrics
    tool_invocations: Dict[str, int] = field(default_factory=dict)
    tool_success_rate: Dict[str, float] = field(default_factory=dict)
    tool_latency: Dict[str, List[float]] = field(default_factory=dict)

    # Quality metrics
    user_satisfaction_scores: List[float] = field(default_factory=list)
    response_relevance_scores: List[float] = field(default_factory=list)
    hallucination_incidents: int = 0

    # RAG metrics
    retrieval_success_rate: float = 0.0
    retrieval_latency: List[float] = field(default_factory=list)
    citation_accuracy: float = 0.0
    context_relevance_scores: List[float] = field(default_factory=list)

    # Cost metrics
    total_tokens_used: int = 0
    total_cost: float = 0.0
    cost_by_tool: Dict[str, float] = field(default_factory=dict)

    # Session metrics
    average_session_length: float = 0.0
    session_completion_rate: float = 0.0
    user_retention_rate: float = 0.0

    def __post_init__(self):
        self.metrics_start_time = datetime.now()


class MetricsCollector:
    """Collect and analyze agent metrics"""

    def __init__(self):
        self.metrics = AgentMetrics()
        self.session_metrics: Dict[str, Dict] = {}
        self.user_metrics: Dict[str, Dict] = {}

        # Time-based aggregations
        self.hourly_metrics: Dict[str, List] = defaultdict(list)
        self.daily_metrics: Dict[str, List] = defaultdict(list)

    def track_query(
        self,
        query: str,
        response_time: float,
        success: bool,
        agent_response: Optional[AgentResponse] = None,
    ):
        """Track a single query"""
        self.metrics.total_queries += 1

        if success:
            self.metrics.successful_responses += 1
        else:
            self.metrics.failed_responses += 1

        # Update response time metrics
        self.metrics.response_time_history.append(response_time)
        self.metrics.average_response_time = statistics.mean(
            self.metrics.response_time_history[-100:]  # Moving average of last 100
        )

        # Update time-based aggregations
        hour_key = datetime.now().strftime("%Y-%m-%d %H:00")
        self.hourly_metrics[hour_key].append(
            {
                "response_time": response_time,
                "success": success,
                "timestamp": datetime.now().isoformat(),
            }
        )

    def track_tool_usage(
        self, tool_name: str, execution_time: float, success: bool, cost: float = 0.0
    ):
        """Track tool usage metrics"""
        # Update tool invocation count
        self.metrics.tool_invocations[tool_name] = (
            self.metrics.tool_invocations.get(tool_name, 0) + 1
        )

        # Update success rate
        if tool_name not in self.metrics.tool_success_rate:
            self.metrics.tool_success_rate[tool_name] = 0.0

        # Update latency
        if tool_name not in self.metrics.tool_latency:
            self.metrics.tool_latency[tool_name] = []
        self.metrics.tool_latency[tool_name].append(execution_time)

        # Update cost
        self.metrics.cost_by_tool[tool_name] = (
            self.metrics.cost_by_tool.get(tool_name, 0.0) + cost
        )
        self.metrics.total_cost += cost

    def track_rag_metrics(
        self,
        retrieval_success: bool,
        retrieval_time: float,
        citation_accuracy: float = 1.0,
        context_relevance: float = 1.0,
    ):
        """Track RAG-specific metrics"""
        self.metrics.retrieval_latency.append(retrieval_time)

        if retrieval_success:
            successful = len([r for r in self.metrics.retrieval_latency if r > 0])
            total = len(self.metrics.retrieval_latency)
            self.metrics.retrieval_success_rate = (
                successful / total if total > 0 else 0.0
            )

        self.metrics.citation_accuracy = (
            (
                self.metrics.citation_accuracy * (self.metrics.total_queries - 1)
                + citation_accuracy
            )
            / self.metrics.total_queries
            if self.metrics.total_queries > 0
            else 0.0
        )

        self.metrics.context_relevance_scores.append(context_relevance)

    def track_user_feedback(
        self,
        session_id: str,
        satisfaction_score: float,
        relevance_score: float,
        feedback_text: Optional[str] = None,
    ):
        """Track user feedback metrics"""
        self.metrics.user_satisfaction_scores.append(satisfaction_score)
        self.metrics.response_relevance_scores.append(relevance_score)

        # Update session metrics
        if session_id not in self.session_metrics:
            self.session_metrics[session_id] = {
                "feedback_scores": [],
                "message_count": 0,
                "start_time": datetime.now().isoformat(),
            }

        self.session_metrics[session_id]["feedback_scores"].append(
            {
                "satisfaction": satisfaction_score,
                "relevance": relevance_score,
                "feedback": feedback_text,
                "timestamp": datetime.now().isoformat(),
            }
        )

    def track_token_usage(
        self, model: str, prompt_tokens: int, completion_tokens: int, cost: float
    ):
        """Track token usage and cost"""
        self.metrics.total_tokens_used += prompt_tokens + completion_tokens
        self.metrics.total_cost += cost

        # Store by model for detailed analysis
        if model not in self.metrics.cost_by_tool:
            self.metrics.cost_by_tool[model] = 0.0
        self.metrics.cost_by_tool[model] += cost

    def track_session_metrics(
        self,
        session_id: str,
        user_id: str,
        session_duration: float,
        messages_exchanged: int,
        tools_used: List[str],
        completed: bool = True,
    ):
        """Track session-level metrics"""
        # Update session completion rate
        if completed:
            completed_sessions = len(
                [s for s in self.session_metrics.values() if s.get("completed", False)]
            )
            total_sessions = len(self.session_metrics)
            self.metrics.session_completion_rate = (
                completed_sessions / total_sessions if total_sessions > 0 else 0.0
            )

        # Update user metrics
        if user_id not in self.user_metrics:
            self.user_metrics[user_id] = {
                "sessions": [],
                "first_seen": datetime.now().isoformat(),
                "last_seen": datetime.now().isoformat(),
                "total_messages": 0,
            }

        self.user_metrics[user_id]["sessions"].append(
            {
                "session_id": session_id,
                "duration": session_duration,
                "messages": messages_exchanged,
                "tools_used": tools_used,
                "completed": completed,
                "timestamp": datetime.now().isoformat(),
            }
        )
        self.user_metrics[user_id]["last_seen"] = datetime.now().isoformat()
        self.user_metrics[user_id]["total_messages"] += messages_exchanged

        # Update average session length
        session_lengths = [
            s["duration"] for s in self.user_metrics[user_id]["sessions"]
        ]
        self.metrics.average_session_length = (
            statistics.mean(session_lengths) if session_lengths else 0.0
        )

        # Calculate user retention
        self._calculate_user_retention()

    def _calculate_user_retention(self):
        """Calculate user retention rate"""
        # Simplified calculation - in production would use more sophisticated method
        active_users = 0
        total_users = len(self.user_metrics)

        for user_data in self.user_metrics.values():
            last_seen = datetime.fromisoformat(user_data["last_seen"])
            if (datetime.now() - last_seen).days <= 7:  # Active in last 7 days
                active_users += 1

        self.metrics.user_retention_rate = (
            active_users / total_users if total_users > 0 else 0.0
        )

    def get_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive performance summary"""
        return {
            "overview": {
                "total_queries": self.metrics.total_queries,
                "success_rate": self.metrics.successful_responses
                / max(self.metrics.total_queries, 1),
                "average_response_time": self.metrics.average_response_time,
                "total_cost": self.metrics.total_cost,
                "cost_per_query": self.metrics.total_cost
                / max(self.metrics.total_queries, 1),
            },
            "tool_metrics": {
                "most_used_tools": self._get_top_tools(5),
                "tool_success_rates": self.metrics.tool_success_rate,
                "average_tool_latency": {
                    tool: statistics.mean(times) if times else 0
                    for tool, times in self.metrics.tool_latency.items()
                },
            },
            "quality_metrics": {
                "average_user_satisfaction": (
                    statistics.mean(self.metrics.user_satisfaction_scores)
                    if self.metrics.user_satisfaction_scores
                    else 0.0
                ),
                "average_relevance": (
                    statistics.mean(self.metrics.response_relevance_scores)
                    if self.metrics.response_relevance_scores
                    else 0.0
                ),
                "hallucination_rate": self.metrics.hallucination_incidents
                / max(self.metrics.total_queries, 1),
            },
            "rag_metrics": {
                "retrieval_success_rate": self.metrics.retrieval_success_rate,
                "average_retrieval_latency": (
                    statistics.mean(self.metrics.retrieval_latency)
                    if self.metrics.retrieval_latency
                    else 0.0
                ),
                "citation_accuracy": self.metrics.citation_accuracy,
                "context_relevance": (
                    statistics.mean(self.metrics.context_relevance_scores)
                    if self.metrics.context_relevance_scores
                    else 0.0
                ),
            },
            "session_metrics": {
                "active_sessions": len(self.session_metrics),
                "average_session_length": self.metrics.average_session_length,
                "session_completion_rate": self.metrics.session_completion_rate,
                "user_retention_rate": self.metrics.user_retention_rate,
                "total_users": len(self.user_metrics),
            },
            "cost_breakdown": {
                "by_tool": self.metrics.cost_by_tool,
                "total_tokens": self.metrics.total_tokens_used,
                "tokens_per_query": self.metrics.total_tokens_used
                / max(self.metrics.total_queries, 1),
            },
        }

    def _get_top_tools(self, n: int) -> List[Tuple[str, int]]:
        """Get top N most used tools"""
        sorted_tools = sorted(
            self.metrics.tool_invocations.items(), key=lambda x: x[1], reverse=True
        )
        return sorted_tools[:n]

    def get_hourly_report(self, date: str) -> Dict[str, Any]:
        """Get hourly metrics for a specific date"""
        hourly_data = {}

        for hour_key in self.hourly_metrics:
            if hour_key.startswith(date):
                hour_data = self.hourly_metrics[hour_key]

                if hour_data:
                    hourly_data[hour_key] = {
                        "query_count": len(hour_data),
                        "success_rate": sum(1 for d in hour_data if d["success"])
                        / len(hour_data),
                        "average_response_time": statistics.mean(
                            [d["response_time"] for d in hour_data]
                        ),
                        "peak_hour": (
                            max([d["response_time"] for d in hour_data])
                            if hour_data
                            else 0
                        ),
                    }

        return hourly_data

    def export_metrics(self, format: str = "json") -> str:
        """Export metrics in specified format"""
        data = {
            "metrics_summary": self.get_performance_summary(),
            "collected_at": datetime.now().isoformat(),
            "collection_duration": (
                datetime.now() - self.metrics.metrics_start_time
            ).total_seconds(),
        }

        if format == "json":
            return json.dumps(data, indent=2, default=str)
        elif format == "csv":
            # Simplified CSV export - in production would be more comprehensive
            import csv
            import io

            output = io.StringIO()
            writer = csv.writer(output)

            # Write summary rows
            writer.writerow(["Metric", "Value"])
            summary = data["metrics_summary"]["overview"]
            for key, value in summary.items():
                writer.writerow([key, value])

            return output.getvalue()
        else:
            raise ValueError(f"Unsupported format: {format}")


class AnalysisMetrics(MetricsCollector):
    """Specialized metrics for financial analysis"""

    def __init__(self):
        super().__init__()
        self.analysis_metrics: Dict[str, Dict] = {}
        self.company_analyses: Dict[str, List] = defaultdict(list)

    def track_analysis_completed(
        self,
        analysis_type: str,
        ticker: str,
        duration: float,
        accuracy_score: Optional[float] = None,
        user_rating: Optional[float] = None,
    ):
        """Track completed analysis"""
        analysis_id = f"{analysis_type}_{ticker}_{datetime.now().strftime('%Y%m%d')}"

        self.analysis_metrics[analysis_id] = {
            "analysis_type": analysis_type,
            "ticker": ticker,
            "duration": duration,
            "accuracy_score": accuracy_score,
            "user_rating": user_rating,
            "completed_at": datetime.now().isoformat(),
        }

        # Track by company
        self.company_analyses[ticker].append(
            {
                "type": analysis_type,
                "duration": duration,
                "timestamp": datetime.now().isoformat(),
            }
        )

    def get_analysis_quality_report(self) -> Dict[str, Any]:
        """Get quality report for analyses"""
        if not self.analysis_metrics:
            return {}

        # Calculate average metrics by analysis type
        by_type = defaultdict(list)

        for metrics in self.analysis_metrics.values():
            by_type[metrics["analysis_type"]].append(metrics)

        report = {}
        for analysis_type, analyses in by_type.items():
            durations = [a["duration"] for a in analyses]
            accuracies = [
                a["accuracy_score"] for a in analyses if a["accuracy_score"] is not None
            ]
            ratings = [
                a["user_rating"] for a in analyses if a["user_rating"] is not None
            ]

            report[analysis_type] = {
                "total_analyses": len(analyses),
                "average_duration": statistics.mean(durations) if durations else 0,
                "average_accuracy": statistics.mean(accuracies) if accuracies else None,
                "average_user_rating": statistics.mean(ratings) if ratings else None,
                "success_rate": len([a for a in analyses if a.get("success", True)])
                / len(analyses),
            }

        return report

    def get_company_analysis_history(self, ticker: str) -> Dict[str, Any]:
        """Get analysis history for a specific company"""
        analyses = self.company_analyses.get(ticker, [])

        if not analyses:
            return {"ticker": ticker, "analyses": [], "summary": {}}

        # Calculate summary statistics
        durations = [a["duration"] for a in analyses]
        analysis_types = [a["type"] for a in analyses]

        return {
            "ticker": ticker,
            "total_analyses": len(analyses),
            "analysis_frequency": len(analyses)
            / max(
                (
                    datetime.now() - datetime.fromisoformat(analyses[0]["timestamp"])
                ).days,
                1,
            ),
            "average_duration": statistics.mean(durations),
            "most_common_analysis": max(set(analysis_types), key=analysis_types.count),
            "recent_analyses": analyses[-10:],  # Last 10 analyses
            "first_analysis": analyses[0]["timestamp"] if analyses else None,
            "last_analysis": analyses[-1]["timestamp"] if analyses else None,
        }


# Global metrics collector instance
global_metrics = MetricsCollector()
analysis_metrics = AnalysisMetrics()


# Convenience functions for tracking
def track_research_query(query: str, depth: str, user_id: Optional[str] = None):
    """Track research query metrics"""
    global_metrics.track_query(
        query=query,
        response_time=0.0,  # Would be actual time
        success=True,
        agent_response=None,
    )


def track_agent_response(agent_name: str, response: AgentResponse):
    """Track agent response metrics"""
    # Implementation would track specific agent responses
    pass
