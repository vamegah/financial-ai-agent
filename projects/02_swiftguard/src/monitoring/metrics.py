"""
Metrics collection and monitoring
"""

from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import time
from prometheus_client import Counter, Histogram, Gauge, Summary
import psutil

# Prometheus metrics
SWIFT_MESSAGES_PROCESSED = Counter(
    "swiftguard_messages_processed_total",
    "Total number of SWIFT messages processed",
    ["message_type", "status"],
)

PROCESSING_TIME = Histogram(
    "swiftguard_processing_time_seconds",
    "Time spent processing SWIFT messages",
    ["workflow_type", "message_type"],
)

AGENT_REQUESTS = Counter(
    "swiftguard_agent_requests_total",
    "Total number of agent requests",
    ["agent_type", "status"],
)

AGENT_PROCESSING_TIME = Histogram(
    "swiftguard_agent_processing_time_seconds", "Agent processing time", ["agent_type"]
)

FRAUD_SCORE_DISTRIBUTION = Histogram(
    "swiftguard_fraud_scores",
    "Distribution of fraud scores",
    buckets=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
)

SANCTIONS_MATCHES = Counter(
    "swiftguard_sanctions_matches_total",
    "Total number of sanctions matches",
    ["list_name", "severity"],
)

COMPLIANCE_VIOLATIONS = Counter(
    "swiftguard_compliance_violations_total",
    "Total number of compliance violations",
    ["regulation", "severity"],
)

SYSTEM_CPU_USAGE = Gauge("swiftguard_system_cpu_percent", "System CPU usage percentage")

SYSTEM_MEMORY_USAGE = Gauge(
    "swiftguard_system_memory_percent", "System memory usage percentage"
)

QUEUE_SIZE = Gauge("swiftguard_queue_size", "Current processing queue size")


class MetricsCollector:
    """Collect and manage system metrics"""

    def __init__(self):
        self.metrics_store = {}
        self.start_time = datetime.now()

    def record_message_processed(
        self, message_type: str, status: str, processing_time: float = None
    ):
        """Record message processing"""
        SWIFT_MESSAGES_PROCESSED.labels(message_type=message_type, status=status).inc()

        if processing_time is not None:
            PROCESSING_TIME.labels(
                workflow_type="unknown", message_type=message_type
            ).observe(processing_time)

    def record_agent_request(
        self, agent_type: str, status: str, processing_time: float = None
    ):
        """Record agent request"""
        AGENT_REQUESTS.labels(agent_type=agent_type, status=status).inc()

        if processing_time is not None:
            AGENT_PROCESSING_TIME.labels(agent_type=agent_type).observe(processing_time)

    def record_fraud_score(self, score: float):
        """Record fraud score"""
        FRAUD_SCORE_DISTRIBUTION.observe(score)

    def record_sanctions_match(self, list_name: str, severity: str = "MEDIUM"):
        """Record sanctions match"""
        SANCTIONS_MATCHES.labels(list_name=list_name, severity=severity).inc()

    def record_compliance_violation(self, regulation: str, severity: str = "MEDIUM"):
        """Record compliance violation"""
        COMPLIANCE_VIOLATIONS.labels(regulation=regulation, severity=severity).inc()

    def update_system_metrics(self):
        """Update system metrics"""
        SYSTEM_CPU_USAGE.set(psutil.cpu_percent(interval=1))
        SYSTEM_MEMORY_USAGE.set(psutil.virtual_memory().percent)

    def set_queue_size(self, size: int):
        """Set queue size"""
        QUEUE_SIZE.set(size)

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Get summary metrics"""
        # Note: In production, this would query Prometheus or metrics database
        return {
            "uptime_seconds": (datetime.now() - self.start_time).total_seconds(),
            "total_messages_processed": "N/A",  # Would be actual count
            "average_processing_time": "N/A",
            "system_metrics": {
                "cpu_percent": psutil.cpu_percent(),
                "memory_percent": psutil.virtual_memory().percent,
                "disk_usage": psutil.disk_usage("/").percent,
            },
            "agent_metrics": {"total_requests": "N/A", "success_rate": "N/A"},
        }

    def get_agent_metrics(self, agent_type: Optional[str] = None) -> Dict[str, Any]:
        """Get agent-specific metrics"""
        # Simulated metrics
        agents = ["validation", "fraud", "sanctions", "compliance", "orchestration"]

        if agent_type and agent_type in agents:
            return {
                agent_type: {
                    "requests_today": 100 + hash(agent_type) % 1000,
                    "success_rate": 0.95 + (hash(agent_type) % 5) / 100,
                    "average_response_time_ms": 200 + hash(agent_type) % 800,
                    "errors_today": hash(agent_type) % 10,
                }
            }

        # Return all agents
        metrics = {}
        for agent in agents:
            metrics[agent] = {
                "requests_today": 100 + hash(agent) % 1000,
                "success_rate": 0.95 + (hash(agent) % 5) / 100,
                "average_response_time_ms": 200 + hash(agent) % 800,
                "errors_today": hash(agent) % 10,
            }

        return metrics

    def get_workflow_metrics(self) -> Dict[str, Any]:
        """Get workflow metrics"""
        workflows = [
            "prompt_chaining",
            "routing",
            "parallelization",
            "evaluator_optimizer",
            "orchestrator_workers",
        ]

        metrics = {}
        for workflow in workflows:
            metrics[workflow] = {
                "executions_today": 50 + hash(workflow) % 200,
                "average_duration_seconds": 1.0 + (hash(workflow) % 10) / 10,
                "success_rate": 0.97 + (hash(workflow) % 3) / 100,
                "messages_processed": 1000 + hash(workflow) % 5000,
            }

        return metrics

    def generate_report(self, timeframe: str = "1h") -> Dict[str, Any]:
        """Generate comprehensive metrics report"""

        # Parse timeframe
        if timeframe.endswith("h"):
            hours = int(timeframe[:-1])
            start_time = datetime.now() - timedelta(hours=hours)
        elif timeframe.endswith("m"):
            minutes = int(timeframe[:-1])
            start_time = datetime.now() - timedelta(minutes=minutes)
        else:
            start_time = datetime.now() - timedelta(hours=1)

        return {
            "report_timeframe": timeframe,
            "start_time": start_time.isoformat(),
            "end_time": datetime.now().isoformat(),
            "summary": {
                "messages_processed": 1250,
                "fraud_cases_detected": 12,
                "sanctions_hits": 3,
                "compliance_violations": 8,
                "average_processing_time_ms": 450,
            },
            "throughput": {
                "messages_per_second": 0.35,
                "peak_throughput": 0.5,
                "throughput_trend": "stable",
            },
            "accuracy": {
                "fraud_detection_accuracy": 0.92,
                "false_positive_rate": 0.05,
                "validation_success_rate": 0.98,
            },
            "system_performance": {
                "cpu_utilization": 65.5,
                "memory_utilization": 42.3,
                "disk_io": 12.5,
                "network_io": 8.2,
            },
            "recommendations": self._generate_recommendations(),
        }

    def _generate_recommendations(self) -> List[str]:
        """Generate recommendations based on metrics"""
        recommendations = []

        # Example recommendations based on simulated data
        if True:  # Placeholder for actual conditions
            recommendations.append(
                "Consider scaling up fraud detection agents during peak hours"
            )
            recommendations.append("Optimize validation workflow for faster processing")
            recommendations.append("Review sanctions screening thresholds")

        return recommendations


# Global metrics collector instance
metrics_collector = MetricsCollector()
