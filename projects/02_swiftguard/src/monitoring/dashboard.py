"""
Dashboard for monitoring and observability
"""

from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import json


class MonitoringDashboard:
    """Generate monitoring dashboards"""

    def __init__(self):
        self.metrics_history = []
        self.max_history_size = 1000

    def add_metrics(self, metrics: Dict[str, Any]):
        """Add metrics to history"""
        self.metrics_history.append({"timestamp": datetime.now(), "metrics": metrics})

        # Keep history size limited
        if len(self.metrics_history) > self.max_history_size:
            self.metrics_history = self.metrics_history[-self.max_history_size :]

    def generate_system_dashboard(self) -> Dict[str, Any]:
        """Generate system monitoring dashboard"""

        # Get recent metrics
        recent_metrics = self._get_recent_metrics(60)  # Last 60 minutes

        if not recent_metrics:
            return {"error": "No metrics available"}

        # Create dashboard
        dashboard = {
            "timestamp": datetime.now().isoformat(),
            "overview": self._generate_overview(),
            "charts": {
                "system_metrics": self._generate_system_metrics_chart(recent_metrics),
                "throughput": self._generate_throughput_chart(recent_metrics),
                "agent_performance": self._generate_agent_performance_chart(),
                "alert_timeline": self._generate_alert_timeline(),
            },
            "key_metrics": self._get_key_metrics(),
            "recommendations": self._generate_recommendations(),
        }

        return dashboard

    def generate_agent_dashboard(
        self, agent_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate agent monitoring dashboard"""

        # Simulated agent metrics
        agents = ["validation", "fraud", "sanctions", "compliance", "orchestration"]

        if agent_type and agent_type in agents:
            # Single agent dashboard
            return {
                "agent_type": agent_type,
                "metrics": self._get_agent_metrics(agent_type),
                "performance_trend": self._generate_agent_trend_chart(agent_type),
                "recent_activity": self._get_recent_agent_activity(agent_type),
                "recommendations": self._generate_agent_recommendations(agent_type),
            }

        # All agents dashboard
        agent_dashboards = {}
        for agent in agents:
            agent_dashboards[agent] = {
                "metrics": self._get_agent_metrics(agent),
                "status": "OPERATIONAL",
                "last_active": (
                    datetime.now() - timedelta(minutes=hash(agent) % 60)
                ).isoformat(),
            }

        return {
            "timestamp": datetime.now().isoformat(),
            "total_agents": len(agents),
            "operational_agents": len(agents),  # Simulated
            "agent_dashboards": agent_dashboards,
            "summary": self._generate_agents_summary(agent_dashboards),
        }

    def generate_workflow_dashboard(self) -> Dict[str, Any]:
        """Generate workflow monitoring dashboard"""

        workflows = [
            "prompt_chaining",
            "routing",
            "parallelization",
            "evaluator_optimizer",
            "orchestrator_workers",
        ]

        workflow_data = {}
        for workflow in workflows:
            workflow_data[workflow] = {
                "executions_today": 50 + hash(workflow) % 200,
                "average_duration_seconds": 1.0 + (hash(workflow) % 10) / 10,
                "success_rate": 0.97 + (hash(workflow) % 3) / 100,
                "throughput_msg_sec": 10 + hash(workflow) % 40,
                "last_execution": (
                    datetime.now() - timedelta(minutes=hash(workflow) % 120)
                ).isoformat(),
            }

        # Generate workflow comparison chart
        chart = self._generate_workflow_comparison_chart(workflow_data)

        return {
            "timestamp": datetime.now().isoformat(),
            "workflows": workflow_data,
            "comparison_chart": chart,
            "recommendations": self._generate_workflow_recommendations(workflow_data),
        }

    def _get_recent_metrics(self, minutes: int) -> List[Dict[str, Any]]:
        """Get metrics from last N minutes"""
        cutoff = datetime.now() - timedelta(minutes=minutes)
        return [m for m in self.metrics_history if m["timestamp"] >= cutoff]

    def _generate_overview(self) -> Dict[str, Any]:
        """Generate system overview"""
        return {
            "status": "OPERATIONAL",
            "uptime_hours": 720,  # 30 days
            "total_messages_processed": 125000,
            "active_alerts": 2,
            "system_load": "NORMAL",
            "last_incident": "2024-01-10T14:30:00Z",
        }

    def _generate_system_metrics_chart(
        self, recent_metrics: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate system metrics chart"""

        # Simulated data
        timestamps = pd.date_range(end=datetime.now(), periods=20, freq="3min")

        cpu_data = [40 + i * 2 + (i % 3) * 5 for i in range(20)]
        memory_data = [35 + i * 1.5 + (i % 4) * 3 for i in range(20)]

        # Create Plotly figure
        fig = make_subplots(
            rows=2,
            cols=1,
            subplot_titles=("CPU Usage (%)", "Memory Usage (%)"),
            vertical_spacing=0.15,
        )

        fig.add_trace(
            go.Scatter(x=timestamps, y=cpu_data, mode="lines+markers", name="CPU"),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=timestamps, y=memory_data, mode="lines+markers", name="Memory"
            ),
            row=2,
            col=1,
        )

        fig.update_layout(height=600, showlegend=True)

        # Convert to JSON
        chart_json = fig.to_json()

        return {
            "type": "system_metrics",
            "data": chart_json,
            "summary": {
                "avg_cpu": sum(cpu_data) / len(cpu_data),
                "avg_memory": sum(memory_data) / len(memory_data),
                "peak_cpu": max(cpu_data),
                "peak_memory": max(memory_data),
            },
        }

    def _generate_throughput_chart(
        self, recent_metrics: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate throughput chart"""

        # Simulated data
        timestamps = pd.date_range(end=datetime.now(), periods=15, freq="5min")

        throughput = [30 + i * 3 + (i % 5) * 8 for i in range(15)]
        processing_time = [0.4 + i * 0.05 + (i % 3) * 0.1 for i in range(15)]

        fig = make_subplots(
            rows=2,
            cols=1,
            subplot_titles=("Throughput (messages/sec)", "Processing Time (seconds)"),
            vertical_spacing=0.15,
        )

        fig.add_trace(
            go.Bar(x=timestamps, y=throughput, name="Throughput"), row=1, col=1
        )

        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=processing_time,
                mode="lines+markers",
                name="Processing Time",
            ),
            row=2,
            col=1,
        )

        fig.update_layout(height=600, showlegend=True)

        return {
            "type": "throughput",
            "data": fig.to_json(),
            "summary": {
                "avg_throughput": sum(throughput) / len(throughput),
                "avg_processing_time": sum(processing_time) / len(processing_time),
                "peak_throughput": max(throughput),
            },
        }

    def _generate_agent_performance_chart(self) -> Dict[str, Any]:
        """Generate agent performance chart"""

        agents = ["Validation", "Fraud", "Sanctions", "Compliance", "Orchestration"]

        # Simulated metrics
        success_rates = [0.98, 0.92, 0.96, 0.94, 0.97]
        processing_times = [0.2, 0.8, 0.5, 0.6, 1.2]
        throughput = [500, 300, 200, 250, 100]

        fig = make_subplots(
            rows=3,
            cols=1,
            subplot_titles=(
                "Success Rate",
                "Processing Time (seconds)",
                "Throughput (requests/hour)",
            ),
            vertical_spacing=0.1,
        )

        fig.add_trace(
            go.Bar(x=agents, y=success_rates, name="Success Rate"), row=1, col=1
        )

        fig.add_trace(
            go.Bar(x=agents, y=processing_times, name="Processing Time"), row=2, col=1
        )

        fig.add_trace(go.Bar(x=agents, y=throughput, name="Throughput"), row=3, col=1)

        fig.update_layout(height=800, showlegend=True)

        return {
            "type": "agent_performance",
            "data": fig.to_json(),
            "summary": {
                "best_performing": agents[success_rates.index(max(success_rates))],
                "fastest_agent": agents[processing_times.index(min(processing_times))],
                "highest_throughput": agents[throughput.index(max(throughput))],
            },
        }

    def _generate_alert_timeline(self) -> Dict[str, Any]:
        """Generate alert timeline chart"""

        # Simulated alerts
        alert_types = ["FRAUD", "SANCTIONS", "COMPLIANCE", "PERFORMANCE"]
        timestamps = pd.date_range(end=datetime.now(), periods=10, freq="30min")

        alerts = []
        for i, ts in enumerate(timestamps):
            alert_type = alert_types[i % len(alert_types)]
            severity = ["LOW", "MEDIUM", "HIGH"][i % 3]
            alerts.append(
                {
                    "timestamp": ts,
                    "type": alert_type,
                    "severity": severity,
                    "count": 1 + (i % 3),
                }
            )

        # Create DataFrame
        df = pd.DataFrame(alerts)

        # Create chart
        fig = go.Figure()

        for severity in ["LOW", "MEDIUM", "HIGH"]:
            severity_data = df[df["severity"] == severity]
            if not severity_data.empty:
                fig.add_trace(
                    go.Scatter(
                        x=severity_data["timestamp"],
                        y=severity_data["count"],
                        mode="lines+markers",
                        name=severity,
                        line=dict(width=2),
                    )
                )

        fig.update_layout(
            title="Alert Timeline",
            xaxis_title="Time",
            yaxis_title="Alert Count",
            height=400,
        )

        return {
            "type": "alert_timeline",
            "data": fig.to_json(),
            "summary": {
                "total_alerts": len(alerts),
                "by_severity": {
                    "HIGH": len(df[df["severity"] == "HIGH"]),
                    "MEDIUM": len(df[df["severity"] == "MEDIUM"]),
                    "LOW": len(df[df["severity"] == "LOW"]),
                },
            },
        }

    def _get_key_metrics(self) -> Dict[str, Any]:
        """Get key metrics"""
        return {
            "messages_processed_today": 1250,
            "fraud_cases_detected": 12,
            "sanctions_hits": 3,
            "compliance_violations": 8,
            "average_processing_time_ms": 450,
            "system_availability": 99.95,
            "customer_satisfaction": 4.8,
            "cost_per_transaction": 0.85,
        }

    def _generate_recommendations(self) -> List[str]:
        """Generate recommendations"""
        return [
            "Scale up fraud detection agents during peak hours (10:00-16:00)",
            "Optimize validation workflow for 20% faster processing",
            "Review sanctions screening thresholds for reduced false positives",
            "Implement caching for frequently accessed customer data",
        ]

    def _get_agent_metrics(self, agent_type: str) -> Dict[str, Any]:
        """Get agent metrics"""
        return {
            "requests_today": 100 + hash(agent_type) % 1000,
            "success_rate": 0.95 + (hash(agent_type) % 5) / 100,
            "average_response_time_ms": 200 + hash(agent_type) % 800,
            "errors_today": hash(agent_type) % 10,
            "availability": 99.8 + (hash(agent_type) % 2) / 10,
        }

    def _generate_agent_trend_chart(self, agent_type: str) -> Dict[str, Any]:
        """Generate agent trend chart"""

        # Simulated trend data
        hours = list(range(24))
        success_rates = [0.94 + (h % 5) / 100 for h in hours]
        response_times = [180 + (h % 7) * 20 for h in hours]

        fig = make_subplots(
            rows=2,
            cols=1,
            subplot_titles=(
                f"{agent_type} Success Rate",
                f"{agent_type} Response Time (ms)",
            ),
            vertical_spacing=0.15,
        )

        fig.add_trace(
            go.Scatter(
                x=hours, y=success_rates, mode="lines+markers", name="Success Rate"
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=hours, y=response_times, mode="lines+markers", name="Response Time"
            ),
            row=2,
            col=1,
        )

        fig.update_layout(height=600, showlegend=True)

        return fig.to_json()

    def _get_recent_agent_activity(self, agent_type: str) -> List[Dict[str, Any]]:
        """Get recent agent activity"""
        activities = []
        for i in range(10):
            activities.append(
                {
                    "timestamp": (
                        datetime.now() - timedelta(minutes=i * 5)
                    ).isoformat(),
                    "action": ["Processed", "Validated", "Analyzed", "Screened"][i % 4],
                    "result": ["SUCCESS", "SUCCESS", "ERROR", "SUCCESS"][i % 4],
                    "details": f"Sample activity {i+1}",
                }
            )
        return activities

    def _generate_agent_recommendations(self, agent_type: str) -> List[str]:
        """Generate agent-specific recommendations"""
        recommendations = {
            "validation": [
                "Implement caching for common validation patterns",
                "Optimize regex patterns for 15% faster processing",
            ],
            "fraud": [
                "Update fraud patterns database",
                "Reduce false positive rate by adjusting thresholds",
            ],
            "sanctions": [
                "Integrate with additional sanctions lists",
                "Optimize name matching algorithm",
            ],
            "compliance": [
                "Update regulatory rules database",
                "Implement real-time compliance monitoring",
            ],
            "orchestration": [
                "Optimize task scheduling algorithm",
                "Implement dynamic worker allocation",
            ],
        }
        return recommendations.get(agent_type, ["No specific recommendations"])

    def _generate_agents_summary(
        self, agent_dashboards: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate agents summary"""
        total_requests = 0
        total_success = 0
        total_errors = 0

        for agent, data in agent_dashboards.items():
            metrics = data["metrics"]
            total_requests += metrics.get("requests_today", 0)
            total_success += metrics.get("requests_today", 0) * metrics.get(
                "success_rate", 0
            )
            total_errors += metrics.get("errors_today", 0)

        avg_success_rate = total_success / total_requests if total_requests > 0 else 0

        return {
            "total_requests_today": total_requests,
            "average_success_rate": avg_success_rate,
            "total_errors_today": total_errors,
            "most_active_agent": max(
                agent_dashboards.items(),
                key=lambda x: x[1]["metrics"].get("requests_today", 0),
            )[0],
            "most_reliable_agent": max(
                agent_dashboards.items(),
                key=lambda x: x[1]["metrics"].get("success_rate", 0),
            )[0],
        }

    def _generate_workflow_comparison_chart(
        self, workflow_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate workflow comparison chart"""

        workflows = list(workflow_data.keys())
        success_rates = [data["success_rate"] for data in workflow_data.values()]
        durations = [
            data["average_duration_seconds"] for data in workflow_data.values()
        ]
        throughput = [data["throughput_msg_sec"] for data in workflow_data.values()]

        fig = make_subplots(
            rows=3,
            cols=1,
            subplot_titles=(
                "Success Rate",
                "Average Duration (seconds)",
                "Throughput (msg/sec)",
            ),
            vertical_spacing=0.1,
        )

        fig.add_trace(
            go.Bar(x=workflows, y=success_rates, name="Success Rate"), row=1, col=1
        )

        fig.add_trace(go.Bar(x=workflows, y=durations, name="Duration"), row=2, col=1)

        fig.add_trace(
            go.Bar(x=workflows, y=throughput, name="Throughput"), row=3, col=1
        )

        fig.update_layout(height=800, showlegend=True)

        return fig.to_json()

    def _generate_workflow_recommendations(
        self, workflow_data: Dict[str, Any]
    ) -> List[str]:
        """Generate workflow recommendations"""
        recommendations = []

        # Find workflow with lowest success rate
        lowest_success = min(workflow_data.items(), key=lambda x: x[1]["success_rate"])
        if lowest_success[1]["success_rate"] < 0.95:
            recommendations.append(
                f"Optimize {lowest_success[0]} workflow for better success rate"
            )

        # Find workflow with highest duration
        slowest = max(
            workflow_data.items(), key=lambda x: x[1]["average_duration_seconds"]
        )
        if slowest[1]["average_duration_seconds"] > 2.0:
            recommendations.append(f"Improve performance of {slowest[0]} workflow")

        # General recommendations
        recommendations.append(
            "Implement workflow caching for frequently used patterns"
        )
        recommendations.append("Add circuit breakers for external service dependencies")

        return recommendations


# Global dashboard instance
dashboard = MonitoringDashboard()
