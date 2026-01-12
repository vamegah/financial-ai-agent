"""
Monitoring and observability routes
"""

from fastapi import APIRouter, HTTPException, Query
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
import psutil
import os

router = APIRouter()


@router.get("/health")
async def system_health():
    """Get system health status"""
    try:
        # System metrics
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage("/")

        # Process metrics
        process = psutil.Process(os.getpid())

        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "system": {
                "cpu_percent": cpu_percent,
                "memory_percent": memory.percent,
                "memory_available_gb": memory.available / (1024**3),
                "disk_percent": disk.percent,
                "disk_free_gb": disk.free / (1024**3),
            },
            "process": {
                "cpu_percent": process.cpu_percent(),
                "memory_mb": process.memory_info().rss / (1024**2),
                "threads": process.num_threads(),
                "uptime_seconds": (
                    datetime.now() - datetime.fromtimestamp(process.create_time())
                ).total_seconds(),
            },
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/metrics")
async def get_metrics(
    timeframe: str = Query("1h", description="Timeframe for metrics")
):
    """Get system and application metrics"""
    try:
        # In production, this would query metrics database
        # For now, return simulated metrics

        # Parse timeframe
        if timeframe.endswith("h"):
            hours = int(timeframe[:-1])
            start_time = datetime.now() - timedelta(hours=hours)
        elif timeframe.endswith("m"):
            minutes = int(timeframe[:-1])
            start_time = datetime.now() - timedelta(minutes=minutes)
        else:
            start_time = datetime.now() - timedelta(hours=1)

        # Simulated metrics data
        metrics = {
            "throughput": {
                "messages_processed": 1250,
                "average_processing_time_ms": 450,
                "peak_throughput_msg_sec": 50,
                "current_throughput_msg_sec": 35,
            },
            "accuracy": {
                "validation_success_rate": 0.98,
                "fraud_detection_accuracy": 0.92,
                "false_positive_rate": 0.05,
                "false_negative_rate": 0.02,
            },
            "performance": {
                "cpu_utilization": 65.5,
                "memory_utilization": 42.3,
                "disk_io_mb_sec": 12.5,
                "network_io_mb_sec": 8.2,
            },
            "workflows": {
                "prompt_chaining_avg_time": 1.2,
                "parallelization_avg_time": 0.8,
                "orchestrator_workers_avg_time": 2.5,
                "total_workflows_executed": 3456,
            },
        }

        return {
            "success": True,
            "timeframe": timeframe,
            "start_time": start_time.isoformat(),
            "end_time": datetime.now().isoformat(),
            "metrics": metrics,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/alerts")
async def get_alerts(
    severity: Optional[str] = Query(None, description="Filter by severity"),
    resolved: bool = Query(False, description="Include resolved alerts"),
):
    """Get current alerts"""
    try:
        # In production, this would query alerting system
        alerts = [
            {
                "id": "ALERT-001",
                "timestamp": (datetime.now() - timedelta(minutes=30)).isoformat(),
                "severity": "HIGH",
                "type": "FRAUD_DETECTED",
                "description": "High-confidence fraud pattern detected in transaction TX-20240115-001",
                "status": "ACTIVE",
                "assigned_to": "fraud_team",
                "acknowledged": True,
            },
            {
                "id": "ALERT-002",
                "timestamp": (datetime.now() - timedelta(minutes=15)).isoformat(),
                "severity": "MEDIUM",
                "type": "SANCTIONS_HIT",
                "description": "Potential sanctions list match for beneficiary",
                "status": "ACTIVE",
                "assigned_to": "compliance_team",
                "acknowledged": False,
            },
            {
                "id": "ALERT-003",
                "timestamp": (datetime.now() - timedelta(hours=2)).isoformat(),
                "severity": "LOW",
                "type": "PERFORMANCE_DEGRADATION",
                "description": "Validation processing time increased by 20%",
                "status": "RESOLVED" if resolved else "ACTIVE",
                "assigned_to": "operations_team",
                "acknowledged": True,
            },
        ]

        # Filter alerts
        filtered_alerts = []
        for alert in alerts:
            if severity and alert["severity"] != severity:
                continue
            if not resolved and alert["status"] == "RESOLVED":
                continue
            filtered_alerts.append(alert)

        return {
            "success": True,
            "total_alerts": len(filtered_alerts),
            "active_alerts": sum(1 for a in filtered_alerts if a["status"] == "ACTIVE"),
            "alerts": filtered_alerts,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(
    alert_id: str, user: str = Query(..., description="User acknowledging the alert")
):
    """Acknowledge an alert"""
    try:
        # In production, this would update alert in database
        return {
            "success": True,
            "alert_id": alert_id,
            "acknowledged_by": user,
            "acknowledged_at": datetime.now().isoformat(),
            "message": f"Alert {alert_id} acknowledged by {user}",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/logs")
async def get_logs(
    level: Optional[str] = Query(None, description="Log level filter"),
    search: Optional[str] = Query(None, description="Search term"),
    limit: int = Query(100, description="Maximum number of log entries"),
):
    """Get application logs"""
    try:
        # In production, this would query log database
        # For now, return simulated logs

        logs = [
            {
                "timestamp": (datetime.now() - timedelta(minutes=i)).isoformat(),
                "level": ["INFO", "WARNING", "ERROR"][i % 3],
                "component": ["swift_parser", "fraud_agent", "workflow_manager"][i % 3],
                "message": f"Sample log message {i}",
                "trace_id": f"TRACE-{i:06d}",
            }
            for i in range(min(limit, 50))
        ]

        # Apply filters
        filtered_logs = []
        for log in logs:
            if level and log["level"] != level:
                continue
            if search and search.lower() not in log["message"].lower():
                continue
            filtered_logs.append(log)

        return {
            "success": True,
            "total_logs": len(filtered_logs),
            "logs": filtered_logs[-limit:],  # Return most recent
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/agents/status")
async def get_agents_status():
    """Get status of all agents"""
    try:
        from src.agents.agent_registry import AgentRegistry

        registry = AgentRegistry()
        agent_status = registry.get_agent_status()

        # Add performance metrics
        for agent_type, status in agent_status.items():
            # Simulated metrics
            status.update(
                {
                    "requests_processed": 100 + hash(agent_type) % 1000,
                    "average_response_time_ms": 200 + hash(agent_type) % 800,
                    "success_rate": 0.95 + (hash(agent_type) % 10) / 100,
                    "last_active": (
                        datetime.now() - timedelta(minutes=hash(agent_type) % 60)
                    ).isoformat(),
                }
            )

        return {
            "success": True,
            "total_agents": len(agent_status),
            "agents": agent_status,
            "overall_status": "OPERATIONAL",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/workflows/status")
async def get_workflows_status():
    """Get status of all workflows"""
    try:
        from src.workflows.workflow_manager import WorkflowManager

        manager = WorkflowManager()
        capabilities = manager.get_workflow_capabilities()

        # Add execution statistics
        for wf_type, info in capabilities.items():
            # Simulated statistics
            info.update(
                {
                    "executions_today": 100 + hash(wf_type) % 500,
                    "average_execution_time_sec": 1.5 + (hash(wf_type) % 10) / 10,
                    "success_rate": 0.98 + (hash(wf_type) % 3) / 100,
                    "last_execution": (
                        datetime.now() - timedelta(minutes=hash(wf_type) % 120)
                    ).isoformat(),
                }
            )

        return {
            "success": True,
            "workflows": capabilities,
            "system": {
                "total_executions_today": 2345,
                "average_workflow_duration_sec": 2.1,
                "system_load": "NORMAL",
            },
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/dashboard")
async def get_dashboard_data():
    """Get comprehensive dashboard data"""
    try:
        # Get all monitoring data
        health_data = await system_health()
        metrics_data = await get_metrics("1h")
        alerts_data = await get_alerts()
        agents_data = await get_agents_status()
        workflows_data = await get_workflows_status()

        # Compile dashboard
        dashboard = {
            "timestamp": datetime.now().isoformat(),
            "overall_status": "OPERATIONAL",
            "health": health_data,
            "metrics": metrics_data.get("metrics", {}),
            "alerts_summary": {
                "total": alerts_data.get("total_alerts", 0),
                "active": alerts_data.get("active_alerts", 0),
                "by_severity": {
                    "HIGH": sum(
                        1
                        for a in alerts_data.get("alerts", [])
                        if a["severity"] == "HIGH"
                    ),
                    "MEDIUM": sum(
                        1
                        for a in alerts_data.get("alerts", [])
                        if a["severity"] == "MEDIUM"
                    ),
                    "LOW": sum(
                        1
                        for a in alerts_data.get("alerts", [])
                        if a["severity"] == "LOW"
                    ),
                },
            },
            "agents_summary": {
                "total": agents_data.get("total_agents", 0),
                "operational": sum(
                    1
                    for a in agents_data.get("agents", {}).values()
                    if a.get("is_initialized", False)
                ),
            },
            "workflows_summary": workflows_data.get("system", {}),
            "key_metrics": {
                "messages_processed_today": 1250,
                "fraud_cases_detected": 12,
                "sanctions_hits": 3,
                "average_processing_time_ms": 450,
                "system_uptime_days": 45,
            },
        }

        return {"success": True, "dashboard": dashboard}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
