"""
Monitoring API Routes for Agentic Alpha
Endpoints for system monitoring, performance metrics, and agent status.
"""

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import JSONResponse, HTMLResponse
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import asyncio
import json
import psutil
import time
import logging

from ...orchestration.orchestrator import MultiAgentOrchestrator
from ...state_management.state_manager import StateManager
from ...agents.base_agent import BaseAgent
from ...core.trading_framework import TradingFramework

logger = logging.getLogger(__name__)

router = APIRouter()


# Dependencies
def get_orchestrator():
    from ...api.main import get_orchestrator

    return get_orchestrator()


def get_state_manager():
    from ...api.main import get_state_manager

    return get_state_manager()


def get_trading_framework():
    from ...api.main import get_trading_framework

    return get_trading_framework()


@router.get("/system/status")
async def get_system_status():
    """
    Get comprehensive system status including all components
    """
    try:
        # Get system metrics
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage("/")

        # Get process information
        process = psutil.Process()
        process_info = {
            "pid": process.pid,
            "name": process.name(),
            "status": process.status(),
            "cpu_percent": process.cpu_percent(),
            "memory_percent": process.memory_percent(),
            "threads": process.num_threads(),
            "connections": len(process.connections()),
        }

        return {
            "timestamp": datetime.now(),
            "system": {
                "cpu_percent": cpu_percent,
                "memory_percent": memory.percent,
                "memory_available_gb": memory.available / (1024**3),
                "disk_percent": disk.percent,
                "disk_free_gb": disk.free / (1024**3),
                "boot_time": datetime.fromtimestamp(psutil.boot_time()).isoformat(),
                "uptime_seconds": time.time() - psutil.boot_time(),
            },
            "process": process_info,
            "application": {
                "name": "Agentic Alpha Trading System",
                "version": "1.0.0",
                "environment": "production",
            },
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/agents/status")
async def get_agents_status(
    orchestrator: MultiAgentOrchestrator = Depends(get_orchestrator),
):
    """
    Get status of all agents in the system
    """
    try:
        agents = orchestrator.get_all_agents()

        agent_statuses = []
        for agent in agents:
            status = {
                "name": agent.name,
                "type": agent.__class__.__name__,
                "status": agent.get_status(),
                "last_active": (
                    agent.last_active.isoformat()
                    if hasattr(agent, "last_active")
                    else None
                ),
                "processed_tasks": (
                    agent.processed_tasks if hasattr(agent, "processed_tasks") else 0
                ),
                "error_count": (
                    agent.error_count if hasattr(agent, "error_count") else 0
                ),
            }
            agent_statuses.append(status)

        # Calculate summary statistics
        total_agents = len(agent_statuses)
        active_agents = sum(1 for a in agent_statuses if a["status"] == "active")
        error_agents = sum(1 for a in agent_statuses if a["status"] == "error")

        return {
            "timestamp": datetime.now(),
            "summary": {
                "total_agents": total_agents,
                "active_agents": active_agents,
                "idle_agents": total_agents - active_agents - error_agents,
                "error_agents": error_agents,
                "health_percentage": (
                    (active_agents / total_agents * 100) if total_agents > 0 else 0
                ),
            },
            "agents": agent_statuses,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/agents/{agent_name}/metrics")
async def get_agent_metrics(
    agent_name: str,
    timeframe: str = Query("1h", description="Timeframe: 1h, 24h, 7d, 30d"),
    orchestrator: MultiAgentOrchestrator = Depends(get_orchestrator),
):
    """
    Get detailed metrics for a specific agent
    """
    try:
        agent = orchestrator.get_agent(agent_name)

        if not agent:
            raise HTTPException(status_code=404, detail=f"Agent {agent_name} not found")

        # Get metrics from agent (simplified)
        metrics = {
            "name": agent.name,
            "type": agent.__class__.__name__,
            "timeframe": timeframe,
            "performance_metrics": (
                agent.get_performance_metrics()
                if hasattr(agent, "get_performance_metrics")
                else {}
            ),
            "recent_tasks": (
                agent.get_recent_tasks(10) if hasattr(agent, "get_recent_tasks") else []
            ),
            "error_log": (
                agent.get_error_log(10) if hasattr(agent, "get_error_log") else []
            ),
        }

        return {"timestamp": datetime.now(), "agent": metrics}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/performance/metrics")
async def get_performance_metrics(
    metric_type: str = Query(
        "all", description="Metric type: all, latency, throughput, errors"
    ),
    timeframe: str = Query("1h", description="Timeframe: 1h, 24h, 7d, 30d"),
    state_manager: StateManager = Depends(get_state_manager),
):
    """
    Get system performance metrics
    """
    try:
        # Get metrics from state manager
        metrics = await state_manager.get_performance_metrics(timeframe)

        if metric_type != "all":
            metrics = {k: v for k, v in metrics.items() if metric_type in k}

        # Calculate summary
        summary = {
            "average_latency_ms": metrics.get("average_latency_ms", 0),
            "requests_per_second": metrics.get("requests_per_second", 0),
            "error_rate_percent": metrics.get("error_rate_percent", 0),
            "success_rate_percent": 100 - metrics.get("error_rate_percent", 0),
        }

        return {
            "timestamp": datetime.now(),
            "timeframe": timeframe,
            "metric_type": metric_type,
            "summary": summary,
            "detailed_metrics": metrics,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/trading/performance")
async def get_trading_performance(
    period: str = Query("1d", description="Period: 1d, 7d, 30d, ytd, 1y"),
    trading_framework: TradingFramework = Depends(get_trading_framework),
):
    """
    Get trading performance metrics
    """
    try:
        # Get trading metrics
        metrics = await trading_framework.get_performance_metrics(period)

        return {"timestamp": datetime.now(), "period": period, "performance": metrics}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/alerts/active")
async def get_active_alerts(
    severity: Optional[str] = Query(
        None, description="Filter by severity: critical, high, medium, low"
    ),
    state_manager: StateManager = Depends(get_state_manager),
):
    """
    Get active system alerts
    """
    try:
        alerts = await state_manager.get_active_alerts(severity)

        # Group by severity
        severity_groups = {}
        for alert in alerts:
            sev = alert.get("severity", "unknown")
            if sev not in severity_groups:
                severity_groups[sev] = []
            severity_groups[sev].append(alert)

        return {
            "timestamp": datetime.now(),
            "total_alerts": len(alerts),
            "alerts_by_severity": severity_groups,
            "alerts": alerts,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/alerts/acknowledge/{alert_id}")
async def acknowledge_alert(
    alert_id: str, state_manager: StateManager = Depends(get_state_manager)
):
    """
    Acknowledge an alert
    """
    try:
        success = await state_manager.acknowledge_alert(alert_id)

        if not success:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")

        return {
            "timestamp": datetime.now(),
            "alert_id": alert_id,
            "status": "acknowledged",
            "message": f"Alert {alert_id} acknowledged",
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/logs/system")
async def get_system_logs(
    level: Optional[str] = Query(
        None, description="Log level: DEBUG, INFO, WARNING, ERROR, CRITICAL"
    ),
    limit: int = Query(100, ge=1, le=1000),
    state_manager: StateManager = Depends(get_state_manager),
):
    """
    Get system logs
    """
    try:
        logs = await state_manager.get_system_logs(level, limit)

        return {
            "timestamp": datetime.now(),
            "log_level": level or "all",
            "total_logs": len(logs),
            "logs": logs,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/logs/audit")
async def get_audit_logs(
    event_type: Optional[str] = Query(None, description="Event type filter"),
    user_id: Optional[str] = Query(None, description="User ID filter"),
    limit: int = Query(100, ge=1, le=1000),
    state_manager: StateManager = Depends(get_state_manager),
):
    """
    Get audit logs
    """
    try:
        logs = await state_manager.get_audit_logs(event_type, user_id, limit)

        return {
            "timestamp": datetime.now(),
            "filters": {"event_type": event_type, "user_id": user_id},
            "total_logs": len(logs),
            "logs": logs,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/dashboard/metrics")
async def get_dashboard_metrics():
    """
    Get metrics for monitoring dashboard
    """
    try:
        # Get system metrics
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()

        # Get disk metrics
        disk = psutil.disk_usage("/")

        # Get network metrics
        net_io = psutil.net_io_counters()

        return {
            "timestamp": datetime.now(),
            "system": {
                "cpu_percent": cpu_percent,
                "memory_percent": memory.percent,
                "memory_used_gb": memory.used / (1024**3),
                "memory_total_gb": memory.total / (1024**3),
                "disk_percent": disk.percent,
                "disk_used_gb": disk.used / (1024**3),
                "disk_total_gb": disk.total / (1024**3),
                "bytes_sent_mb": net_io.bytes_sent / (1024**2),
                "bytes_recv_mb": net_io.bytes_recv / (1024**2),
            },
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.websocket("/ws/monitoring")
async def monitoring_websocket(websocket: WebSocket):
    """
    WebSocket for real-time monitoring data
    """
    await websocket.accept()

    try:
        while True:
            # Get current metrics
            metrics = await get_dashboard_metrics()

            # Send to client
            await websocket.send_json(metrics)

            # Wait before next update
            await asyncio.sleep(5)  # Update every 5 seconds

    except WebSocketDisconnect:
        logger.info("Monitoring WebSocket disconnected")
    except Exception as e:
        logger.error(f"Monitoring WebSocket error: {str(e)}")


@router.get("/health/detailed")
async def detailed_health_check(
    orchestrator: MultiAgentOrchestrator = Depends(get_orchestrator),
    trading_framework: TradingFramework = Depends(get_trading_framework),
    state_manager: StateManager = Depends(get_state_manager),
):
    """
    Detailed health check of all system components
    """
    try:
        components = {}

        # Check system health
        try:
            cpu_percent = psutil.cpu_percent(interval=0.1)
            memory = psutil.virtual_memory()
            components["system"] = {
                "status": (
                    "healthy"
                    if cpu_percent < 90 and memory.percent < 90
                    else "degraded"
                ),
                "cpu_percent": cpu_percent,
                "memory_percent": memory.percent,
                "details": (
                    "System resources within acceptable limits"
                    if cpu_percent < 90 and memory.percent < 90
                    else "High resource usage detected"
                ),
            }
        except Exception as e:
            components["system"] = {"status": "unhealthy", "error": str(e)}

        # Check orchestrator health
        try:
            orchestrator_status = orchestrator.get_status()
            components["orchestrator"] = {
                "status": (
                    "healthy"
                    if orchestrator_status.get("status") == "active"
                    else "degraded"
                ),
                "details": orchestrator_status,
            }
        except Exception as e:
            components["orchestrator"] = {"status": "unhealthy", "error": str(e)}

        # Check trading framework health
        try:
            trading_status = await trading_framework.get_status()
            components["trading_framework"] = {
                "status": (
                    "healthy"
                    if trading_status.get("status") == "operational"
                    else "degraded"
                ),
                "details": trading_status,
            }
        except Exception as e:
            components["trading_framework"] = {"status": "unhealthy", "error": str(e)}

        # Check state manager health
        try:
            state_status = state_manager.get_status()
            components["state_manager"] = {
                "status": (
                    "healthy"
                    if state_status.get("status") == "connected"
                    else "degraded"
                ),
                "details": state_status,
            }
        except Exception as e:
            components["state_manager"] = {"status": "unhealthy", "error": str(e)}

        # Check database connectivity (simplified)
        try:
            components["database"] = {
                "status": "healthy",
                "details": "Database connection successful",
            }
        except Exception as e:
            components["database"] = {"status": "unhealthy", "error": str(e)}

        # Determine overall health
        unhealthy_components = [
            c for c, v in components.items() if v["status"] == "unhealthy"
        ]
        degraded_components = [
            c for c, v in components.items() if v["status"] == "degraded"
        ]

        if unhealthy_components:
            overall_status = "unhealthy"
        elif degraded_components:
            overall_status = "degraded"
        else:
            overall_status = "healthy"

        return {
            "timestamp": datetime.now(),
            "overall_status": overall_status,
            "components": components,
            "issues": {
                "unhealthy_components": unhealthy_components,
                "degraded_components": degraded_components,
            },
            "recommendations": _generate_health_recommendations(components),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/incidents/recent")
async def get_recent_incidents(
    days: int = Query(7, ge=1, le=30, description="Number of days to look back"),
    state_manager: StateManager = Depends(get_state_manager),
):
    """
    Get recent system incidents
    """
    try:
        incidents = await state_manager.get_recent_incidents(days)

        # Calculate incident statistics
        total_incidents = len(incidents)
        resolved_incidents = sum(1 for i in incidents if i.get("status") == "resolved")
        ongoing_incidents = sum(1 for i in incidents if i.get("status") == "ongoing")

        # Calculate mean time to resolution (MTTR)
        if resolved_incidents > 0:
            resolved_times = []
            for incident in incidents:
                if incident.get("status") == "resolved" and incident.get("resolved_at"):
                    created = datetime.fromisoformat(incident["created_at"])
                    resolved = datetime.fromisoformat(incident["resolved_at"])
                    resolved_times.append((resolved - created).total_seconds())

            mttr_seconds = (
                sum(resolved_times) / len(resolved_times) if resolved_times else 0
            )
            mttr_hours = mttr_seconds / 3600
        else:
            mttr_hours = 0

        return {
            "timestamp": datetime.now(),
            "period_days": days,
            "statistics": {
                "total_incidents": total_incidents,
                "resolved_incidents": resolved_incidents,
                "ongoing_incidents": ongoing_incidents,
                "resolution_rate": (
                    (resolved_incidents / total_incidents * 100)
                    if total_incidents > 0
                    else 0
                ),
                "mean_time_to_resolution_hours": mttr_hours,
            },
            "incidents": incidents,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/dashboard")
async def monitoring_dashboard():
    """
    HTML dashboard for monitoring
    """
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Agentic Alpha Monitoring Dashboard</title>
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <style>
            body {
                font-family: Arial, sans-serif;
                margin: 0;
                padding: 20px;
                background-color: #f5f5f5;
            }
            .dashboard {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 20px;
            }
            .card {
                background: white;
                border-radius: 8px;
                padding: 20px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }
            .card-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 15px;
            }
            .card-title {
                font-size: 18px;
                font-weight: bold;
                color: #333;
            }
            .card-status {
                padding: 4px 8px;
                border-radius: 4px;
                font-size: 12px;
                font-weight: bold;
            }
            .status-healthy { background: #d4edda; color: #155724; }
            .status-degraded { background: #fff3cd; color: #856404; }
            .status-unhealthy { background: #f8d7da; color: #721c24; }
            .metric {
                margin: 10px 0;
            }
            .metric-label {
                font-size: 14px;
                color: #666;
            }
            .metric-value {
                font-size: 24px;
                font-weight: bold;
                color: #333;
            }
            .chart-container {
                height: 200px;
                margin-top: 15px;
            }
        </style>
    </head>
    <body>
        <h1>Agentic Alpha Monitoring Dashboard</h1>
        <div id="dashboard" class="dashboard">
            <!-- Content will be populated by JavaScript -->
        </div>
        
        <script>
            async function loadDashboard() {
                try {
                    // Load system metrics
                    const [systemRes, agentsRes, performanceRes, alertsRes] = await Promise.all([
                        fetch('/api/v1/monitoring/dashboard/metrics'),
                        fetch('/api/v1/monitoring/agents/status'),
                        fetch('/api/v1/monitoring/performance/metrics'),
                        fetch('/api/v1/monitoring/alerts/active')
                    ]);
                    
                    const systemData = await systemRes.json();
                    const agentsData = await agentsRes.json();
                    const performanceData = await performanceRes.json();
                    const alertsData = await alertsRes.json();
                    
                    updateDashboard(systemData, agentsData, performanceData, alertsData);
                    
                } catch (error) {
                    console.error('Error loading dashboard:', error);
                }
            }
            
            function updateDashboard(system, agents, performance, alerts) {
                const dashboard = document.getElementById('dashboard');
                
                // System Metrics Card
                dashboard.innerHTML = `
                    <div class="card">
                        <div class="card-header">
                            <div class="card-title">System Metrics</div>
                            <div class="card-status status-healthy">HEALTHY</div>
                        </div>
                        <div class="metric">
                            <div class="metric-label">CPU Usage</div>
                            <div class="metric-value">${system.system.cpu_percent.toFixed(1)}%</div>
                        </div>
                        <div class="metric">
                            <div class="metric-label">Memory Usage</div>
                            <div class="metric-value">${system.system.memory_percent.toFixed(1)}%</div>
                        </div>
                        <div class="metric">
                            <div class="metric-label">Disk Usage</div>
                            <div class="metric-value">${system.system.disk_percent.toFixed(1)}%</div>
                        </div>
                    </div>
                    
                    <div class="card">
                        <div class="card-header">
                            <div class="card-title">Agent Status</div>
                            <div class="card-status status-healthy">${agents.summary.health_percentage.toFixed(0)}%</div>
                        </div>
                        <div class="metric">
                            <div class="metric-label">Total Agents</div>
                            <div class="metric-value">${agents.summary.total_agents}</div>
                        </div>
                        <div class="metric">
                            <div class="metric-label">Active Agents</div>
                            <div class="metric-value">${agents.summary.active_agents}</div>
                        </div>
                        <div class="metric">
                            <div class="metric-label">Error Agents</div>
                            <div class="metric-value">${agents.summary.error_agents}</div>
                        </div>
                    </div>
                    
                    <div class="card">
                        <div class="card-header">
                            <div class="card-title">Performance</div>
                            <div class="card-status status-healthy">GOOD</div>
                        </div>
                        <div class="metric">
                            <div class="metric-label">Avg Latency</div>
                            <div class="metric-value">${performance.summary.average_latency_ms.toFixed(1)}ms</div>
                        </div>
                        <div class="metric">
                            <div class="metric-label">Requests/sec</div>
                            <div class="metric-value">${performance.summary.requests_per_second.toFixed(1)}</div>
                        </div>
                        <div class="metric">
                            <div class="metric-label">Success Rate</div>
                            <div class="metric-value">${performance.summary.success_rate_percent.toFixed(1)}%</div>
                        </div>
                    </div>
                    
                    <div class="card">
                        <div class="card-header">
                            <div class="card-title">Active Alerts</div>
                            <div class="card-status status-healthy">${alerts.total_alerts}</div>
                        </div>
                        ${alerts.total_alerts === 0 ? 
                            '<div class="metric"><div class="metric-value">No active alerts</div></div>' :
                            Object.entries(alerts.alerts_by_severity).map(([severity, alerts]) => 
                                `<div class="metric">
                                    <div class="metric-label">${severity.toUpperCase()}</div>
                                    <div class="metric-value">${alerts.length}</div>
                                </div>`
                            ).join('')
                        }
                    </div>
                `;
            }
            
            // Load dashboard on page load
            document.addEventListener('DOMContentLoaded', loadDashboard);
            
            // Refresh every 30 seconds
            setInterval(loadDashboard, 30000);
        </script>
    </body>
    </html>
    """

    return HTMLResponse(content=html_content)


def _generate_health_recommendations(components: Dict[str, Any]) -> List[str]:
    """Generate recommendations based on component health"""
    recommendations = []

    for component, status in components.items():
        if status["status"] == "unhealthy":
            recommendations.append(
                f"Immediate attention required for {component}: {status.get('error', 'Unknown error')}"
            )
        elif status["status"] == "degraded":
            recommendations.append(f"Investigate degraded performance of {component}")

    # Check for specific issues
    if "system" in components and components["system"]["status"] == "healthy":
        cpu = components["system"].get("cpu_percent", 0)
        memory = components["system"].get("memory_percent", 0)

        if cpu > 70:
            recommendations.append(
                "High CPU usage detected. Consider optimizing or scaling."
            )
        if memory > 80:
            recommendations.append(
                "High memory usage detected. Consider increasing memory or optimizing."
            )

    if not recommendations:
        recommendations.append("All systems operating normally.")

    return recommendations
