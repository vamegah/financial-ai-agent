"""
Logging middleware for TRACE API.
"""

import time
import logging
import json
from fastapi import Request
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
import uuid

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class LoggingMiddleware:
    """Middleware for structured logging of API requests"""

    def __init__(
        self,
        app,
        log_request_body: bool = False,
        log_response_body: bool = False,
        exclude_paths: Optional[list] = None,
    ):
        self.app = app
        self.log_request_body = log_request_body
        self.log_response_body = log_response_body
        self.exclude_paths = exclude_paths or [
            "/health",
            "/metrics",
            "/docs",
            "/redoc",
            "/openapi.json",
        ]

    async def __call__(self, scope, receive, send):
        """Process request with logging"""
        from starlette.requests import Request
        from starlette.types import ASGIApp, Receive, Send, Scope

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive)

        # Skip logging for excluded paths
        if request.url.path in self.exclude_paths:
            await self.app(scope, receive, send)
            return

        # Generate request ID
        request_id = str(uuid.uuid4())

        # Log request
        log_data = {
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": "request",
            "method": scope.get("method"),
            "path": scope.get("path"),
            "client": scope.get("client"),
        }
        logger.info(json.dumps(log_data))

        # Process request
        start_time = time.time()
        status_code = 500

        async def send_wrapper(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message.get("status", 500)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as e:
            process_time = time.time() - start_time
            log_data = {
                "request_id": request_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "type": "exception",
                "method": scope.get("method"),
                "path": scope.get("path"),
                "error": str(e),
                "process_time": process_time,
            }
            logger.error(json.dumps(log_data))
            raise

        # Log response
        process_time = time.time() - start_time
        log_data = {
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": "response",
            "method": scope.get("method"),
            "path": scope.get("path"),
            "status": status_code,
            "process_time": process_time,
        }
        logger.info(json.dumps(log_data))

    async def _log_request(self, request: Request, request_id: str):
        """Log incoming request"""

        log_data = {
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": "request",
            "method": request.method,
            "url": str(request.url),
            "client_ip": request.client.host if request.client else None,
            "user_agent": request.headers.get("user-agent"),
            "referer": request.headers.get("referer"),
            "content_type": request.headers.get("content-type"),
            "content_length": request.headers.get("content-length"),
        }

        # Add user info if available
        if hasattr(request.state, "user"):
            log_data["user_id"] = request.state.user.get("user_id")
            log_data["user_roles"] = request.state.user.get("roles", [])

        # Log request body if enabled and not too large
        if self.log_request_body and request.method in ["POST", "PUT", "PATCH"]:
            try:
                body = await request.body()
                if len(body) < 10000:  # Don't log very large bodies
                    log_data["request_body"] = body.decode()
            except Exception:
                log_data["request_body"] = "[Unable to read body]"

        logger.info("API Request", extra={"data": log_data})

    async def _log_response(
        self, request: Request, response, process_time: float, request_id: str
    ):
        """Log response"""

        log_data = {
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": "response",
            "method": request.method,
            "url": str(request.url),
            "status_code": response.status_code,
            "process_time_ms": round(process_time * 1000, 2),
            "content_length": response.headers.get("content-length"),
            "content_type": response.headers.get("content-type"),
        }

        # Add user info if available
        if hasattr(request.state, "user"):
            log_data["user_id"] = request.state.user.get("user_id")

        # Log response body if enabled
        if self.log_response_body and response.status_code >= 400:
            try:
                body = b"".join([chunk async for chunk in response.body_iterator])
                # Reset iterator for response
                response.body_iterator = iter([body])

                if len(body) < 5000:  # Don't log very large bodies
                    log_data["response_body"] = body.decode()
            except Exception:
                log_data["response_body"] = "[Unable to read body]"

        # Determine log level based on status code
        if response.status_code >= 500:
            logger.error("API Error Response", extra={"data": log_data})
        elif response.status_code >= 400:
            logger.warning("API Client Error", extra={"data": log_data})
        else:
            logger.info("API Response", extra={"data": log_data})

    async def _log_exception(
        self,
        request: Request,
        exception: Exception,
        process_time: float,
        request_id: str,
    ):
        """Log exception"""

        log_data = {
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": "exception",
            "method": request.method,
            "url": str(request.url),
            "exception_type": type(exception).__name__,
            "exception_message": str(exception),
            "process_time_ms": round(process_time * 1000, 2),
        }

        # Add user info if available
        if hasattr(request.state, "user"):
            log_data["user_id"] = request.state.user.get("user_id")

        logger.error("API Exception", extra={"data": log_data}, exc_info=True)


class AuditLogger:
    """Specialized logger for audit trails"""

    def __init__(self):
        self.audit_logger = logging.getLogger("audit")

    def log_transaction_analysis(
        self,
        transaction_id: str,
        analysis_result: Dict[str, Any],
        user_info: Optional[Dict[str, Any]] = None,
    ):
        """Log transaction analysis"""

        audit_data = {
            "event_type": "transaction_analysis",
            "transaction_id": transaction_id,
            "analysis_id": analysis_result.get("workflow_id"),
            "risk_score": analysis_result.get("risk_assessment", {}).get(
                "overall_risk_score"
            ),
            "decision": analysis_result.get("final_decision", {}).get("decision"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if user_info:
            audit_data.update(
                {
                    "user_id": user_info.get("user_id"),
                    "user_roles": user_info.get("roles", []),
                }
            )

        self.audit_logger.info("Transaction Analysis", extra={"audit": audit_data})

    def log_risk_alert(
        self,
        alert_id: str,
        transaction_id: str,
        alert_data: Dict[str, Any],
        triggered_by: Optional[str] = None,
    ):
        """Log risk alert"""

        audit_data = {
            "event_type": "risk_alert",
            "alert_id": alert_id,
            "transaction_id": transaction_id,
            "alert_level": alert_data.get("alert_level"),
            "alert_type": alert_data.get("alert_type"),
            "risk_score": alert_data.get("risk_score"),
            "description": alert_data.get("description"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "triggered_by": triggered_by or "system",
        }

        self.audit_logger.warning("Risk Alert", extra={"audit": audit_data})

    def log_compliance_check(
        self,
        transaction_id: str,
        compliance_result: Dict[str, Any],
        regulations: List[str],
        user_info: Optional[Dict[str, Any]] = None,
    ):
        """Log compliance check"""

        audit_data = {
            "event_type": "compliance_check",
            "transaction_id": transaction_id,
            "regulations": regulations,
            "overall_status": compliance_result.get("overall_status"),
            "violations": compliance_result.get("violations", []),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if user_info:
            audit_data.update(
                {
                    "checked_by": user_info.get("user_id"),
                    "user_role": (
                        user_info.get("roles", [])[0]
                        if user_info.get("roles")
                        else None
                    ),
                }
            )

        self.audit_logger.info("Compliance Check", extra={"audit": audit_data})

    def log_data_access(
        self,
        user_id: str,
        resource_type: str,
        resource_id: str,
        action: str,
        justification: Optional[str] = None,
    ):
        """Log data access"""

        audit_data = {
            "event_type": "data_access",
            "user_id": user_id,
            "resource_type": resource_type,
            "resource_id": resource_id,
            "action": action,
            "justification": justification,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ip_address": "0.0.0.0",  # Would be actual IP in production
        }

        self.audit_logger.info("Data Access", extra={"audit": audit_data})

    def log_system_event(
        self, event_type: str, component: str, severity: str, details: Dict[str, Any]
    ):
        """Log system event"""

        audit_data = {
            "event_type": f"system_{event_type}",
            "component": component,
            "severity": severity,
            "details": details,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if severity == "error":
            self.audit_logger.error("System Event", extra={"audit": audit_data})
        elif severity == "warning":
            self.audit_logger.warning("System Event", extra={"audit": audit_data})
        else:
            self.audit_logger.info("System Event", extra={"audit": audit_data})


# Global audit logger instance
audit_logger = AuditLogger()
