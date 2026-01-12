"""
Logging configuration for TRACE system.
"""

import logging
import logging.config
import json
import yaml
from typing import Dict, Any, Optional
from datetime import datetime, timezone
import sys
import os


class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def format(self, record):
        """Format log record as JSON"""

        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Add extra data if present
        if hasattr(record, "data"):
            log_data["data"] = record.data

        if hasattr(record, "audit"):
            log_data["audit"] = record.audit

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
                "traceback": self.formatException(record.exc_info),
            }

        return json.dumps(log_data, default=str)


class ColorFormatter(logging.Formatter):
    """Color formatter for console output"""

    COLORS = {
        "DEBUG": "\033[36m",  # Cyan
        "INFO": "\033[32m",  # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",  # Red
        "CRITICAL": "\033[41m",  # Red background
    }
    RESET = "\033[0m"

    def format(self, record):
        """Format with colors"""
        color = self.COLORS.get(record.levelname, self.RESET)
        message = super().format(record)
        return f"{color}{message}{self.RESET}"


def setup_logging(
    config_path: Optional[str] = None,
    log_level: str = "INFO",
    log_to_file: bool = False,
    log_dir: str = "logs",
):
    """Setup logging configuration"""

    if config_path and os.path.exists(config_path):
        # Load from config file
        with open(config_path, "r") as f:
            if config_path.endswith(".yaml") or config_path.endswith(".yml"):
                config = yaml.safe_load(f)
            else:
                config = json.load(f)

        logging.config.dictConfig(config)

    else:
        # Default configuration
        handlers = []

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_formatter = ColorFormatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        console_handler.setFormatter(console_formatter)
        handlers.append(console_handler)

        # File handler if enabled
        if log_to_file:
            os.makedirs(log_dir, exist_ok=True)

            # Application logs
            app_file_handler = logging.FileHandler(
                os.path.join(
                    log_dir,
                    f"trace_{datetime.now(timezone.utc).strftime('%Y%m%d')}.log",
                )
            )
            app_formatter = StructuredFormatter()
            app_file_handler.setFormatter(app_formatter)
            handlers.append(app_file_handler)

            # Error logs
            error_file_handler = logging.FileHandler(
                os.path.join(
                    log_dir,
                    f"trace_error_{datetime.now(timezone.utc).strftime('%Y%m%d')}.log",
                )
            )
            error_file_handler.setLevel(logging.ERROR)
            error_file_handler.setFormatter(app_formatter)
            handlers.append(error_file_handler)

            # Audit logs
            audit_file_handler = logging.FileHandler(
                os.path.join(
                    log_dir,
                    f"trace_audit_{datetime.now(timezone.utc).strftime('%Y%m%d')}.log",
                )
            )
            audit_file_handler.setLevel(logging.INFO)
            audit_logger = logging.getLogger("audit")
            audit_logger.addHandler(audit_file_handler)
            audit_logger.setLevel(logging.INFO)
            audit_logger.propagate = False

        # Configure root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, log_level))

        # Remove existing handlers
        root_logger.handlers.clear()

        # Add new handlers
        for handler in handlers:
            root_logger.addHandler(handler)

    # Set specific log levels for noisy libraries
    logging.getLogger("uvicorn").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Get logger with structured logging support"""
    logger = logging.getLogger(name)

    # Add custom method for structured logging
    def structured_log(level, message, **kwargs):
        extra = {"data": kwargs} if kwargs else {}
        logger.log(level, message, extra=extra)

    logger.structured_log = structured_log

    return logger


class PerformanceLogger:
    """Logger for performance metrics"""

    def __init__(self, logger_name: str = "performance"):
        self.logger = get_logger(logger_name)
        self.metrics = {}

    def start_timer(self, operation: str):
        """Start timer for operation"""
        self.metrics[operation] = {
            "start_time": datetime.now(timezone.utc),
            "end_time": None,
            "duration": None,
        }

    def stop_timer(self, operation: str) -> float:
        """Stop timer and return duration"""
        if operation not in self.metrics:
            return 0.0

        end_time = datetime.now(timezone.utc)
        start_time = self.metrics[operation]["start_time"]
        duration = (end_time - start_time).total_seconds()

        self.metrics[operation].update({"end_time": end_time, "duration": duration})

        return duration

    def log_metric(self, metric_name: str, value: float, **kwargs):
        """Log performance metric"""
        metric_data = {
            "metric": metric_name,
            "value": value,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        metric_data.update(kwargs)

        self.logger.structured_log(
            logging.INFO, f"Performance metric: {metric_name} = {value}", **metric_data
        )

    def log_operation(
        self, operation: str, duration: float, success: bool = True, **kwargs
    ):
        """Log operation performance"""
        operation_data = {
            "operation": operation,
            "duration_ms": round(duration * 1000, 2),
            "success": success,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        operation_data.update(kwargs)

        level = logging.INFO if success else logging.ERROR

        self.logger.structured_log(
            level,
            f"Operation: {operation} - Duration: {duration:.3f}s",
            **operation_data,
        )


def setup_audit_logging(log_dir: str = "logs"):
    """Setup audit logging configuration"""

    os.makedirs(log_dir, exist_ok=True)

    # Create audit logger
    audit_logger = logging.getLogger("audit")
    audit_logger.setLevel(logging.INFO)
    audit_logger.propagate = False

    # Remove existing handlers
    audit_logger.handlers.clear()

    # File handler for audit logs
    audit_file = os.path.join(
        log_dir, f"audit_{datetime.now(timezone.utc).strftime('%Y%m%d')}.log"
    )
    file_handler = logging.FileHandler(audit_file)
    file_formatter = StructuredFormatter()
    file_handler.setFormatter(file_formatter)
    audit_logger.addHandler(file_handler)

    # Console handler for important audit events
    console_handler = logging.StreamHandler(sys.stdout)
    # Only warnings and above to console
    console_handler.setLevel(logging.WARNING)
    console_formatter = ColorFormatter(
        "%(asctime)s - AUDIT - %(levelname)s - %(message)s"
    )
    console_handler.setFormatter(console_formatter)
    audit_logger.addHandler(console_handler)

    return audit_logger
