from typing import Dict, Any, List, Optional
from datetime import datetime
import re
from decimal import Decimal
import logging

from src.models.validation_models import ValidationGate, ValidationResult

logger = logging.getLogger(__name__)


class ValidationManager:
    """Manager for validation gates between workflow stages"""

    def __init__(self):
        self.validators = {
            "exists": self._validate_exists,
            "range": self._validate_range,
            "regex": self._validate_regex,
            "type": self._validate_type,
            "in_list": self._validate_in_list,
            "custom": self._validate_custom,
        }

    def validate(self, gate_id: str, data: Dict[str, Any]) -> ValidationResult:
        """Validate data against a specific gate"""
        # Get gate configuration (in production, from database)
        gate = self._get_gate_config(gate_id)

        errors = []
        warnings = []

        for rule in gate.validation_rules:
            validator = self.validators.get(rule.get("type"))
            if validator:
                try:
                    result = validator(data, rule)
                    if result.get("error"):
                        errors.append(result["error"])
                    if result.get("warning"):
                        warnings.append(result["warning"])
                except Exception as e:
                    errors.append(f"Validation error: {str(e)}")
            else:
                warnings.append(f"Unknown validator type: {rule.get('type')}")

        return ValidationResult(
            gate_id=gate_id,
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            metadata={
                "validated_at": datetime.utcnow().isoformat(),
                "data_fields": list(data.keys()),
            },
        )

    def _get_gate_config(self, gate_id: str) -> ValidationGate:
        """Get gate configuration (simplified)"""
        gates = {
            "enrichment_complete": ValidationGate(
                gate_id="enrichment_complete",
                stage="enrichment",
                required_models=["Transaction"],
                validation_rules=[
                    {"field": "sender_risk_score", "type": "exists"},
                    {"field": "recipient_risk_score", "type": "exists"},
                    {"field": "sender_risk_score", "type": "range", "min": 0, "max": 1},
                ],
            )
        }

        return gates.get(
            gate_id,
            ValidationGate(
                gate_id=gate_id,
                stage="unknown",
                required_models=[],
                validation_rules=[],
            ),
        )

    def _validate_exists(
        self, data: Dict[str, Any], rule: Dict
    ) -> Dict[str, Optional[str]]:
        """Validate field exists"""
        field = rule.get("field")
        if field not in data or data[field] is None:
            return {"error": f"Field '{field}' is required"}
        return {}

    def _validate_range(
        self, data: Dict[str, Any], rule: Dict
    ) -> Dict[str, Optional[str]]:
        """Validate numeric range"""
        field = rule.get("field")
        value = data.get(field)

        if value is None:
            return {}

        try:
            num_value = float(value)

            if "min" in rule and num_value < rule["min"]:
                return {"error": f"Field '{field}' must be >= {rule['min']}"}

            if "max" in rule and num_value > rule["max"]:
                return {"error": f"Field '{field}' must be <= {rule['max']}"}

        except (ValueError, TypeError):
            return {"error": f"Field '{field}' must be numeric"}

        return {}

    def _validate_regex(
        self, data: Dict[str, Any], rule: Dict
    ) -> Dict[str, Optional[str]]:
        """Validate against regex pattern"""
        field = rule.get("field")
        pattern = rule.get("pattern")
        value = data.get(field)

        if value and pattern:
            if not re.match(pattern, str(value)):
                return {"error": f"Field '{field}' does not match pattern"}

        return {}

    def _validate_type(
        self, data: Dict[str, Any], rule: Dict
    ) -> Dict[str, Optional[str]]:
        """Validate data type"""
        field = rule.get("field")
        expected_type = rule.get("expected_type")
        value = data.get(field)

        if value is not None:
            actual_type = type(value).__name__
            if actual_type != expected_type:
                return {
                    "warning": f"Field '{field}' is {actual_type}, expected {expected_type}"
                }

        return {}

    def _validate_in_list(
        self, data: Dict[str, Any], rule: Dict
    ) -> Dict[str, Optional[str]]:
        """Validate value is in allowed list"""
        field = rule.get("field")
        allowed_values = rule.get("values", [])
        value = data.get(field)

        if value and value not in allowed_values:
            return {"error": f"Field '{field}' must be one of: {allowed_values}"}

        return {}

    def _validate_custom(
        self, data: Dict[str, Any], rule: Dict
    ) -> Dict[str, Optional[str]]:
        """Custom validation function"""
        # In production, this would call a custom validation function
        return {}
