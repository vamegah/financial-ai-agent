"""
SWIFT Message Validator
"""

from typing import Dict, List, Optional, Tuple
from src.models.swift_models import MessageValidationResult, ParsedField
from src.core.swift_standards import SWIFTField
from src.core.message_types import MT103Structure, MessageCategory


class SWIFTValidator:
    """Validate SWIFT messages"""

    def __init__(self):
        self.message_structures = {
            "103": MT103Structure(),
            "202": MT103Structure(),  # Using same for simplicity
            "940": MT103Structure(),
            "950": MT103Structure(),
        }

    def validate_message(
        self, message_type: str, fields: List[ParsedField]
    ) -> MessageValidationResult:
        """Validate SWIFT message"""
        validation_result = MessageValidationResult(
            message_id=(
                fields[0].content if fields and fields[0].tag == "20" else "UNKNOWN"
            )
        )

        # Check mandatory fields
        self._check_mandatory_fields(message_type, fields, validation_result)

        # Validate field formats
        self._validate_field_formats(fields, validation_result)

        # Check business rules
        self._validate_business_rules(message_type, fields, validation_result)

        # Calculate validation score
        validation_result.validation_score = self._calculate_validation_score(
            validation_result
        )
        validation_result.is_valid = validation_result.validation_score >= 0.8

        return validation_result

    def _check_mandatory_fields(
        self,
        message_type: str,
        fields: List[ParsedField],
        result: MessageValidationResult,
    ):
        """Check for missing mandatory fields"""
        if message_type in self.message_structures:
            structure = self.message_structures[message_type]
            found_fields = {field.tag for field in fields}

            for mandatory_field in structure.mandatory_fields:
                if mandatory_field not in found_fields:
                    result.missing_mandatory_fields.append(mandatory_field)

    def _validate_field_formats(
        self, fields: List[ParsedField], result: MessageValidationResult
    ):
        """Validate field formats"""
        for field in fields:
            if not SWIFTField.validate_field(field.tag, field.content):
                result.format_errors.append(
                    {
                        "field": field.tag,
                        "content": (
                            field.content[:50] + "..."
                            if len(field.content) > 50
                            else field.content
                        ),
                        "error": "Invalid format",
                    }
                )
                field.validation_status = "INVALID"
            else:
                field.validation_status = "VALID"

    def _validate_business_rules(
        self,
        message_type: str,
        fields: List[ParsedField],
        result: MessageValidationResult,
    ):
        """Validate business rules"""
        # Extract amount from field 32A
        amount = self._extract_amount(fields)

        if amount:
            # Check for structuring (multiple transactions just below threshold)
            if 9000 <= amount <= 10000:  # Just below $10k CTR threshold
                result.warnings.append(
                    {
                        "rule": "CTR_THRESHOLD",
                        "description": "Amount close to CTR threshold ($10,000)",
                        "recommendation": "Check for structuring patterns",
                    }
                )

            # Check for high-value transactions
            if amount > 1000000:  # $1M threshold
                result.warnings.append(
                    {
                        "rule": "HIGH_VALUE",
                        "description": "Transaction exceeds high-value threshold",
                        "recommendation": "Enhanced due diligence required",
                    }
                )

        # Check beneficiary country risk
        beneficiary_country = self._extract_beneficiary_country(fields)
        if beneficiary_country in self._get_high_risk_countries():
            result.warnings.append(
                {
                    "rule": "HIGH_RISK_COUNTRY",
                    "description": f"Beneficiary country {beneficiary_country} is high-risk",
                    "recommendation": "Sanctions screening and enhanced due diligence",
                }
            )

    def _extract_amount(self, fields: List[ParsedField]) -> Optional[float]:
        """Extract amount from field 32A"""
        for field in fields:
            if field.tag == "32A":
                try:
                    # Format: YYMMDDCURRENCYAMOUNT
                    amount_str = field.content[9:].replace(",", "")
                    return float(amount_str)
                except:
                    return None
        return None

    def _extract_beneficiary_country(self, fields: List[ParsedField]) -> Optional[str]:
        """Extract beneficiary country from field 59"""
        for field in fields:
            if field.tag == "59":
                # Look for country code in beneficiary information
                # This is simplified - in reality would parse BIC or address
                return None  # Placeholder
        return None

    def _get_high_risk_countries(self) -> List[str]:
        """Get list of high-risk countries"""
        return ["IR", "KP", "SY", "VE", "ZW", "MM", "SD", "BY", "CU"]

    def _calculate_validation_score(self, result: MessageValidationResult) -> float:
        """Calculate validation score (0.0 to 1.0)"""
        base_score = 1.0

        # Deductions for errors
        if result.missing_mandatory_fields:
            base_score -= 0.2 * len(result.missing_mandatory_fields)

        if result.format_errors:
            base_score -= 0.1 * len(result.format_errors)

        if result.syntax_errors:
            base_score -= 0.15 * len(result.syntax_errors)

        return max(0.0, min(1.0, base_score))
