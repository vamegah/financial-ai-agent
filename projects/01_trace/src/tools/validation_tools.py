"""
Validation tools and utilities for TRACE system.
"""

from typing import Dict, Any, List, Optional, Tuple, Callable
from datetime import datetime, timedelta
import re
import json
from decimal import Decimal
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ValidationResult:
    """Result of a validation operation"""

    def __init__(self):
        self.is_valid: bool = True
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.metadata: Dict[str, Any] = {}

    def add_error(self, error: str):
        """Add validation error"""
        self.is_valid = False
        self.errors.append(error)

    def add_warning(self, warning: str):
        """Add validation warning"""
        self.warnings.append(warning)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "is_valid": self.is_valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "metadata": self.metadata,
        }


class ValidationRule:
    """Base validation rule"""

    def __init__(self, field: str, rule_type: str, params: Dict[str, Any] = None):
        self.field = field
        self.rule_type = rule_type
        self.params = params or {}

    def validate(self, data: Dict[str, Any]) -> ValidationResult:
        """Validate data against this rule"""
        result = ValidationResult()

        if self.field not in data:
            result.add_error(f"Field '{self.field}' is required")
            return result

        value = data[self.field]

        try:
            self._validate_value(value, result)
        except Exception as e:
            result.add_error(f"Validation failed for {self.field}: {str(e)}")

        return result

    def _validate_value(self, value: Any, result: ValidationResult):
        """Validate specific value - to be overridden by subclasses"""
        pass


class RequiredRule(ValidationRule):
    """Rule for required fields"""

    def __init__(self, field: str):
        super().__init__(field, "required")

    def _validate_value(self, value: Any, result: ValidationResult):
        if value is None or value == "":
            result.add_error(f"Field '{self.field}' is required")


class TypeRule(ValidationRule):
    """Rule for data type validation"""

    def __init__(self, field: str, expected_type: type):
        super().__init__(field, "type", {"expected_type": expected_type.__name__})
        self.expected_type = expected_type

    def _validate_value(self, value: Any, result: ValidationResult):
        if not isinstance(value, self.expected_type):
            result.add_error(
                f"Field '{self.field}' must be {self.expected_type.__name__}, "
                f"got {type(value).__name__}"
            )


class RangeRule(ValidationRule):
    """Rule for numeric range validation"""

    def __init__(
        self,
        field: str,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
    ):
        params = {}
        if min_val is not None:
            params["min"] = min_val
        if max_val is not None:
            params["max"] = max_val

        super().__init__(field, "range", params)
        self.min_val = min_val
        self.max_val = max_val

    def _validate_value(self, value: Any, result: ValidationResult):
        try:
            num_value = float(value)

            if self.min_val is not None and num_value < self.min_val:
                result.add_error(f"Field '{self.field}' must be >= {self.min_val}")

            if self.max_val is not None and num_value > self.max_val:
                result.add_error(f"Field '{self.field}' must be <= {self.max_val}")

        except (ValueError, TypeError):
            result.add_error(f"Field '{self.field}' must be numeric")


class PatternRule(ValidationRule):
    """Rule for regex pattern validation"""

    def __init__(self, field: str, pattern: str):
        super().__init__(field, "pattern", {"pattern": pattern})
        self.pattern = re.compile(pattern)

    def _validate_value(self, value: Any, result: ValidationResult):
        if not self.pattern.match(str(value)):
            result.add_error(f"Field '{self.field}' does not match required pattern")


class LengthRule(ValidationRule):
    """Rule for string length validation"""

    def __init__(
        self, field: str, min_len: Optional[int] = None, max_len: Optional[int] = None
    ):
        params = {}
        if min_len is not None:
            params["min_len"] = min_len
        if max_len is not None:
            params["max_len"] = max_len

        super().__init__(field, "length", params)
        self.min_len = min_len
        self.max_len = max_len

    def _validate_value(self, value: Any, result: ValidationResult):
        str_value = str(value)

        if self.min_len is not None and len(str_value) < self.min_len:
            result.add_error(
                f"Field '{self.field}' must be at least {self.min_len} characters"
            )

        if self.max_len is not None and len(str_value) > self.max_len:
            result.add_error(
                f"Field '{self.field}' must be at most {self.max_len} characters"
            )


class InListRule(ValidationRule):
    """Rule for value in allowed list"""

    def __init__(self, field: str, allowed_values: List[Any]):
        super().__init__(field, "in_list", {"allowed_values": allowed_values})
        self.allowed_values = allowed_values

    def _validate_value(self, value: Any, result: ValidationResult):
        if value not in self.allowed_values:
            result.add_error(
                f"Field '{self.field}' must be one of: {self.allowed_values}"
            )


class CustomRule(ValidationRule):
    """Rule with custom validation function"""

    def __init__(self, field: str, validator: Callable[[Any], Tuple[bool, str]]):
        super().__init__(field, "custom")
        self.validator = validator

    def _validate_value(self, value: Any, result: ValidationResult):
        is_valid, message = self.validator(value)
        if not is_valid:
            result.add_error(f"Field '{self.field}': {message}")


class DataValidator:
    """Main data validator class"""

    def __init__(self):
        self.rules: List[ValidationRule] = []
        self.custom_validators: Dict[str, Callable] = {}

    def add_rule(self, rule: ValidationRule) -> "DataValidator":
        """Add a validation rule"""
        self.rules.append(rule)
        return self

    def add_custom_validator(self, name: str, validator: Callable):
        """Add custom validator function"""
        self.custom_validators[name] = validator

    def validate(self, data: Dict[str, Any]) -> ValidationResult:
        """Validate data against all rules"""
        result = ValidationResult()

        for rule in self.rules:
            rule_result = rule.validate(data)

            if not rule_result.is_valid:
                result.is_valid = False
                result.errors.extend(rule_result.errors)

            result.warnings.extend(rule_result.warnings)

        # Apply custom validators
        for name, validator in self.custom_validators.items():
            try:
                is_valid, message = validator(data)
                if not is_valid:
                    result.add_error(f"Custom validation '{name}': {message}")
            except Exception as e:
                result.add_error(f"Custom validator '{name}' failed: {str(e)}")

        return result

    def validate_batch(self, data_list: List[Dict[str, Any]]) -> List[ValidationResult]:
        """Validate batch of data"""
        return [self.validate(data) for data in data_list]


class SchemaValidator:
    """JSON schema validator"""

    def __init__(self):
        import jsonschema

        self.jsonschema = jsonschema

    def validate_json_schema(
        self, data: Dict[str, Any], schema: Dict[str, Any]
    ) -> ValidationResult:
        """Validate data against JSON schema"""
        result = ValidationResult()

        try:
            self.jsonschema.validate(instance=data, schema=schema)
            result.metadata["schema_valid"] = True

        except self.jsonschema.ValidationError as e:
            result.add_error(f"Schema validation failed: {e.message}")
            result.metadata["schema_path"] = list(e.path)
            result.metadata["schema_valid"] = False

        except Exception as e:
            result.add_error(f"Schema validation error: {str(e)}")
            result.metadata["schema_valid"] = False

        return result

    def load_schema_from_file(self, filepath: str) -> Dict[str, Any]:
        """Load JSON schema from file"""
        with open(filepath, "r") as f:
            return json.load(f)

    def create_transaction_schema(self) -> Dict[str, Any]:
        """Create transaction JSON schema"""
        return {
            "type": "object",
            "required": [
                "transaction_id",
                "type",
                "amount",
                "currency",
                "sender_id",
                "recipient_id",
            ],
            "properties": {
                "transaction_id": {"type": "string", "pattern": "^[A-Za-z0-9_-]+$"},
                "type": {
                    "type": "string",
                    "enum": [
                        "wire_transfer",
                        "ach_transfer",
                        "credit_card",
                        "debit_card",
                        "cryptocurrency",
                        "check",
                        "cash",
                    ],
                },
                "amount": {"type": "number", "minimum": 0.01},
                "currency": {"type": "string", "pattern": "^[A-Z]{3}$"},
                "sender_id": {"type": "string", "minLength": 1},
                "recipient_id": {"type": "string", "minLength": 1},
                "timestamp": {"type": "string", "format": "date-time"},
                "description": {"type": "string", "maxLength": 500},
            },
            "additionalProperties": True,
        }


class BusinessRuleValidator:
    """Business rule validator for financial transactions"""

    def __init__(self):
        self.thresholds = {
            "daily_limit": 10000.0,
            "weekly_limit": 50000.0,
            "monthly_limit": 200000.0,
            "high_risk_threshold": 5000.0,
            "suspicious_pattern_threshold": 3,
        }

    def validate_transaction_amount(
        self, amount: float, currency: str, customer_tier: str = "standard"
    ) -> ValidationResult:
        """Validate transaction amount against business rules"""
        result = ValidationResult()

        # Convert to USD if needed (simplified)
        usd_amount = self._convert_to_usd(amount, currency)

        # Tier-based limits
        limits = self._get_tier_limits(customer_tier)

        if usd_amount > limits["single_transaction"]:
            result.add_error(
                f"Transaction amount {amount} {currency} exceeds "
                f"single transaction limit for {customer_tier} tier"
            )

        if usd_amount > self.thresholds["high_risk_threshold"]:
            result.add_warning(f"High-value transaction detected: {amount} {currency}")

        return result

    def validate_transaction_frequency(
        self,
        customer_id: str,
        transaction_history: List[Dict[str, Any]],
        new_transaction: Dict[str, Any],
    ) -> ValidationResult:
        """Validate transaction frequency patterns"""
        result = ValidationResult()

        recent_transactions = self._get_recent_transactions(
            transaction_history, hours=24
        )

        if len(recent_transactions) >= self.thresholds["suspicious_pattern_threshold"]:
            result.add_warning(
                f"High frequency detected: {len(recent_transactions)} "
                "transactions in last 24 hours"
            )

        # Check for structuring/smurfing patterns
        if self._detect_structuring_pattern(recent_transactions, new_transaction):
            result.add_error("Potential structuring/smurfing pattern detected")

        return result

    def validate_geographic_risk(
        self, source_country: str, destination_country: str, customer_country: str
    ) -> ValidationResult:
        """Validate geographic risk factors"""
        result = ValidationResult()

        high_risk_countries = ["IR", "KP", "SY", "CU", "VE"]
        sanctioned_countries = ["RU", "BY"]

        if source_country in high_risk_countries:
            result.add_error(f"Source country {source_country} is high-risk")

        if destination_country in high_risk_countries:
            result.add_error(f"Destination country {destination_country} is high-risk")

        if source_country in sanctioned_countries:
            result.add_warning(f"Source country {source_country} is under sanctions")

        if destination_country in sanctioned_countries:
            result.add_warning(
                f"Destination country {destination_country} is under sanctions"
            )

        # Check for cross-border inconsistencies
        if (
            source_country != customer_country
            and destination_country != customer_country
        ):
            result.add_warning(
                "Transaction involves countries different from customer's country"
            )

        return result

    def _convert_to_usd(self, amount: float, currency: str) -> float:
        """Convert amount to USD (simplified)"""
        # In production, use actual exchange rates
        conversion_rates = {
            "USD": 1.0,
            "EUR": 1.1,
            "GBP": 1.3,
            "JPY": 0.007,
            "CNY": 0.14,
        }

        rate = conversion_rates.get(currency.upper(), 1.0)
        return amount * rate

    def _get_tier_limits(self, tier: str) -> Dict[str, float]:
        """Get limits for customer tier"""
        limits = {
            "standard": {"single_transaction": 5000.0, "daily": 10000.0},
            "premium": {"single_transaction": 25000.0, "daily": 50000.0},
            "private": {"single_transaction": 100000.0, "daily": 250000.0},
        }

        return limits.get(tier, limits["standard"])

    def _get_recent_transactions(
        self, transactions: List[Dict[str, Any]], hours: int
    ) -> List[Dict[str, Any]]:
        """Get transactions within time window"""
        cutoff = datetime.utcnow() - timedelta(hours=hours)

        return [
            tx
            for tx in transactions
            if datetime.fromisoformat(tx.get("timestamp", "")) >= cutoff
        ]

    def _detect_structuring_pattern(
        self, recent_transactions: List[Dict[str, Any]], new_transaction: Dict[str, Any]
    ) -> bool:
        """Detect structuring/smurfing patterns"""
        # Check for round amounts just under reporting thresholds
        amount = new_transaction.get("amount", 0)

        # Common structuring amounts
        structuring_amounts = [9500, 9900, 9999]

        if amount in structuring_amounts:
            # Count similar recent transactions
            similar_count = sum(
                1
                for tx in recent_transactions
                if tx.get("amount") in structuring_amounts
            )

            return similar_count >= 2

        return False


class RegulatoryValidator:
    """Regulatory compliance validator"""

    def __init__(self):
        self.regulations = {
            "aml": self._validate_aml,
            "kyc": self._validate_kyc,
            "ofac": self._validate_ofac,
            "fatf": self._validate_fatf,
            "gdpr": self._validate_gdpr,
        }

    def validate_regulatory_compliance(
        self,
        transaction: Dict[str, Any],
        customer_data: Dict[str, Any],
        regulations: List[str],
    ) -> Dict[str, ValidationResult]:
        """Validate against multiple regulations"""
        results = {}

        for reg in regulations:
            if reg in self.regulations:
                validator = self.regulations[reg]
                results[reg] = validator(transaction, customer_data)
            else:
                result = ValidationResult()
                result.add_warning(f"Unknown regulation: {reg}")
                results[reg] = result

        return results

    def _validate_aml(
        self, transaction: Dict[str, Any], customer_data: Dict[str, Any]
    ) -> ValidationResult:
        """Validate Anti-Money Laundering compliance"""
        result = ValidationResult()

        amount = transaction.get("amount", 0)

        # Check for suspicious amounts
        if amount >= 10000:
            result.add_warning(
                f"Transaction amount {amount} triggers AML reporting requirements"
            )

        # Check for unusual patterns
        if self._is_unusual_pattern(transaction, customer_data):
            result.add_warning("Unusual transaction pattern detected")

        # Check for high-risk countries
        source_country = transaction.get("source_country", "")
        dest_country = transaction.get("destination_country", "")

        if self._is_high_risk_country(source_country):
            result.add_warning(f"Source country {source_country} is high-risk")

        if self._is_high_risk_country(dest_country):
            result.add_warning(f"Destination country {dest_country} is high-risk")

        return result

    def _validate_kyc(
        self, transaction: Dict[str, Any], customer_data: Dict[str, Any]
    ) -> ValidationResult:
        """Validate Know Your Customer compliance"""
        result = ValidationResult()

        required_fields = [
            "full_name",
            "date_of_birth",
            "nationality",
            "address",
            "identification_number",
        ]

        missing_fields = []
        for field in required_fields:
            if not customer_data.get(field):
                missing_fields.append(field)

        if missing_fields:
            result.add_error(
                f"KYC information incomplete. Missing: {', '.join(missing_fields)}"
            )

        # Check KYC status
        kyc_status = customer_data.get("kyc_status", "pending")
        if kyc_status != "verified":
            result.add_error(f"KYC status is {kyc_status}, must be 'verified'")

        # Check KYC date
        kyc_date = customer_data.get("kyc_date")
        if kyc_date:
            kyc_datetime = datetime.fromisoformat(kyc_date)
            if (datetime.utcnow() - kyc_datetime).days > 365:
                result.add_warning("KYC verification is over 1 year old")

        return result

    def _validate_ofac(
        self, transaction: Dict[str, Any], customer_data: Dict[str, Any]
    ) -> ValidationResult:
        """Validate OFAC compliance"""
        result = ValidationResult()

        # Check for sanctioned entities
        sender_name = transaction.get("sender_name", "")
        recipient_name = transaction.get("recipient_name", "")

        # Simplified check - in production, use actual OFAC API
        sanctioned_entities = ["TERROR", "NARCOTICS", "WEAPONS"]

        for entity in [sender_name, recipient_name]:
            for sanctioned in sanctioned_entities:
                if sanctioned.lower() in entity.lower():
                    result.add_error(
                        f"Entity name contains potential sanctioned term: {sanctioned}"
                    )

        # Check for sanctioned countries
        countries = [
            transaction.get("source_country", ""),
            transaction.get("destination_country", ""),
        ]

        sanctioned_countries = ["IR", "KP", "SY", "CU", "VE"]

        for country in countries:
            if country in sanctioned_countries:
                result.add_error(f"Country {country} is under OFAC sanctions")

        return result

    def _validate_fatf(
        self, transaction: Dict[str, Any], customer_data: Dict[str, Any]
    ) -> ValidationResult:
        """Validate FATF recommendations"""
        result = ValidationResult()

        # Check for beneficial ownership
        if customer_data.get("customer_type") == "corporate":
            beneficial_owners = customer_data.get("beneficial_owners", [])
            if not beneficial_owners:
                result.add_warning(
                    "Corporate customer missing beneficial ownership information"
                )

        # Check for source of funds
        source_of_funds = transaction.get("source_of_funds", "")
        if not source_of_funds:
            result.add_warning("Transaction missing source of funds information")

        # Check for purpose of transaction
        purpose = transaction.get("description", "")
        if not purpose or len(purpose) < 10:
            result.add_warning("Transaction purpose is insufficiently detailed")

        return result

    def _validate_gdpr(
        self, transaction: Dict[str, Any], customer_data: Dict[str, Any]
    ) -> ValidationResult:
        """Validate GDPR compliance"""
        result = ValidationResult()

        # Check for data minimization
        excessive_data = []
        for field in ["ssn", "passport_number", "tax_id"]:
            if field in transaction and field not in ["sender_id", "recipient_id"]:
                excessive_data.append(field)

        if excessive_data:
            result.add_warning(
                f"Transaction contains excessive personal data: {excessive_data}"
            )

        # Check for data retention flags
        if transaction.get("sensitive_data"):
            result.add_warning("Transaction contains sensitive personal data")

        return result

    def _is_unusual_pattern(
        self, transaction: Dict[str, Any], customer_data: Dict[str, Any]
    ) -> bool:
        """Check for unusual transaction patterns"""
        # Simplified - in production, use ML models
        amount = transaction.get("amount", 0)
        customer_category = customer_data.get("customer_category", "retail")

        if customer_category == "retail" and amount > 50000:
            return True

        if customer_category == "small_business" and amount > 200000:
            return True

        return False

    def _is_high_risk_country(self, country_code: str) -> bool:
        """Check if country is high-risk"""
        high_risk_countries = [
            "AF",
            "IQ",
            "LY",
            "SO",
            "SD",
            "SY",
            "YE",
            "IR",
            "KP",
            "CU",
            "VE",
        ]

        return country_code in high_risk_countries


class TransactionValidator:
    """Comprehensive transaction validator"""

    def __init__(self):
        self.data_validator = DataValidator()
        self.schema_validator = SchemaValidator()
        self.business_validator = BusinessRuleValidator()
        self.regulatory_validator = RegulatoryValidator()

        # Setup default validation rules
        self._setup_default_rules()

    def _setup_default_rules(self):
        """Setup default validation rules"""
        # Transaction ID rule
        self.data_validator.add_rule(RequiredRule("transaction_id"))
        self.data_validator.add_rule(PatternRule("transaction_id", "^[A-Za-z0-9_-]+$"))

        # Amount rules
        self.data_validator.add_rule(RequiredRule("amount"))
        self.data_validator.add_rule(RangeRule("amount", min_val=0.01))

        # Currency rules
        self.data_validator.add_rule(RequiredRule("currency"))
        self.data_validator.add_rule(PatternRule("currency", "^[A-Z]{3}$"))

    def validate_transaction(
        self,
        transaction: Dict[str, Any],
        customer_data: Optional[Dict[str, Any]] = None,
        regulations: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Comprehensive transaction validation"""
        results = {
            "data_validation": None,
            "schema_validation": None,
            "business_validation": None,
            "regulatory_validation": None,
            "overall_valid": False,
        }

        try:
            # 1. Basic data validation
            data_result = self.data_validator.validate(transaction)
            results["data_validation"] = data_result.to_dict()

            # 2. JSON schema validation
            schema = self.schema_validator.create_transaction_schema()
            schema_result = self.schema_validator.validate_json_schema(
                transaction, schema
            )
            results["schema_validation"] = schema_result.to_dict()

            # 3. Business rule validation
            if customer_data:
                amount_result = self.business_validator.validate_transaction_amount(
                    transaction.get("amount", 0),
                    transaction.get("currency", "USD"),
                    customer_data.get("customer_tier", "standard"),
                )

                # Add frequency validation if history available
                if customer_data.get("transaction_history"):
                    freq_result = (
                        self.business_validator.validate_transaction_frequency(
                            customer_data.get("customer_id"),
                            customer_data.get("transaction_history", []),
                            transaction,
                        )
                    )
                    # Merge results
                    amount_result.errors.extend(freq_result.errors)
                    amount_result.warnings.extend(freq_result.warnings)
                    amount_result.is_valid = (
                        amount_result.is_valid and freq_result.is_valid
                    )

                results["business_validation"] = amount_result.to_dict()

            # 4. Regulatory validation
            if customer_data and regulations:
                reg_results = self.regulatory_validator.validate_regulatory_compliance(
                    transaction, customer_data, regulations
                )
                results["regulatory_validation"] = {
                    reg: result.to_dict() for reg, result in reg_results.items()
                }

            # Determine overall validity
            overall_valid = (
                data_result.is_valid
                and schema_result.is_valid
                and (
                    not results["business_validation"]
                    or results["business_validation"]["is_valid"]
                )
            )

            results["overall_valid"] = overall_valid

            # Compile all errors and warnings
            all_errors = []
            all_warnings = []

            for result in [data_result, schema_result]:
                all_errors.extend(result.errors)
                all_warnings.extend(result.warnings)

            if results["business_validation"]:
                all_errors.extend(results["business_validation"]["errors"])
                all_warnings.extend(results["business_validation"]["warnings"])

            if results["regulatory_validation"]:
                for reg_result in results["regulatory_validation"].values():
                    all_errors.extend(reg_result.get("errors", []))
                    all_warnings.extend(reg_result.get("warnings", []))

            results["all_errors"] = all_errors
            results["all_warnings"] = all_warnings

        except Exception as e:
            logger.error(f"Transaction validation failed: {str(e)}")
            results["validation_error"] = str(e)
            results["overall_valid"] = False

        return results

    def validate_batch(
        self,
        transactions: List[Dict[str, Any]],
        customer_data_map: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Validate batch of transactions"""
        return [
            self.validate_transaction(
                tx,
                (
                    customer_data_map.get(tx.get("customer_id"))
                    if customer_data_map
                    else None
                ),
            )
            for tx in transactions
        ]
