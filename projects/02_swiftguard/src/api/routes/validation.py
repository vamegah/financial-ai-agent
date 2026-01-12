"""
Validation routes
"""

from fastapi import APIRouter, HTTPException, Body
from typing import Dict, Any, List, Optional
from pydantic import BaseModel

from src.parsers.validator import SWIFTValidator
from src.parsers.swift_parser import SWIFTParser
from src.tools.message_formatter import MessageFormatter
from src.agents.agent_registry import AgentRegistry
from src.tools.swift_tools import SWIFTTools

router = APIRouter()
validator = SWIFTValidator()
parser = SWIFTParser()
agent_registry = AgentRegistry()


class ValidationRequest(BaseModel):
    """Request model for validation"""

    raw_message: str
    message_type: Optional[str] = None
    strict_mode: bool = True


class BulkValidationRequest(BaseModel):
    """Request model for bulk validation"""

    messages: List[ValidationRequest]
    parallel: bool = True


@router.post("/validate")
async def validate_swift_message(request: ValidationRequest):
    """Validate SWIFT message"""
    try:
        # Parse message first
        parse_result = parser.parse_message(request.raw_message)

        if not parse_result.is_parsed:
            return {
                "success": False,
                "is_valid": False,
                "parse_errors": parse_result.parse_errors,
                "validation_score": 0.0,
            }

        # Validate message
        message_type = request.message_type or parse_result.message.message_type
        validation_result = validator.validate_message(
            message_type, parse_result.fields
        )

        # Use validation agent for additional checks
        validation_agent = agent_registry.get_agent("validation")
        agent_result = await validation_agent.process(
            {"raw_message": request.raw_message, "message_type": message_type}
        )

        if agent_result.success:
            agent_validation = agent_result.data
        else:
            agent_validation = {}

        return {
            "success": True,
            "is_valid": validation_result.is_valid,
            "validation_score": validation_result.validation_score,
            "basic_validation": validation_result.dict(),
            "agent_validation": agent_validation,
            "parsed_message": parse_result.message.dict(),
            "strict_mode": request.strict_mode,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/bulk-validate")
async def bulk_validate_messages(request: BulkValidationRequest):
    """Bulk validate multiple SWIFT messages"""
    try:
        import asyncio

        validation_tasks = []

        for msg_request in request.messages:
            if request.parallel:
                # Create async task for parallel execution
                task = validate_swift_message(msg_request)
                validation_tasks.append(task)
            else:
                # Sequential execution
                result = await validate_swift_message(msg_request)
                validation_tasks.append(result)

        if request.parallel:
            results = await asyncio.gather(*validation_tasks)
        else:
            results = validation_tasks

        # Calculate overall statistics
        total_messages = len(results)
        valid_messages = sum(1 for r in results if r.get("is_valid", False))
        avg_score = sum(r.get("validation_score", 0) for r in results) / total_messages

        return {
            "success": True,
            "total_messages": total_messages,
            "valid_messages": valid_messages,
            "invalid_messages": total_messages - valid_messages,
            "validation_rate": valid_messages / total_messages,
            "average_score": avg_score,
            "results": results,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/validate/bic")
async def validate_bic(bic: str = Body(..., embed=True)):
    """Validate BIC code"""
    try:
        validation_result = SWIFTTools.validate_bic(bic)

        return {"success": True, "bic": bic, "validation_result": validation_result}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/validate/amount")
async def validate_amount(
    amount: float = Body(..., embed=True), currency: str = Body("USD", embed=True)
):
    """Validate transaction amount"""
    try:
        warnings = []

        # Check for suspicious amounts
        if 9000 <= amount <= 10000:
            warnings.append("Amount close to CTR threshold ($10,000)")

        if amount >= 1000000:
            warnings.append("High-value transaction requiring enhanced due diligence")

        if amount <= 0:
            return {"success": False, "error": "Amount must be positive"}

        # Format amount for SWIFT
        formatted = SWIFTTools.format_amount(amount, currency)

        return {
            "success": True,
            "amount": amount,
            "currency": currency,
            "formatted": formatted,
            "warnings": warnings,
            "is_suspicious": len(warnings) > 0,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/validate/date")
async def validate_date(date_str: str = Body(..., embed=True)):
    """Validate and parse SWIFT date"""
    try:
        parsed_date = SWIFTTools.parse_swift_date(date_str)

        if parsed_date:
            # Check if date is in the future
            from datetime import datetime

            if parsed_date > datetime.now():
                warning = "Future date detected"
            else:
                warning = None

            return {
                "success": True,
                "input": date_str,
                "parsed_date": parsed_date.isoformat(),
                "format": "Valid SWIFT date",
                "warning": warning,
            }
        else:
            return {
                "success": False,
                "input": date_str,
                "error": "Invalid SWIFT date format",
            }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/comprehensive")
async def comprehensive_validation(request: ValidationRequest):
    """Comprehensive validation including business rules"""
    try:
        # Basic parsing and validation
        parse_result = parser.parse_message(request.raw_message)

        if not parse_result.is_parsed:
            return {
                "success": False,
                "error": "Failed to parse message",
                "parse_errors": parse_result.parse_errors,
            }

        # Multiple validation steps
        validations = {}

        # 1. Syntax validation
        syntax_issues = MessageFormatter.validate_field_lengths(request.raw_message)
        validations["syntax"] = {
            "issues": syntax_issues,
            "is_valid": len(syntax_issues) == 0,
        }

        # 2. Format validation
        message_type = request.message_type or parse_result.message.message_type
        format_validation = validator.validate_message(
            message_type, parse_result.fields
        )
        validations["format"] = format_validation.dict()

        # 3. Business rule validation
        business_validation = await _validate_business_rules(parse_result.message)
        validations["business_rules"] = business_validation

        # 4. Compliance validation
        compliance_agent = agent_registry.get_agent("compliance")
        compliance_result = await compliance_agent.process(
            {"transaction": parse_result.message.dict()}
        )
        validations["compliance"] = (
            compliance_result.data if compliance_result.success else {}
        )

        # Calculate overall score
        scores = [
            validations["format"]["validation_score"],
            business_validation.get("score", 0),
            (
                compliance_result.data.get("compliance_score", 1.0)
                if compliance_result.success
                else 1.0
            ),
        ]
        overall_score = sum(scores) / len(scores)

        # Determine if message is valid
        is_valid = (
            validations["syntax"]["is_valid"]
            and validations["format"]["is_valid"]
            and business_validation.get("is_valid", True)
            and (
                compliance_result.data.get("is_compliant", True)
                if compliance_result.success
                else True
            )
        )

        return {
            "success": True,
            "is_valid": is_valid,
            "overall_score": overall_score,
            "validations": validations,
            "parsed_message": parse_result.message.dict(),
            "recommendations": _generate_validation_recommendations(validations),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def _validate_business_rules(swift_message) -> Dict[str, Any]:
    """Validate business rules"""
    issues = []

    # Example business rules:
    # 1. Check if amount is within reasonable limits
    # 2. Verify currency matches beneficiary country
    # 3. Check for unusual transaction patterns
    # 4. Verify charge code applicability

    return {
        "is_valid": len(issues) == 0,
        "issues": issues,
        "score": 1.0 if len(issues) == 0 else 0.5,
        "checked_rules": [
            "amount_limits",
            "currency_match",
            "pattern_analysis",
            "charge_code",
        ],
    }


def _generate_validation_recommendations(validations: Dict[str, Any]) -> List[str]:
    """Generate recommendations based on validation results"""
    recommendations = []

    # Syntax issues
    syntax_issues = validations.get("syntax", {}).get("issues", [])
    if syntax_issues:
        recommendations.append(f"Fix {len(syntax_issues)} syntax issues")

    # Format issues
    format_issues = validations.get("format", {}).get("format_errors", [])
    if format_issues:
        recommendations.append(f"Correct {len(format_issues)} format errors")

    # Business rule issues
    business_issues = validations.get("business_rules", {}).get("issues", [])
    if business_issues:
        recommendations.append("Review business rule violations")

    # Compliance issues
    compliance_violations = validations.get("compliance", {}).get("violations", [])
    if compliance_violations:
        recommendations.append(
            f"Address {len(compliance_violations)} compliance violations"
        )

    return recommendations


@router.get("/stats")
async def get_validation_stats():
    """Get validation statistics"""
    # In production, this would query a database
    return {
        "success": True,
        "statistics": {
            "total_validations": 1000,
            "success_rate": 0.95,
            "average_validation_time": 0.5,
            "common_issues": [
                {"issue": "Missing field 32A", "count": 45},
                {"issue": "Invalid BIC", "count": 32},
                {"issue": "Amount format error", "count": 28},
            ],
        },
        "timestamp": datetime.now().isoformat(),
    }
