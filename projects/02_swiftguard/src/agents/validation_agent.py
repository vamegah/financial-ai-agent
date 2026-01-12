"""
Validation Agent for SWIFT Messages
"""

from typing import Dict, Any, List, Optional
from src.agents.base_agent import BaseAgent, AgentConfiguration, AgentResponse
from src.models.swift_models import MessageValidationResult
from src.parsers.swift_parser import SWIFTParser
from src.parsers.validator import SWIFTValidator
import json


class ValidationAgent(BaseAgent):
    """Agent specializing in SWIFT message validation"""

    def __init__(self, api_key: Optional[str] = None):
        config = AgentConfiguration(
            name="SWIFT_VALIDATOR",
            role="SWIFT Message Validation Specialist with 15+ years experience in payment processing",
            model="gpt-4",
            temperature=0.0,  # Zero tolerance for validation
        )
        super().__init__(config, api_key)
        self.parser = SWIFTParser()
        self.validator = SWIFTValidator()

    def _get_expertise_description(self) -> str:
        return """Expert in SWIFT message formats, standards, and validation rules.
        Proficient in MT message types, field validation, and business rule checking.
        Skilled in identifying formatting errors, missing mandatory fields, and compliance issues."""

    async def process(self, input_data: Dict[str, Any]) -> AgentResponse:
        """Validate SWIFT message"""
        # Validate input
        errors = self.validate_input(input_data)
        if errors:
            return AgentResponse(
                success=False, error=f"Input validation failed: {', '.join(errors)}"
            )

        raw_message = input_data.get("raw_message")
        message_type = input_data.get("message_type")

        try:
            # Parse message
            parse_result = self.parser.parse_message(raw_message)

            if not parse_result.is_parsed:
                return AgentResponse(
                    success=False,
                    error="Failed to parse SWIFT message",
                    data={"parse_errors": parse_result.parse_errors},
                )

            # Validate message
            validation_result = self.validator.validate_message(
                message_type or parse_result.message.message_type, parse_result.fields
            )

            # Add parsing info to validation result
            validation_result_dict = validation_result.dict()
            validation_result_dict.update(
                {
                    "parsed_message": parse_result.message.dict(),
                    "parsed_fields": [field.dict() for field in parse_result.fields],
                    "parse_success": True,
                }
            )

            return AgentResponse(
                success=True,
                data=validation_result_dict,
                metadata={
                    "message_type": parse_result.message.message_type,
                    "validation_score": validation_result.validation_score,
                    "is_valid": validation_result.is_valid,
                },
            )

        except Exception as e:
            return AgentResponse(success=False, error=f"Validation failed: {str(e)}")

    def _get_required_input_fields(self) -> List[str]:
        return ["raw_message"]

    def _create_validation_prompt(self, swift_message: str) -> str:
        """Create prompt for LLM-based validation"""
        return f"""
        Validate this SWIFT message comprehensively:
        
        MESSAGE:
        {swift_message}
        
        Perform the following validation steps:
        1. Syntax validation (block structure, field format)
        2. Semantic validation (field relationships, business rules)
        3. Compliance validation (regulatory requirements)
        4. Risk assessment (unusual patterns, high-risk indicators)
        
        Provide detailed validation report including:
        - Overall validation status
        - Missing mandatory fields
        - Format errors
        - Business rule violations
        - Risk indicators
        - Recommendations for correction
        
        Format your response as JSON with the specified structure.
        """
