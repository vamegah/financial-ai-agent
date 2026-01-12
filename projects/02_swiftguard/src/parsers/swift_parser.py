"""
SWIFT Message Parser
"""

import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from src.models.swift_models import SWIFTMessage, ParsedField
from src.core.swift_standards import SWIFTBlock


@dataclass
class ParseResult:
    """Result of SWIFT parsing"""

    message: SWIFTMessage
    fields: List[ParsedField]
    parse_errors: List[str]
    is_parsed: bool


class SWIFTParser:
    """Main SWIFT Parser"""

    # Regular expressions for SWIFT parsing
    BLOCK_PATTERN = r"\{([1-5]):([^\}]*)\}"
    FIELD_PATTERN = r"^:([0-9]{2}[A-Z]?):(.+)$"
    HEADER_PATTERN = r"^([IO])(\d{3})([A-Z0-9]{12})(\d{4})(\d{6})?$"

    def __init__(self):
        self.field_validators = {}

    def parse_message(self, raw_message: str) -> ParseResult:
        """Parse raw SWIFT message"""
        parse_errors = []

        try:
            # Extract blocks
            blocks = SWIFTBlock.extract_blocks(raw_message)

            # Parse basic header (block 1)
            basic_header = self._parse_basic_header(blocks.get("1", ""))

            # Parse application header (block 2)
            app_header = self._parse_application_header(blocks.get("2", ""))

            # Parse message type from application header
            message_type = self._extract_message_type(app_header)

            # Parse text block (block 4)
            text_fields = self._parse_text_block(blocks.get("4", ""))

            # Create SWIFT message
            swift_message = SWIFTMessage(
                raw_message=raw_message,
                message_type=message_type,
                sender_bic=app_header.get("sender_bic", ""),
                receiver_bic=app_header.get("receiver_bic", ""),
                message_priority=app_header.get("priority", "N"),
                direction=app_header.get("direction", "I"),
                basic_header=basic_header,
                application_header=app_header,
                text_block={field.tag: field.content for field in text_fields},
            )

            return ParseResult(
                message=swift_message,
                fields=text_fields,
                parse_errors=parse_errors,
                is_parsed=True,
            )

        except Exception as e:
            parse_errors.append(f"Parse error: {str(e)}")
            return ParseResult(
                message=None, fields=[], parse_errors=parse_errors, is_parsed=False
            )

    def _parse_basic_header(self, block_content: str) -> Dict[str, str]:
        """Parse basic header block (block 1)"""
        # Format: {1:F01BANKBEBBAXXX1234567890}
        match = re.match(r"^F(\d{2})([A-Z0-9]{12})(\d{5})(\d{6})?$", block_content)
        if match:
            return {
                "application_id": "F" + match.group(1),
                "service_id": match.group(1),
                "logical_terminal": match.group(2),
                "session_number": match.group(3),
                "sequence_number": match.group(4) if match.group(4) else "000000",
            }
        return {}

    def _parse_application_header(self, block_content: str) -> Dict[str, str]:
        """Parse application header block (block 2)"""
        # Format: I103BANKBEBBAXXXN or O103BANKBEBBXXXXN
        match = re.match(self.HEADER_PATTERN, block_content)
        if match:
            return {
                "direction": match.group(1),
                "message_type": match.group(2),
                "receiver_bic": match.group(3) if match.group(1) == "I" else "",
                "sender_bic": match.group(3) if match.group(1) == "O" else "",
                "priority": match.group(4),
                "delivery_monitoring": (
                    match.group(5) if len(match.groups()) > 4 else None
                ),
            }
        return {}

    def _extract_message_type(self, app_header: Dict[str, str]) -> str:
        """Extract message type from application header"""
        return app_header.get("message_type", "")

    def _parse_text_block(self, text_block: str) -> List[ParsedField]:
        """Parse text block fields"""
        fields = []
        lines = text_block.split("\n")

        current_tag = None
        current_content = []
        line_number = 1

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Check if this is a new field
            field_match = re.match(self.FIELD_PATTERN, line)
            if field_match:
                # Save previous field if exists
                if current_tag:
                    field = ParsedField(
                        tag=current_tag,
                        content="".join(current_content),
                        line_number=line_number,
                        is_mandatory=self._is_mandatory_field(current_tag),
                    )
                    fields.append(field)

                # Start new field
                current_tag = field_match.group(1)
                current_content = [field_match.group(2)]
            elif current_tag:
                # Continuation of current field
                current_content.append(line)

            line_number += 1

        # Add last field
        if current_tag:
            field = ParsedField(
                tag=current_tag,
                content="".join(current_content),
                line_number=line_number,
                is_mandatory=self._is_mandatory_field(current_tag),
            )
            fields.append(field)

        return fields

    def _is_mandatory_field(self, field_tag: str) -> bool:
        """Check if field is mandatory for common message types"""
        mandatory_fields = {
            "103": ["20", "32A", "50A", "59", "71A"],
            "202": ["20", "21", "32A", "53A", "56A", "57A", "58A"],
            "940": ["20", "25", "28C", "60F", "62F"],
            "950": ["20", "25", "28C", "60F", "62F"],
        }

        # For simplicity, check against MT103
        return field_tag in mandatory_fields.get("103", [])
