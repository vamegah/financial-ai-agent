"""
SWIFT Standards and Formats
"""

from enum import Enum
from typing import Dict, List, Optional, Any
from datetime import datetime
import re


class SWIFTMessageType(str, Enum):
    """SWIFT Message Type (MT) Categories"""

    MT103 = "103"  # Single Customer Credit Transfer
    MT202 = "202"  # General Financial Institution Transfer
    MT299 = "299"  # Free Format Message
    MT950 = "950"  # Statement Message
    MT940 = "940"  # Customer Statement Message
    MT101 = "101"  # Request for Transfer
    MT910 = "910"  # Confirmation of Credit
    MT900 = "900"  # Confirmation of Debit
    MT210 = "210"  # Notice to Receive
    MT456 = "456"  # Advice of Cheque


class SWIFTCurrency(str, Enum):
    """ISO 4217 Currency Codes"""

    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    JPY = "JPY"
    CHF = "CHF"
    CAD = "CAD"
    AUD = "AUD"
    CNY = "CNY"


class SWIFTField:
    """SWIFT Field Structure"""

    @staticmethod
    def validate_field(field_tag: str, field_content: str) -> bool:
        """Validate SWIFT field format"""
        field_validators = {
            "20": lambda x: len(x) <= 16 and re.match(r"^[A-Z0-9]+$", x),
            "21": lambda x: len(x) <= 16 and re.match(r"^[A-Z0-9]+$", x),
            "32A": lambda x: bool(re.match(r"^\d{6}[A-Z]{3}\d{1,15},\d{0,2}$", x)),
            "50A": lambda x: len(x) <= 35,
            "52A": lambda x: len(x) <= 35,
            "53A": lambda x: len(x) <= 35,
            "54A": lambda x: len(x) <= 35,
            "56A": lambda x: len(x) <= 35,
            "57A": lambda x: len(x) <= 35,
            "59": lambda x: len(x) <= 35,
            "70": lambda x: len(x) <= 35,
            "71A": lambda x: x in ["SHA", "BEN", "OUR"],
            "72": lambda x: len(x) <= 35,
        }

        if field_tag in field_validators:
            return field_validators[field_tag](field_content)
        return True

    @staticmethod
    def parse_field_32A(content: str) -> Dict[str, Any]:
        """Parse field 32A: Value Date/Currency/Amount"""
        try:
            # Format: YYMMDDCURRENCYAMOUNT
            date_part = content[:6]
            currency = content[6:9]
            amount = content[9:]

            return {
                "value_date": datetime.strptime(date_part, "%y%m%d"),
                "currency": currency,
                "amount": float(amount.replace(",", ".")),
            }
        except Exception:
            return {}


class SWIFTBlock:
    """SWIFT Message Blocks"""

    BLOCK_TYPES = {
        "1": "Basic Header Block",
        "2": "Application Header Block",
        "3": "User Header Block",
        "4": "Text Block",
        "5": "Trailer Block",
    }

    @staticmethod
    def extract_blocks(swift_message: str) -> Dict[str, str]:
        """Extract SWIFT blocks from message"""
        blocks = {}
        current_block = None
        current_content = []

        for line in swift_message.split("\n"):
            if line.startswith("{"):
                if current_block:
                    blocks[current_block] = "\n".join(current_content)
                block_id = line[1]
                current_block = block_id
                current_content = [line[3:]] if len(line) > 3 else []
            elif current_block:
                current_content.append(line)

        if current_block:
            blocks[current_block] = "\n".join(current_content)

        return blocks
