"""
SWIFT-specific tools and utilities
"""

from typing import Dict, List, Optional, Any
import re
from datetime import datetime


class SWIFTTools:
    """Collection of SWIFT-specific tools"""

    @staticmethod
    def extract_bic_country(bic: str) -> Optional[str]:
        """Extract country code from BIC"""
        if len(bic) >= 6:
            return bic[4:6]  # Positions 5-6 are country code
        return None

    @staticmethod
    def validate_bic(bic: str) -> Dict[str, Any]:
        """Validate BIC code"""
        # BIC format: 8 or 11 characters
        # First 4: Bank code, Next 2: Country code, Next 2: Location code, Optional 3: Branch code

        if len(bic) not in [8, 11]:
            return {"valid": False, "error": "BIC must be 8 or 11 characters"}

        if not bic[:4].isalpha():
            return {"valid": False, "error": "First 4 characters must be letters"}

        if not bic[4:6].isalpha():
            return {"valid": False, "error": "Country code must be letters"}

        if not bic[6:8].isalnum():
            return {"valid": False, "error": "Location code must be alphanumeric"}

        if len(bic) == 11 and not bic[8:].isalnum():
            return {"valid": False, "error": "Branch code must be alphanumeric"}

        return {
            "valid": True,
            "bank_code": bic[:4],
            "country_code": bic[4:6],
            "location_code": bic[6:8],
            "branch_code": bic[8:] if len(bic) == 11 else None,
        }

    @staticmethod
    def parse_swift_date(date_str: str) -> Optional[datetime]:
        """Parse SWIFT date formats"""
        try:
            # Common SWIFT date formats
            if len(date_str) == 6:  # YYMMDD
                return datetime.strptime(date_str, "%y%m%d")
            elif len(date_str) == 8:  # YYYYMMDD
                return datetime.strptime(date_str, "%Y%m%d")
        except:
            return None
        return None

    @staticmethod
    def format_amount(amount: float, currency: str = "USD") -> str:
        """Format amount for SWIFT fields"""
        # SWIFT amounts are integers with optional 2 decimal places
        if amount == int(amount):
            return f"{int(amount)},"
        else:
            return f"{amount:.2f}".replace(".", ",")

    @staticmethod
    def generate_mt103_template() -> Dict[str, str]:
        """Generate MT103 template"""
        return {
            "1": "F01BANKBEBBAXXX1234567890",
            "2": "I103BANKBEBBAXXXN",
            "3": "{108:ABCD1234}",
            "4": """:20:REF123456789
:23B:CRED
:32A:240115USD100000,00
:50A:/123456789012
JOHN DOE
:59:/987654321098
JANE SMITH
123 MAIN ST
LONDON
:70:INVOICE 1234
:71A:SHA""",
            "5": "{MAC:12345678}{CHK:ABCDEF123456}",
        }

    @staticmethod
    def detect_message_type(raw_message: str) -> Optional[str]:
        """Detect SWIFT message type from raw message"""
        # Look for application header block
        block_pattern = r"\{2:([IO])(\d{3})"
        match = re.search(block_pattern, raw_message)

        if match:
            return match.group(2)  # Message type is 3 digits

        return None

    @staticmethod
    def calculate_checksum(message: str) -> str:
        """Calculate checksum for SWIFT message (simplified)"""
        import hashlib

        return hashlib.md5(message.encode()).hexdigest()[:8].upper()
