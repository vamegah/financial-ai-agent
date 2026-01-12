"""
SWIFT message formatting tools
"""

from typing import Dict, List, Optional, Any
import re
from datetime import datetime


class MessageFormatter:
    """SWIFT message formatting and validation tools"""

    @staticmethod
    def format_swift_message(blocks: Dict[str, str]) -> str:
        """Format SWIFT message from blocks"""
        swift_message = ""

        # Block 1: Basic Header
        if "1" in blocks:
            swift_message += f"{{1:{blocks['1']}}}\n"

        # Block 2: Application Header
        if "2" in blocks:
            swift_message += f"{{2:{blocks['2']}}}\n"

        # Block 3: User Header (optional)
        if "3" in blocks:
            swift_message += f"{{3:{blocks['3']}}}\n"

        # Block 4: Text Block
        if "4" in blocks:
            swift_message += f"{{4:{blocks['4']}}}\n"

        # Block 5: Trailer
        if "5" in blocks:
            swift_message += f"{{5:{blocks['5']}}}\n"

        return swift_message

    @staticmethod
    def create_mt103(transaction_data: Dict[str, Any]) -> str:
        """Create MT103 message from transaction data"""

        # Field 20: Transaction Reference Number
        field_20 = f":20:{transaction_data.get('reference', 'REF' + datetime.now().strftime('%Y%m%d%H%M%S'))}"

        # Field 23B: Bank Operation Code
        field_23b = ":23B:CRED"  # Credit

        # Field 32A: Value Date/Currency/Amount
        value_date = transaction_data.get(
            "value_date", datetime.now().strftime("%y%m%d")
        )
        currency = transaction_data.get("currency", "USD")
        amount = transaction_data.get("amount", 0)
        amount_str = (
            f"{amount:,.2f}".replace(",", "X").replace(".", ",").replace("X", "")
        )
        field_32a = f":32A:{value_date}{currency}{amount_str}"

        # Field 50A: Ordering Customer
        ordering_customer = transaction_data.get("ordering_customer", {})
        if ordering_customer.get("account"):
            field_50a = f":50A:/{ordering_customer['account']}\n{ordering_customer.get('name', '')}"
        else:
            field_50a = f":50A:{ordering_customer.get('name', '')}"

        # Field 59: Beneficiary Customer
        beneficiary = transaction_data.get("beneficiary", {})
        if beneficiary.get("account"):
            field_59 = f":59:/{beneficiary['account']}\n{beneficiary.get('name', '')}"
            if beneficiary.get("address"):
                field_59 += f"\n{beneficiary['address']}"
        else:
            field_59 = f":59:{beneficiary.get('name', '')}"

        # Field 70: Remittance Information
        remittance = transaction_data.get("remittance_info", "")
        field_70 = f":70:{remittance}" if remittance else ""

        # Field 71A: Details of Charges
        charges = transaction_data.get("charges", "SHA")
        field_71a = f":71A:{charges}"

        # Assemble text block
        text_block = f"{field_20}\n{field_23b}\n{field_32a}\n{field_50a}\n{field_59}"
        if field_70:
            text_block += f"\n{field_70}"
        text_block += f"\n{field_71a}"

        # Create message blocks
        blocks = {
            "1": "F01SENDERBICXXXXXN",  # Basic header
            "2": f"I103RECEIVERBICXXXN",  # Application header
            "4": text_block,
            "5": "{MAC:12345678}{CHK:ABCDEF123456}",  # Trailer
        }

        return MessageFormatter.format_swift_message(blocks)

    @staticmethod
    def prettify_swift_message(raw_message: str) -> str:
        """Prettify SWIFT message for display"""
        lines = raw_message.split("\n")
        pretty_lines = []

        for line in lines:
            if line.startswith("{"):
                # Block header
                pretty_lines.append(f"\n{'='*60}")
                pretty_lines.append(f"BLOCK {line[1]}: {line[2:].strip('}')}")
                pretty_lines.append("=" * 60)
            elif line.startswith(":"):
                # Field
                field_tag = line[1:4].rstrip(":")
                field_content = line[4:] if len(line) > 4 else ""
                pretty_lines.append(f"  {field_tag}: {field_content}")
            elif line.strip():
                # Continuation line
                pretty_lines.append(f"     {line}")

        return "\n".join(pretty_lines)

    @staticmethod
    def extract_key_fields(swift_message: str) -> Dict[str, Any]:
        """Extract key fields from SWIFT message"""
        fields = {}

        # Extract message type
        type_match = re.search(r"\{2:[IO](\d{3})", swift_message)
        if type_match:
            fields["message_type"] = type_match.group(1)

        # Extract amount from field 32A
        amount_match = re.search(r":32A:\d{6}[A-Z]{3}([\d,]+)", swift_message)
        if amount_match:
            amount_str = amount_match.group(1).replace(",", "")
            try:
                fields["amount"] = float(amount_str)
            except:
                fields["amount"] = 0

        # Extract currency from field 32A
        currency_match = re.search(r":32A:\d{6}([A-Z]{3})", swift_message)
        if currency_match:
            fields["currency"] = currency_match.group(1)

        # Extract reference from field 20
        ref_match = re.search(r":20:([^\n]+)", swift_message)
        if ref_match:
            fields["reference"] = ref_match.group(1).strip()

        # Extract ordering customer from field 50A
        ordering_match = re.search(r":50A:([^\n]+)", swift_message, re.DOTALL)
        if ordering_match:
            fields["ordering_customer"] = ordering_match.group(1).strip()

        # Extract beneficiary from field 59
        beneficiary_match = re.search(r":59:([^\n]+)", swift_message, re.DOTALL)
        if beneficiary_match:
            fields["beneficiary"] = beneficiary_match.group(1).strip()

        return fields

    @staticmethod
    def validate_field_lengths(swift_message: str) -> List[Dict[str, str]]:
        """Validate field lengths against SWIFT standards"""
        issues = []

        # SWIFT field length constraints
        field_lengths = {
            "20": 16,  # Transaction reference
            "21": 16,  # Related reference
            "32A": 35,  # Value date/currency/amount
            "50A": 35,  # Ordering customer
            "59": 35,  # Beneficiary
            "70": 140,  # Remittance info
            "71A": 3,  # Charges
            "72": 210,  # Sender to receiver info
        }

        lines = swift_message.split("\n")
        current_field = None
        current_content = ""

        for line in lines:
            if line.startswith(":"):
                # Check previous field
                if current_field and current_field in field_lengths:
                    if len(current_content) > field_lengths[current_field]:
                        issues.append(
                            {
                                "field": current_field,
                                "length": len(current_content),
                                "max_allowed": field_lengths[current_field],
                                "issue": f"Field {current_field} exceeds maximum length",
                            }
                        )

                # Start new field
                field_match = re.match(r":(\d{2}[A-Z]?):", line)
                if field_match:
                    current_field = field_match.group(1)
                    current_content = line[len(field_match.group(0)) :]
            elif current_field:
                # Continuation line
                current_content += line

        # Check last field
        if current_field and current_field in field_lengths:
            if len(current_content) > field_lengths[current_field]:
                issues.append(
                    {
                        "field": current_field,
                        "length": len(current_content),
                        "max_allowed": field_lengths[current_field],
                        "issue": f"Field {current_field} exceeds maximum length",
                    }
                )

        return issues
