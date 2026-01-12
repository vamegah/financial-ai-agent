"""
Field Extractor for SWIFT Messages
"""

from typing import Dict, List, Optional, Any
import re
from src.models.swift_models import ParsedField
from src.core.swift_standards import SWIFTField


class FieldExtractor:
    """Extract and validate SWIFT fields"""

    def __init__(self):
        self.extractors = {
            "20": self._extract_field_20,
            "21": self._extract_field_21,
            "32A": self._extract_field_32A,
            "50A": self._extract_field_50A,
            "52A": self._extract_field_52A,
            "53A": self._extract_field_53A,
            "54A": self._extract_field_54A,
            "56A": self._extract_field_56A,
            "57A": self._extract_field_57A,
            "59": self._extract_field_59,
            "70": self._extract_field_70,
            "71A": self._extract_field_71A,
            "72": self._extract_field_72,
        }

    def extract_transaction_data(self, fields: List[ParsedField]) -> Dict[str, Any]:
        """Extract transaction data from fields"""
        transaction_data = {}

        for field in fields:
            if field.tag in self.extractors:
                try:
                    result = self.extractors[field.tag](field.content)
                    transaction_data[field.tag] = {
                        "raw": field.content,
                        "parsed": result,
                        "validation_status": "VALID" if result else "INVALID",
                    }
                except Exception as e:
                    transaction_data[field.tag] = {
                        "raw": field.content,
                        "parsed": None,
                        "validation_status": "ERROR",
                        "error": str(e),
                    }

        return transaction_data

    def _extract_field_20(self, content: str) -> Dict[str, str]:
        """Extract field 20: Transaction Reference Number"""
        return {
            "reference": content.strip(),
            "length": len(content),
            "is_numeric": content.isdigit(),
        }

    def _extract_field_21(self, content: str) -> Dict[str, str]:
        """Extract field 21: Related Reference"""
        return {"related_reference": content.strip(), "length": len(content)}

    def _extract_field_32A(self, content: str) -> Dict[str, Any]:
        """Extract field 32A: Value Date/Currency/Amount"""
        parsed = SWIFTField.parse_field_32A(content)
        if parsed:
            return parsed
        return {}

    def _extract_field_50A(self, content: str) -> Dict[str, str]:
        """Extract field 50A: Ordering Customer"""
        return self._extract_party_field(content)

    def _extract_field_52A(self, content: str) -> Dict[str, str]:
        """Extract field 52A: Ordering Institution"""
        return self._extract_party_field(content)

    def _extract_field_53A(self, content: str) -> Dict[str, str]:
        """Extract field 53A: Sender's Correspondent"""
        return self._extract_party_field(content)

    def _extract_field_54A(self, content: str) -> Dict[str, str]:
        """Extract field 54A: Receiver's Correspondent"""
        return self._extract_party_field(content)

    def _extract_field_56A(self, content: str) -> Dict[str, str]:
        """Extract field 56A: Intermediary"""
        return self._extract_party_field(content)

    def _extract_field_57A(self, content: str) -> Dict[str, str]:
        """Extract field 57A: Account With Institution"""
        return self._extract_party_field(content)

    def _extract_field_59(self, content: str) -> Dict[str, str]:
        """Extract field 59: Beneficiary Customer"""
        return self._extract_party_field(content)

    def _extract_field_70(self, content: str) -> Dict[str, str]:
        """Extract field 70: Remittance Information"""
        return {
            "remittance_info": content.strip(),
            "has_invoice_ref": bool(re.search(r"INV[-\s]*\d+", content, re.IGNORECASE)),
            "has_contract_ref": bool(
                re.search(r"CONTRACT|CTR", content, re.IGNORECASE)
            ),
        }

    def _extract_field_71A(self, content: str) -> Dict[str, str]:
        """Extract field 71A: Details of Charges"""
        valid_codes = ["SHA", "BEN", "OUR"]
        code = content.strip()
        return {
            "charge_code": code,
            "is_valid": code in valid_codes,
            "description": self._get_charge_description(code),
        }

    def _extract_field_72(self, content: str) -> Dict[str, List[str]]:
        """Extract field 72: Sender to Receiver Information"""
        lines = content.split("\n")
        return {
            "info_lines": lines,
            "has_instruction": any(line.startswith("/INS/") for line in lines),
            "has_beneficiary_info": any(line.startswith("/BEN/") for line in lines),
        }

    def _extract_party_field(self, content: str) -> Dict[str, Optional[str]]:
        """Extract party information from field"""
        # Format could be: /account/name or BIC or name
        if content.startswith("/"):
            # Has account number
            parts = content.split("/")
            if len(parts) >= 3:
                return {
                    "account": parts[1],
                    "name": parts[2] if len(parts) > 2 else None,
                    "has_account": True,
                }
        elif len(content) == 8 or len(content) == 11:
            # Could be BIC
            return {"bic": content, "name": None, "has_account": False}

        return {"name": content, "account": None, "has_account": False}

    def _get_charge_description(self, code: str) -> str:
        """Get description for charge code"""
        descriptions = {
            "SHA": "Charges shared between ordering customer and beneficiary",
            "BEN": "Charges borne by beneficiary",
            "OUR": "Charges borne by ordering customer",
        }
        return descriptions.get(code, "Unknown charge code")
