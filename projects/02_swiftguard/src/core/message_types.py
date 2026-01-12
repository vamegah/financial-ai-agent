"""
SWIFT Message Type Definitions
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
from enum import Enum


class Priority(Enum):
    NORMAL = "N"
    URGENT = "U"
    SYSTEM = "S"


class MessageDirection(Enum):
    INCOMING = "I"
    OUTGOING = "O"


@dataclass
class MT103Structure:
    """MT103 Message Structure"""

    mandatory_fields = ["20", "32A", "50A", "59", "71A"]
    optional_fields = ["21", "23B", "23E", "26T", "33B", "36", "70", "71F", "71G", "72"]

    @staticmethod
    def get_field_descriptions() -> Dict[str, str]:
        return {
            "20": "Transaction Reference Number",
            "21": "Related Reference",
            "23B": "Bank Operation Code",
            "32A": "Value Date/Currency/Amount",
            "33B": "Original Ordered Amount",
            "50A": "Ordering Customer",
            "52A": "Ordering Institution",
            "53A": "Sender's Correspondent",
            "54A": "Receiver's Correspondent",
            "56A": "Intermediary",
            "57A": "Account With Institution",
            "59": "Beneficiary Customer",
            "70": "Remittance Information",
            "71A": "Details of Charges",
            "71F": "Sender's Charges",
            "71G": "Receiver's Charges",
            "72": "Sender to Receiver Information",
            "77B": "Regulatory Reporting",
        }


@dataclass
class MT202Structure:
    """MT202 Message Structure"""

    mandatory_fields = ["20", "21", "32A", "53A", "56A", "57A", "58A"]
    optional_fields = ["52A", "72"]


class MessageCategory:
    """SWIFT Message Categories"""

    CATEGORIES = {
        "1": "Customer Payments and Cheques",
        "2": "Financial Institution Transfers",
        "3": "Treasury Markets",
        "4": "Collections and Cash Letters",
        "5": "Securities Markets",
        "6": "Treasury Markets",
        "7": "Documentary Credits and Guarantees",
        "8": "Travellers Cheques",
        "9": "Cash Management and Customer Status",
    }

    @staticmethod
    def get_category(message_type: str) -> str:
        """Get category from message type"""
        category_code = message_type[0]
        return MessageCategory.CATEGORIES.get(category_code, "Unknown")

    @staticmethod
    def get_risk_level(message_type: str) -> str:
        """Get inherent risk level for message type"""
        risk_mapping = {
            "103": "HIGH",  # Customer transfers
            "202": "HIGH",  # Bank transfers
            "299": "MEDIUM",  # Free format
            "950": "LOW",  # Statements
            "940": "LOW",  # Customer statements
            "101": "MEDIUM",  # Request for transfer
            "910": "LOW",  # Credit confirmation
            "900": "LOW",  # Debit confirmation
            "210": "MEDIUM",  # Notice to receive
            "456": "MEDIUM",  # Cheque advice
        }
        return risk_mapping.get(message_type, "MEDIUM")
