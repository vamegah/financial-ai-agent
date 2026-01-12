from src.agents.base_agent import BaseAgent
from src.models.transaction_models import EnrichedTransaction
from src.models.compliance_models import SanctionsCheck, ComplianceStatus
from src.tools.database_tools import SanctionsDatabase
from typing import Dict, Any
import json


class SanctionsScreeningAgent(BaseAgent):
    """Agent specializing in sanctions and watchlist screening"""

    def __init__(self):
        super().__init__(
            name="Sanctions Screening Agent",
            role="""Expert sanctions compliance officer with deep knowledge of 
                   OFAC, UN, EU, and global sanctions lists. Specializes in 
                   entity matching and fuzzy name matching algorithms.""",
        )
        self.sanctions_db = SanctionsDatabase()

    def generate_prompt(self, transaction: EnrichedTransaction) -> str:
        """Generate sanctions screening prompt"""
        # Get sanctions data from database
        sender_matches = self.sanctions_db.search_entity(transaction.sender_name)
        recipient_matches = self.sanctions_db.search_entity(transaction.recipient_name)

        prompt = f"""Screen these entities against global sanctions lists:

ENTITIES TO SCREEN:
1. SENDER:
   - Name: {transaction.sender_name}
   - Country: {transaction.sender_country}
   - Account: {transaction.sender_account}
   
2. RECIPIENT:
   - Name: {transaction.recipient_name}
   - Country: {transaction.recipient_country}
   - Account: {transaction.recipient_account}

PRELIMINARY DATABASE MATCHES:
Sender matches: {len(sender_matches)}
Recipient matches: {len(recipient_matches)}

SCREENING INSTRUCTIONS:
1. Apply fuzzy matching considering:
   - Name variations
   - Aliases
   - Transliterations
   - Partial matches
2. Consider geographic risk factors
3. Check for politically exposed persons (PEPs)
4. Verify against:
   - OFAC SDN List
   - UN Security Council Sanctions
   - EU Consolidated List
   - Local sanctions lists
5. Calculate match confidence

ANALYSIS CRITERIA:
- Exact name match = high confidence
- Partial match with location correlation = medium confidence
- Partial match only = low confidence
- No match = clear

OUTPUT FORMAT (JSON):
{{
    "screened_entities": [str],
    "matches": [
        {{
            "entity": str,
            "match_type": "exact"|"partial"|"fuzzy",
            "confidence": float,
            "sanctions_list": str,
            "reason": str
        }}
    ],
    "confidence": float,
    "source_lists": [str],
    "is_cleared": bool,
    "screening_notes": str
}}"""

        return prompt

    def parse_response(self, response: str) -> SanctionsCheck:
        """Parse LLM response into SanctionsCheck"""
        data = json.loads(response)

        return SanctionsCheck(
            screened_entities=data["screened_entities"],
            matches=data.get("matches", []),
            match_type=data.get("match_type"),
            confidence=data["confidence"],
            source_lists=data["source_lists"],
            is_cleared=data["is_cleared"],
            screening_notes=data.get("screening_notes"),
        )
