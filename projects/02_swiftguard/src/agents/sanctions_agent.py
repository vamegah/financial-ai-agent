"""
Sanctions Screening Agent
"""

from typing import Dict, Any, List, Optional
from src.agents.base_agent import BaseAgent, AgentConfiguration, AgentResponse
from src.models.compliance_models import SanctionsMatch, ComplianceResult
import json


class SanctionsAgent(BaseAgent):
    """Agent specializing in sanctions screening"""

    def __init__(self, api_key: Optional[str] = None):
        config = AgentConfiguration(
            name="SANCTIONS_SCREENER",
            role="OFAC Compliance Officer specializing in global sanctions screening",
            model="gpt-4",
            temperature=0.1,
        )
        super().__init__(config, api_key)

    def _get_expertise_description(self) -> str:
        return """Expert in global sanctions regimes including OFAC, EU, UN, and HM Treasury.
        Specialized in PEP (Politically Exposed Persons) screening, adverse media monitoring,
        and sanctions evasion detection. Proficient in name matching algorithms and
        geographic risk assessment."""

    async def process(self, input_data: Dict[str, Any]) -> AgentResponse:
        """Screen transaction for sanctions violations"""
        errors = self.validate_input(input_data)
        if errors:
            return AgentResponse(
                success=False, error=f"Input validation failed: {', '.join(errors)}"
            )

        transaction = input_data.get("transaction")
        parties = input_data.get("parties", [])
        sanctions_db = input_data.get("sanctions_database", {})

        try:
            prompt = self._create_sanctions_prompt(transaction, parties, sanctions_db)
            response = await self._call_llm(prompt, ComplianceResult)

            if response.success:
                # Integrate with real sanctions API (simulated)
                api_results = await self._call_sanctions_api(parties)
                response.data = self._merge_results(response.data, api_results)

            return response

        except Exception as e:
            return AgentResponse(
                success=False, error=f"Sanctions screening failed: {str(e)}"
            )

    def _create_sanctions_prompt(
        self,
        transaction: Dict[str, Any],
        parties: List[Dict[str, Any]],
        sanctions_db: Dict[str, Any],
    ) -> str:
        """Create prompt for sanctions screening"""
        return f"""
        Screen this transaction against global sanctions lists using ReACT framework.
        
        TRANSACTION:
        {json.dumps(transaction, indent=2)}
        
        PARTIES INVOLVED:
        {json.dumps(parties, indent=2)}
        
        SANCTIONS DATABASE EXCERPT:
        {json.dumps(sanctions_db, indent=2)}
        
        Use the ReACT framework:
        Thought: I need to screen all parties against sanctions lists
        Action: Check OFAC SDN list for exact and fuzzy matches
        Observation: [Simulated matches]
        
        Thought: I need to check for PEP exposure
        Action: Screen against PEP databases
        Observation: [PEP screening results]
        
        Thought: I need to assess geographic risk
        Action: Check beneficiary countries against high-risk jurisdictions
        Observation: [Country risk assessment]
        
        Thought: I need to check for sanctions evasion patterns
        Action: Analyze transaction structure for evasion attempts
        Observation: [Evasion pattern analysis]
        
        Provide comprehensive sanctions screening report including:
        - Sanctions matches with confidence scores
        - PEP exposures
        - Geographic risk assessment
        - Recommended actions
        - Regulatory citations
        """

    async def _call_sanctions_api(
        self, parties: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Call sanctions screening API (simulated)"""
        # In production, this would integrate with real APIs like:
        # WorldCheck, Refinitiv, Dow Jones, etc.

        simulated_results = {
            "sanctions_matches": [],
            "pep_matches": [],
            "adverse_media_matches": [],
        }

        for party in parties:
            name = party.get("name", "").upper()

            # Simulated matches based on keywords
            sanctions_keywords = ["IRAN", "NORTH KOREA", "SYRIA", "RUSSIA", "TERROR"]
            pep_keywords = [
                "MINISTER",
                "AMBASSADOR",
                "PRESIDENT",
                "GOVERNMENT",
                "OFFICIAL",
            ]

            for keyword in sanctions_keywords:
                if keyword in name:
                    simulated_results["sanctions_matches"].append(
                        {
                            "list_name": "OFAC SDN",
                            "entity_name": name,
                            "match_score": 0.85,
                            "entity_type": "ORGANIZATION",
                            "reason": f"Contains sanctioned jurisdiction keyword: {keyword}",
                        }
                    )

            for keyword in pep_keywords:
                if keyword in name:
                    simulated_results["pep_matches"].append(
                        {
                            "list_name": "PEP Database",
                            "entity_name": name,
                            "match_score": 0.75,
                            "entity_type": "INDIVIDUAL",
                            "reason": f"Contains PEP indicator: {keyword}",
                        }
                    )

        return simulated_results

    def _merge_results(
        self, llm_results: Dict[str, Any], api_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Merge LLM and API results"""
        merged = llm_results.copy()

        # Add API results
        merged["sanctions_matches"].extend(api_results.get("sanctions_matches", []))
        merged["pep_matches"].extend(api_results.get("pep_matches", []))
        merged["adverse_media_matches"].extend(
            api_results.get("adverse_media_matches", [])
        )

        # Update compliance decision
        total_matches = (
            len(merged["sanctions_matches"])
            + len(merged["pep_matches"])
            + len(merged["adverse_media_matches"])
        )

        if total_matches > 0:
            merged["is_compliant"] = False
            merged["decision"] = "HOLD" if total_matches == 1 else "REJECT"
            merged["compliance_score"] = max(0.0, 1.0 - (total_matches * 0.2))

        return merged

    def _get_required_input_fields(self) -> List[str]:
        return ["transaction", "parties"]
