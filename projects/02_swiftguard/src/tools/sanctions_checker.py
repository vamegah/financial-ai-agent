"""
Sanctions checking tools
"""

from typing import Dict, List, Optional, Any
import aiohttp
import asyncio
from datetime import datetime
from fuzzywuzzy import fuzz


class SanctionsChecker:
    """Sanctions list checking tools"""

    def __init__(self, sanctions_api_url: str, api_key: str):
        self.sanctions_api_url = sanctions_api_url
        self.api_key = api_key
        self.session = None
        self.local_cache = {}  # Simple in-memory cache

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(
            headers={"X-API-Key": self.api_key, "Content-Type": "application/json"}
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    async def check_sanctions(
        self, name: str, entity_type: str = "INDIVIDUAL", country: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Check name against sanctions lists"""

        # Check cache first
        cache_key = f"{name}_{entity_type}_{country}"
        if cache_key in self.local_cache:
            return self.local_cache[cache_key]

        try:
            async with self.session.post(
                f"{self.sanctions_api_url}/check",
                json={"name": name, "entity_type": entity_type, "country": country},
            ) as response:
                if response.status == 200:
                    results = await response.json()
                    self.local_cache[cache_key] = results
                    return results
                else:
                    # Fall back to fuzzy matching
                    return await self._fuzzy_match_sanctions(name, entity_type, country)

        except Exception as e:
            # Fall back to fuzzy matching
            return await self._fuzzy_match_sanctions(name, entity_type, country)

    async def _fuzzy_match_sanctions(
        self, name: str, entity_type: str, country: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Fallback fuzzy matching for sanctions"""

        # Simulated sanctions database
        sanctions_db = [
            {
                "name": "BAD ACTOR LLC",
                "list": "OFAC",
                "country": "IR",
                "type": "ORGANIZATION",
            },
            {
                "name": "ILLEGAL ENTERPRISES INC",
                "list": "EU",
                "country": "SY",
                "type": "ORGANIZATION",
            },
            {"name": "JOHN DOE", "list": "UN", "country": "KP", "type": "INDIVIDUAL"},
            {
                "name": "JANE SMITH",
                "list": "OFAC",
                "country": "IR",
                "type": "INDIVIDUAL",
            },
        ]

        matches = []
        name_upper = name.upper()

        for entry in sanctions_db:
            # Filter by type and country if provided
            if entity_type and entry["type"] != entity_type:
                continue

            if country and entry["country"] != country:
                continue

            # Calculate fuzzy match score
            score = fuzz.ratio(name_upper, entry["name"])

            if score > 70:  # Threshold for potential match
                matches.append(
                    {
                        "matched_name": entry["name"],
                        "match_score": score / 100.0,
                        "list_name": entry["list"],
                        "entity_type": entry["type"],
                        "country": entry["country"],
                        "reason": f"Fuzzy match {score}%",
                    }
                )

        return matches

    async def check_pep(
        self, name: str, country: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Check for Politically Exposed Persons"""
        try:
            async with self.session.post(
                f"{self.sanctions_api_url}/pep/check",
                json={"name": name, "country": country},
            ) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    return self._simulate_pep_check(name, country)

        except Exception as e:
            return self._simulate_pep_check(name, country)

    def _simulate_pep_check(
        self, name: str, country: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Simulate PEP check"""
        # Simulated PEP database
        pep_keywords = [
            "MINISTER",
            "AMBASSADOR",
            "PRESIDENT",
            "GOVERNOR",
            "SENATOR",
            "MAYOR",
            "JUDGE",
            "GENERAL",
            "ADMIRAL",
            "DIRECTOR",
        ]

        matches = []
        name_upper = name.upper()

        for keyword in pep_keywords:
            if keyword in name_upper:
                matches.append(
                    {
                        "matched_name": name,
                        "match_score": 0.8,
                        "list_name": "PEP Database",
                        "entity_type": "INDIVIDUAL",
                        "country": country,
                        "reason": f"Contains PEP keyword: {keyword}",
                    }
                )
                break

        return matches

    async def check_adverse_media(
        self, name: str, entity_type: str = "INDIVIDUAL"
    ) -> List[Dict[str, Any]]:
        """Check for adverse media mentions"""
        try:
            async with self.session.post(
                f"{self.sanctions_api_url}/media/check",
                json={"name": name, "entity_type": entity_type},
            ) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    return []

        except Exception as e:
            return []

    async def batch_check(
        self, entities: List[Dict[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Batch check multiple entities"""
        results = {
            "sanctions_matches": [],
            "pep_matches": [],
            "adverse_media_matches": [],
        }

        # Create tasks for all checks
        sanctions_tasks = []
        pep_tasks = []
        media_tasks = []

        for entity in entities:
            name = entity.get("name", "")
            entity_type = entity.get("type", "INDIVIDUAL")
            country = entity.get("country")

            sanctions_tasks.append(self.check_sanctions(name, entity_type, country))
            pep_tasks.append(self.check_pep(name, country))
            media_tasks.append(self.check_adverse_media(name, entity_type))

        # Execute all checks in parallel
        sanctions_results, pep_results, media_results = await asyncio.gather(
            asyncio.gather(*sanctions_tasks),
            asyncio.gather(*pep_tasks),
            asyncio.gather(*media_tasks),
        )

        # Flatten results
        for sanctions_list in sanctions_results:
            results["sanctions_matches"].extend(sanctions_list)

        for pep_list in pep_results:
            results["pep_matches"].extend(pep_list)

        for media_list in media_results:
            results["adverse_media_matches"].extend(media_list)

        return results

    def clear_cache(self):
        """Clear local cache"""
        self.local_cache.clear()
