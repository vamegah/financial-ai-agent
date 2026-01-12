"""
API clients for external service integration.
"""

import aiohttp
import asyncio
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
import json
import logging
from dataclasses import dataclass
from enum import Enum
import backoff

logger = logging.getLogger(__name__)


class APIConfig:
    """API configuration"""

    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        timeout: int = 30,
        retry_attempts: int = 3,
        rate_limit: int = 100,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.retry_attempts = retry_attempts
        self.rate_limit = rate_limit


class BaseAPIClient:
    """Base class for API clients"""

    def __init__(self, config: APIConfig):
        self.config = config
        self.session: Optional[aiohttp.ClientSession] = None
        self.request_count = 0
        self.last_request_time = datetime.min

    async def __aenter__(self):
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def initialize(self):
        """Initialize the HTTP session"""
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.config.timeout),
            headers={"User-Agent": "TRACE-Engine/1.0", "Accept": "application/json"},
        )

    async def close(self):
        """Close the HTTP session"""
        if self.session:
            await self.session.close()
            self.session = None

    @backoff.on_exception(
        backoff.expo, (aiohttp.ClientError, asyncio.TimeoutError), max_tries=3
    )
    async def _make_request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        data: Optional[Dict] = None,
        headers: Optional[Dict] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        """Make HTTP request with retry logic"""
        if not self.session:
            raise RuntimeError("API client not initialized")

        # Rate limiting
        await self._respect_rate_limit()

        url = f"{self.config.base_url}/{endpoint.lstrip('/')}"

        request_headers = self._get_default_headers()
        if headers:
            request_headers.update(headers)

        try:
            async with self.session.request(
                method=method,
                url=url,
                params=params,
                json=data,
                headers=request_headers,
            ) as response:
                response_text = await response.text()

                try:
                    response_data = json.loads(response_text)
                except json.JSONDecodeError:
                    response_data = {"raw_response": response_text}

                self.request_count += 1
                self.last_request_time = datetime.utcnow()

                if response.status >= 400:
                    logger.error(
                        f"API request failed: {response.status} - {response_data}"
                    )

                return response.status, response_data

        except asyncio.TimeoutError:
            logger.error(f"API request timed out: {url}")
            raise
        except aiohttp.ClientError as e:
            logger.error(f"API request failed: {str(e)}")
            raise

    async def _respect_rate_limit(self):
        """Implement rate limiting"""
        if self.request_count >= self.config.rate_limit:
            elapsed = (datetime.utcnow() - self.last_request_time).seconds
            if elapsed < 3600:  # Hourly rate limit
                wait_time = 3600 - elapsed
                logger.warning(f"Rate limit reached, waiting {wait_time} seconds")
                await asyncio.sleep(wait_time)
                self.request_count = 0

    def _get_default_headers(self) -> Dict[str, str]:
        """Get default request headers"""
        headers = {"Content-Type": "application/json"}

        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        return headers


class RiskAPI(BaseAPIClient):
    """Client for risk assessment APIs"""

    async def assess_transaction_risk(
        self, transaction_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Assess transaction risk using external API"""
        endpoint = "/api/v1/risk/transaction"

        status, response = await self._make_request(
            method="POST", endpoint=endpoint, data=transaction_data
        )

        if status == 200:
            return {
                "success": True,
                "risk_score": response.get("risk_score", 0.5),
                "risk_level": response.get("risk_level", "medium"),
                "indicators": response.get("risk_indicators", []),
                "confidence": response.get("confidence", 0.8),
            }
        else:
            return {
                "success": False,
                "error": response.get("error", "Unknown error"),
                "fallback_risk": 0.5,
            }

    async def get_customer_risk_profile(
        self, customer_id: str, include_history: bool = False
    ) -> Dict[str, Any]:
        """Get customer risk profile from external service"""
        endpoint = f"/api/v1/risk/customer/{customer_id}"

        params = {}
        if include_history:
            params["include_history"] = "true"

        status, response = await self._make_request(
            method="GET", endpoint=endpoint, params=params
        )

        if status == 200:
            return {
                "success": True,
                "customer_id": customer_id,
                "risk_score": response.get("risk_score"),
                "risk_category": response.get("risk_category"),
                "kyc_status": response.get("kyc_status"),
                "pep_status": response.get("pep_status"),
                "adverse_media": response.get("adverse_media", []),
                "risk_factors": response.get("risk_factors", []),
            }
        else:
            return {
                "success": False,
                "customer_id": customer_id,
                "error": response.get("error", "Customer not found"),
            }

    async def screen_watchlist(
        self,
        entity_name: str,
        entity_type: str = "individual",
        country: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Screen entity against watchlists"""
        endpoint = "/api/v1/risk/watchlist"

        data = {"entity_name": entity_name, "entity_type": entity_type}

        if country:
            data["country"] = country

        status, response = await self._make_request(
            method="POST", endpoint=endpoint, data=data
        )

        if status == 200:
            return {
                "success": True,
                "matches": response.get("matches", []),
                "match_count": len(response.get("matches", [])),
                "highest_confidence": (
                    max([m.get("confidence", 0) for m in response.get("matches", [])])
                    if response.get("matches")
                    else 0
                ),
                "sanctions_lists": response.get("sanctions_lists", []),
            }
        else:
            return {
                "success": False,
                "matches": [],
                "error": response.get("error", "Screening failed"),
            }


class SanctionsAPI(BaseAPIClient):
    """Client for sanctions and compliance APIs"""

    async def check_ofac_sdn(
        self, name: str, address: Optional[str] = None, country: Optional[str] = None
    ) -> Dict[str, Any]:
        """Check OFAC SDN (Specially Designated Nationals) list"""
        endpoint = "/api/v1/sanctions/ofac"

        data = {"name": name}
        if address:
            data["address"] = address
        if country:
            data["country"] = country

        status, response = await self._make_request(
            method="POST", endpoint=endpoint, data=data
        )

        return self._parse_sanctions_response(status, response)

    async def check_un_sanctions(
        self, name: str, country: Optional[str] = None
    ) -> Dict[str, Any]:
        """Check UN Security Council sanctions"""
        endpoint = "/api/v1/sanctions/un"

        data = {"name": name}
        if country:
            data["country"] = country

        status, response = await self._make_request(
            method="POST", endpoint=endpoint, data=data
        )

        return self._parse_sanctions_response(status, response)

    async def check_eu_sanctions(
        self, name: str, country: Optional[str] = None
    ) -> Dict[str, Any]:
        """Check EU Consolidated Sanctions List"""
        endpoint = "/api/v1/sanctions/eu"

        data = {"name": name}
        if country:
            data["country"] = country

        status, response = await self._make_request(
            method="POST", endpoint=endpoint, data=data
        )

        return self._parse_sanctions_response(status, response)

    async def batch_sanctions_check(
        self, entities: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """Batch sanctions check for multiple entities"""
        endpoint = "/api/v1/sanctions/batch"

        data = {"entities": entities}

        status, response = await self._make_request(
            method="POST", endpoint=endpoint, data=data
        )

        if status == 200:
            return {
                "success": True,
                "results": response.get("results", []),
                "summary": response.get("summary", {}),
                "processing_time": response.get("processing_time"),
            }
        else:
            return {
                "success": False,
                "results": [],
                "error": response.get("error", "Batch check failed"),
            }

    def _parse_sanctions_response(
        self, status: int, response: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Parse sanctions API response"""
        if status == 200:
            return {
                "success": True,
                "matches": response.get("matches", []),
                "is_match": len(response.get("matches", [])) > 0,
                "confidence": response.get("confidence", 0.0),
                "source": response.get("source"),
                "timestamp": response.get("timestamp"),
            }
        else:
            return {
                "success": False,
                "matches": [],
                "is_match": False,
                "error": response.get("error", "Sanctions check failed"),
                "confidence": 0.0,
            }


class ComplianceAPI(BaseAPIClient):
    """Client for regulatory compliance APIs"""

    async def verify_kyc(self, customer_data: Dict[str, Any]) -> Dict[str, Any]:
        """Perform KYC verification"""
        endpoint = "/api/v1/compliance/kyc"

        status, response = await self._make_request(
            method="POST", endpoint=endpoint, data=customer_data
        )

        if status == 200:
            return {
                "success": True,
                "kyc_status": response.get("status"),
                "verification_level": response.get("verification_level"),
                "verified_fields": response.get("verified_fields", []),
                "issues": response.get("issues", []),
                "compliance_score": response.get("compliance_score", 0.0),
            }
        else:
            return {
                "success": False,
                "kyc_status": "failed",
                "error": response.get("error", "KYC verification failed"),
            }

    async def aml_screening(
        self, transaction_data: Dict[str, Any], customer_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Perform AML screening"""
        endpoint = "/api/v1/compliance/aml"

        data = {"transaction": transaction_data, "customer": customer_data}

        status, response = await self._make_request(
            method="POST", endpoint=endpoint, data=data
        )

        if status == 200:
            return {
                "success": True,
                "aml_risk": response.get("aml_risk", "low"),
                "risk_score": response.get("risk_score", 0.0),
                "red_flags": response.get("red_flags", []),
                "recommended_action": response.get("recommended_action"),
                "reporting_required": response.get("reporting_required", False),
            }
        else:
            return {
                "success": False,
                "aml_risk": "unknown",
                "error": response.get("error", "AML screening failed"),
            }

    async def check_regulatory_compliance(
        self,
        transaction_type: str,
        amount: float,
        countries: Tuple[str, str],
        regulations: List[str],
    ) -> Dict[str, Any]:
        """Check regulatory compliance for transaction"""
        endpoint = "/api/v1/compliance/check"

        data = {
            "transaction_type": transaction_type,
            "amount": amount,
            "source_country": countries[0],
            "destination_country": countries[1],
            "regulations": regulations,
        }

        status, response = await self._make_request(
            method="POST", endpoint=endpoint, data=data
        )

        if status == 200:
            return {
                "success": True,
                "compliant": response.get("compliant", False),
                "violations": response.get("violations", []),
                "requirements": response.get("requirements", []),
                "documentation_needed": response.get("documentation_needed", []),
                "regulatory_advice": response.get("regulatory_advice", []),
            }
        else:
            return {
                "success": False,
                "compliant": False,
                "error": response.get("error", "Compliance check failed"),
            }

    async def get_country_risk_assessment(self, country_code: str) -> Dict[str, Any]:
        """Get country risk assessment"""
        endpoint = f"/api/v1/compliance/country/{country_code}"

        status, response = await self._make_request(method="GET", endpoint=endpoint)

        if status == 200:
            return {
                "success": True,
                "country_code": country_code,
                "risk_level": response.get("risk_level"),
                "risk_factors": response.get("risk_factors", []),
                "sanctions": response.get("sanctions", []),
                "fatf_status": response.get("fatf_status"),
                "transparency_index": response.get("transparency_index"),
                "recommendations": response.get("recommendations", []),
            }
        else:
            return {
                "success": False,
                "country_code": country_code,
                "error": response.get("error", "Country assessment failed"),
            }


class ExchangeRateAPI(BaseAPIClient):
    """Client for exchange rate APIs"""

    async def get_latest_rates(
        self, base_currency: str = "USD", target_currencies: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Get latest exchange rates"""
        endpoint = f"/api/v1/exchange/latest"

        params = {"base": base_currency}
        if target_currencies:
            params["symbols"] = ",".join(target_currencies)

        status, response = await self._make_request(
            method="GET", endpoint=endpoint, params=params
        )

        if status == 200:
            return {
                "success": True,
                "base": base_currency,
                "rates": response.get("rates", {}),
                "timestamp": response.get("timestamp"),
                "source": response.get("source"),
            }
        else:
            return {
                "success": False,
                "base": base_currency,
                "error": response.get("error", "Failed to get exchange rates"),
                "rates": {},
            }

    async def get_historical_rates(
        self,
        date: str,
        base_currency: str = "USD",
        target_currencies: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Get historical exchange rates"""
        endpoint = f"/api/v1/exchange/historical/{date}"

        params = {"base": base_currency}
        if target_currencies:
            params["symbols"] = ",".join(target_currencies)

        status, response = await self._make_request(
            method="GET", endpoint=endpoint, params=params
        )

        if status == 200:
            return {
                "success": True,
                "date": date,
                "base": base_currency,
                "rates": response.get("rates", {}),
                "source": response.get("source"),
            }
        else:
            return {
                "success": False,
                "date": date,
                "error": response.get("error", "Failed to get historical rates"),
            }

    async def convert_currency(
        self, amount: float, from_currency: str, to_currency: str
    ) -> Dict[str, Any]:
        """Convert currency amount"""
        endpoint = "/api/v1/exchange/convert"

        data = {"amount": amount, "from": from_currency, "to": to_currency}

        status, response = await self._make_request(
            method="POST", endpoint=endpoint, data=data
        )

        if status == 200:
            return {
                "success": True,
                "amount": amount,
                "from_currency": from_currency,
                "to_currency": to_currency,
                "converted_amount": response.get("result"),
                "rate": response.get("rate"),
                "timestamp": response.get("timestamp"),
            }
        else:
            return {
                "success": False,
                "error": response.get("error", "Currency conversion failed"),
            }


class IdentityVerificationAPI(BaseAPIClient):
    """Client for identity verification services"""

    async def verify_document(
        self,
        document_type: str,
        document_data: Dict[str, Any],
        customer_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Verify identity document"""
        endpoint = "/api/v1/identity/document"

        data = {
            "document_type": document_type,
            "document": document_data,
            "customer": customer_data,
        }

        status, response = await self._make_request(
            method="POST", endpoint=endpoint, data=data
        )

        if status == 200:
            return {
                "success": True,
                "document_type": document_type,
                "is_valid": response.get("is_valid", False),
                "verification_score": response.get("verification_score", 0.0),
                "matches": response.get("matches", {}),
                "issues": response.get("issues", []),
                "extracted_data": response.get("extracted_data", {}),
            }
        else:
            return {
                "success": False,
                "document_type": document_type,
                "is_valid": False,
                "error": response.get("error", "Document verification failed"),
            }

    async def verify_biometric(
        self, biometric_type: str, biometric_data: bytes, reference_data: bytes
    ) -> Dict[str, Any]:
        """Verify biometric data"""
        endpoint = "/api/v1/identity/biometric"

        # In production, this would handle binary data differently
        data = {
            "biometric_type": biometric_type,
            "biometric_data": biometric_data.hex(),
            "reference_data": reference_data.hex(),
        }

        status, response = await self._make_request(
            method="POST", endpoint=endpoint, data=data
        )

        if status == 200:
            return {
                "success": True,
                "biometric_type": biometric_type,
                "match_score": response.get("match_score", 0.0),
                "is_match": response.get("is_match", False),
                "confidence": response.get("confidence", 0.0),
            }
        else:
            return {
                "success": False,
                "biometric_type": biometric_type,
                "error": response.get("error", "Biometric verification failed"),
            }

    async def liveness_check(
        self, video_data: bytes, challenge_type: str = "motion"
    ) -> Dict[str, Any]:
        """Perform liveness detection"""
        endpoint = "/api/v1/identity/liveness"

        # Simplified for example
        data = {"challenge_type": challenge_type, "video_size": len(video_data)}

        status, response = await self._make_request(
            method="POST", endpoint=endpoint, data=data
        )

        if status == 200:
            return {
                "success": True,
                "is_live": response.get("is_live", False),
                "liveness_score": response.get("liveness_score", 0.0),
                "attempts_detected": response.get("attempts_detected", []),
                "confidence": response.get("confidence", 0.0),
            }
        else:
            return {
                "success": False,
                "is_live": False,
                "error": response.get("error", "Liveness check failed"),
            }


class APIManager:
    """Manager for multiple API clients"""

    def __init__(self):
        self.clients: Dict[str, BaseAPIClient] = {}
        self.initialized = False

    async def initialize(self, configs: Dict[str, APIConfig]):
        """Initialize all API clients"""
        for name, config in configs.items():
            client_class = self._get_client_class(name)
            if client_class:
                client = client_class(config)
                await client.initialize()
                self.clients[name] = client

        self.initialized = True
        logger.info(f"Initialized {len(self.clients)} API clients")

    def _get_client_class(self, name: str) -> Optional[type]:
        """Get client class by name"""
        client_classes = {
            "risk": RiskAPI,
            "sanctions": SanctionsAPI,
            "compliance": ComplianceAPI,
            "exchange": ExchangeRateAPI,
            "identity": IdentityVerificationAPI,
        }

        return client_classes.get(name)

    def get_client(self, name: str) -> BaseAPIClient:
        """Get API client by name"""
        if not self.initialized:
            raise RuntimeError("API Manager not initialized")

        client = self.clients.get(name)
        if not client:
            raise ValueError(f"API client {name} not found")

        return client

    async def close_all(self):
        """Close all API clients"""
        for name, client in self.clients.items():
            await client.close()
            logger.info(f"Closed API client: {name}")

        self.clients.clear()
        self.initialized = False
