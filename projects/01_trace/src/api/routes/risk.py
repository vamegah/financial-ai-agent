"""
Risk assessment API endpoints.
"""

from fastapi import APIRouter, Depends, HTTPException, status, Query
from fastapi.responses import JSONResponse
from typing import Dict, Any, List, Optional
import logging
from datetime import datetime, timedelta

from src.models.risk_models import RiskAssessment, RiskLevel
from src.core.dependencies import get_db, get_cache
from src.utils.security import verify_api_key
from src.tools.api_clients import RiskAPI, APIManager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/risk", tags=["risk"])


@router.get("/score/{customer_id}", summary="Get customer risk score")
async def get_customer_risk_score(
    customer_id: str,
    api_key: str = Depends(verify_api_key),
    include_history: bool = False,
    recalculate: bool = False,
):
    """
    Get risk score for a customer.

    - **customer_id**: Customer identifier
    - **include_history**: Include risk score history
    - **recalculate**: Force recalculation of risk score
    """

    try:
        cache = get_cache()
        cache_key = f"risk:customer:{customer_id}"

        if not recalculate:
            # Try cache first
            cached_score = cache.get(cache_key)
            if cached_score:
                import json

                risk_data = json.loads(cached_score)

                if not include_history:
                    risk_data.pop("history", None)

                return {
                    "customer_id": customer_id,
                    "source": "cache",
                    "risk_data": risk_data,
                    "timestamp": datetime.utcnow().isoformat(),
                }

        # Get from external risk API
        api_manager = APIManager()
        # In production, initialize with actual config

        risk_api = RiskAPI(
            APIConfig(
                base_url="https://api.riskservice.example.com", api_key="your-api-key"
            )
        )

        await risk_api.initialize()

        risk_profile = await risk_api.get_customer_risk_profile(
            customer_id, include_history
        )

        if risk_profile["success"]:
            # Cache the result
            import json

            cache.setex(cache_key, 3600, json.dumps(risk_profile))  # 1 hour TTL

            return {
                "customer_id": customer_id,
                "source": "external_api",
                "risk_data": risk_profile,
                "timestamp": datetime.utcnow().isoformat(),
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Customer risk profile not found: {risk_profile['error']}",
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get customer risk score: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get risk score: {str(e)}",
        )


@router.post("/assess", summary="Assess transaction risk")
async def assess_transaction_risk(
    transaction: Dict[str, Any],
    api_key: str = Depends(verify_api_key),
    use_ml: bool = True,
):
    """
    Assess risk for a transaction.

    - **transaction**: Transaction data
    - **use_ml**: Use machine learning models for assessment
    """

    try:
        # Get external risk assessment
        risk_api = RiskAPI(
            APIConfig(
                base_url="https://api.riskservice.example.com", api_key="your-api-key"
            )
        )

        await risk_api.initialize()

        risk_assessment = await risk_api.assess_transaction_risk(transaction)

        if risk_assessment["success"]:
            # Create RiskAssessment model
            assessment = RiskAssessment(
                transaction_id=transaction.get("transaction_id", "unknown"),
                overall_risk_score=risk_assessment["risk_score"],
                risk_level=RiskLevel(risk_assessment["risk_level"]),
                recommended_action=self._determine_action(
                    risk_assessment["risk_score"], risk_assessment["risk_level"]
                ),
                investigation_priority=self._calculate_priority(
                    risk_assessment["risk_score"]
                ),
                false_positive_probability=0.2,  # Default
                chain_of_thought=["External risk assessment completed"],
            )

            return {
                "transaction_id": transaction.get("transaction_id"),
                "assessment": assessment.dict(),
                "external_data": risk_assessment,
                "timestamp": datetime.utcnow().isoformat(),
            }
        else:
            # Fallback to rule-based assessment
            return await self._fallback_risk_assessment(transaction)

    except Exception as e:
        logger.error(f"Risk assessment failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Risk assessment failed: {str(e)}",
        )


@router.post("/screen", summary="Screen entity against watchlists")
async def screen_entity(
    entity_data: Dict[str, Any],
    api_key: str = Depends(verify_api_key),
    watchlists: List[str] = Query(["ofac", "un", "eu"]),
):
    """
    Screen entity against watchlists.

    - **entity_data**: Entity information
    - **watchlists**: Watchlists to check
    """

    try:
        risk_api = RiskAPI(
            APIConfig(
                base_url="https://api.riskservice.example.com", api_key="your-api-key"
            )
        )

        await risk_api.initialize()

        screening_result = await risk_api.screen_watchlist(
            entity_name=entity_data.get("name"),
            entity_type=entity_data.get("type", "individual"),
            country=entity_data.get("country"),
        )

        return {
            "entity": entity_data.get("name"),
            "screening_result": screening_result,
            "watchlists_checked": watchlists,
            "timestamp": datetime.utcnow().isoformat(),
        }

    except Exception as e:
        logger.error(f"Entity screening failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Screening failed: {str(e)}",
        )


@router.get("/trends", summary="Get risk trends")
async def get_risk_trends(
    api_key: str = Depends(verify_api_key),
    timeframe: str = "7d",
    risk_level: Optional[str] = None,
):
    """
    Get risk analysis trends.

    - **timeframe**: Timeframe for trends (1d, 7d, 30d)
    - **risk_level**: Filter by risk level
    """

    try:
        db = get_db()

        # Calculate timeframe
        if timeframe == "1d":
            days = 1
        elif timeframe == "7d":
            days = 7
        elif timeframe == "30d":
            days = 30
        else:
            days = 7

        cutoff_date = datetime.utcnow() - timedelta(days=days)

        # Query risk assessments (simplified)
        # In production, this would be a real database query

        trends = {
            "timeframe": timeframe,
            "total_assessments": 0,
            "risk_distribution": {"low": 0, "medium": 0, "high": 0, "critical": 0},
            "average_risk_score": 0.0,
            "peak_risk_time": None,
            "common_risk_factors": [],
            "trend": "stable",  # increasing, decreasing, stable
        }

        return {"trends": trends, "timestamp": datetime.utcnow().isoformat()}

    except Exception as e:
        logger.error(f"Failed to get risk trends: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get trends: {str(e)}",
        )


@router.post("/calibrate", summary="Calibrate risk models")
async def calibrate_risk_models(
    calibration_data: Dict[str, Any],
    api_key: str = Depends(verify_api_key),
    model_type: str = "ensemble",
):
    """
    Calibrate risk assessment models.

    - **calibration_data**: Data for calibration
    - **model_type**: Type of model to calibrate
    """

    try:
        # This would integrate with ML model calibration
        # For now, return mock calibration results

        calibration_result = {
            "model_type": model_type,
            "calibration_status": "completed",
            "previous_accuracy": 0.85,
            "new_accuracy": 0.88,
            "improvement": 0.03,
            "calibrated_features": ["amount", "country_risk", "customer_history"],
            "calibration_date": datetime.utcnow().isoformat(),
        }

        return {
            "calibration": calibration_result,
            "timestamp": datetime.utcnow().isoformat(),
        }

    except Exception as e:
        logger.error(f"Model calibration failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Calibration failed: {str(e)}",
        )


def _determine_action(self, risk_score: float, risk_level: str) -> str:
    """Determine action based on risk"""
    if risk_score >= 0.8:
        return "block"
    elif risk_score >= 0.6:
        return "escalate"
    elif risk_score >= 0.4:
        return "review"
    else:
        return "approve"


def _calculate_priority(self, risk_score: float) -> int:
    """Calculate investigation priority"""
    if risk_score >= 0.8:
        return 5
    elif risk_score >= 0.6:
        return 4
    elif risk_score >= 0.4:
        return 3
    elif risk_score >= 0.2:
        return 2
    else:
        return 1


async def _fallback_risk_assessment(
    self, transaction: Dict[str, Any]
) -> Dict[str, Any]:
    """Fallback rule-based risk assessment"""
    amount = transaction.get("amount", 0)
    source_country = transaction.get("source_country", "")
    dest_country = transaction.get("destination_country", "")

    # Simple rule-based scoring
    risk_score = 0.0

    # Amount-based risk
    if amount > 10000:
        risk_score += 0.3
    elif amount > 5000:
        risk_score += 0.2
    elif amount > 1000:
        risk_score += 0.1

    # Country-based risk
    high_risk_countries = ["IR", "KP", "SY", "CU", "VE"]

    if source_country in high_risk_countries:
        risk_score += 0.3

    if dest_country in high_risk_countries:
        risk_score += 0.3

    # Cross-border risk
    if source_country != dest_country:
        risk_score += 0.1

    # Cap at 1.0
    risk_score = min(risk_score, 1.0)

    # Determine risk level
    if risk_score >= 0.8:
        risk_level = "critical"
    elif risk_score >= 0.6:
        risk_level = "high"
    elif risk_score >= 0.4:
        risk_level = "medium"
    else:
        risk_level = "low"

    assessment = RiskAssessment(
        transaction_id=transaction.get("transaction_id", "unknown"),
        overall_risk_score=risk_score,
        risk_level=RiskLevel(risk_level),
        recommended_action=self._determine_action(risk_score, risk_level),
        investigation_priority=self._calculate_priority(risk_score),
        false_positive_probability=0.3,  # Higher for rule-based
        chain_of_thought=["Rule-based fallback assessment"],
    )

    return {
        "transaction_id": transaction.get("transaction_id"),
        "assessment": assessment.dict(),
        "external_data": {"success": False, "fallback": True},
        "timestamp": datetime.utcnow().isoformat(),
    }
