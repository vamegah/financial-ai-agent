# src/api/routes/analysis.py
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from typing import Dict, List, Optional
from pydantic import BaseModel
import asyncio
from datetime import datetime

from src.models.analysis_models import (
    FinancialAnalysisRequest,
    FinancialAnalysisResponse,
    CompanyAnalysisRequest,
    IndustryAnalysisRequest,
)
from src.agents.fintool_analyst import FinToolAnalyst
from src.memory.memory_manager import MemoryManager
from src.evaluation.metrics import AnalysisMetrics
from src.utils.report_generators import AnalysisReportGenerator

router = APIRouter(prefix="/api/v1/analysis", tags=["analysis"])

# Global instances (in production, use dependency injection)
analyst_agent = FinToolAnalyst()
memory_manager = MemoryManager()
metrics_collector = AnalysisMetrics()


class AnalysisStatus(BaseModel):
    analysis_id: str
    status: str
    progress: float
    estimated_completion: Optional[datetime]
    results: Optional[Dict]


@router.post("/financial-statements", response_model=FinancialAnalysisResponse)
async def analyze_financial_statements(
    request: FinancialAnalysisRequest, background_tasks: BackgroundTasks
):
    """
    Analyze company financial statements using multiple tools and agents
    """
    try:
        # Start analysis in background
        analysis_id = (
            f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{request.ticker}"
        )

        # Store in memory for tracking
        memory_manager.store_analysis_context(
            analysis_id=analysis_id,
            context={
                "ticker": request.ticker,
                "period": request.period,
                "analysis_type": request.analysis_type,
                "start_time": datetime.now(),
            },
        )

        # Queue background task
        background_tasks.add_task(
            _run_financial_analysis, analysis_id, request, request.user_id
        )

        return {
            "analysis_id": analysis_id,
            "status": "processing",
            "message": "Analysis started in background",
            "estimated_completion": datetime.now().timestamp() + 300,  # 5 minutes
            "results_url": f"/api/v1/analysis/results/{analysis_id}",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/results/{analysis_id}")
async def get_analysis_results(analysis_id: str):
    """
    Retrieve analysis results by ID
    """
    try:
        results = memory_manager.get_analysis_results(analysis_id)

        if not results:
            raise HTTPException(
                status_code=404, detail="Analysis not found or still processing"
            )

        return results

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/company/comprehensive")
async def comprehensive_company_analysis(request: CompanyAnalysisRequest):
    """
    Comprehensive company analysis including financials, competitors, and industry positioning
    """
    try:
        # Use orchestrator to coordinate multiple specialized agents
        from src.agents.agent_orchestrator import AgentOrchestrator

        orchestrator = AgentOrchestrator()

        results = await orchestrator.orchestrate_company_analysis(
            ticker=request.ticker,
            analysis_depth=request.analysis_depth,
            include_forecast=request.include_forecast,
            user_id=request.user_id,
        )

        # Generate report
        report_generator = AnalysisReportGenerator()
        report = report_generator.generate_company_report(results)

        # Track metrics
        metrics_collector.track_analysis_completed(
            analysis_type="comprehensive_company",
            ticker=request.ticker,
            duration=results.get("processing_time", 0),
        )

        return {
            "analysis_id": results["analysis_id"],
            "report": report,
            "raw_data": results,
            "generated_at": datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/industry/trends")
async def analyze_industry_trends(request: IndustryAnalysisRequest):
    """
    Analyze industry trends and competitive landscape
    """
    try:
        from src.agents.specialized_agents.research_analyst import ResearchAnalyst

        research_agent = ResearchAnalyst()

        results = await research_agent.analyze_industry(
            industry=request.industry,
            region=request.region,
            time_frame=request.time_frame,
        )

        # Generate visualization
        from src.utils.visualization import create_industry_trend_chart

        chart_data = create_industry_trend_chart(results)

        return {
            "analysis_id": f"industry_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "industry_analysis": results,
            "visualization": chart_data,
            "key_insights": _extract_key_insights(results),
            "recommendations": _generate_recommendations(results),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status/{analysis_id}")
async def get_analysis_status(analysis_id: str):
    """
    Check status of ongoing analysis
    """
    status = memory_manager.get_analysis_status(analysis_id)

    if not status:
        raise HTTPException(status_code=404, detail="Analysis not found")

    return status


async def _run_financial_analysis(
    analysis_id: str, request: FinancialAnalysisRequest, user_id: str
):
    """
    Background task for financial analysis
    """
    try:
        # Update status
        memory_manager.update_analysis_status(
            analysis_id=analysis_id, status="processing", progress=0.1
        )

        # Step 1: Gather financial data
        from src.tools.market_data_tools import FinancialDataFetcher

        data_fetcher = FinancialDataFetcher()

        financial_data = await data_fetcher.fetch_financial_statements(
            ticker=request.ticker,
            period=request.period,
            statement_type=request.analysis_type,
        )

        memory_manager.update_analysis_status(analysis_id=analysis_id, progress=0.3)

        # Step 2: Perform ratio analysis
        from src.tools.financial_calculations import FinancialRatioCalculator

        ratio_calculator = FinancialRatioCalculator()

        ratios = ratio_calculator.calculate_all_ratios(financial_data)

        memory_manager.update_analysis_status(analysis_id=analysis_id, progress=0.6)

        # Step 3: Risk assessment
        from src.agents.specialized_agents.risk_analyst import RiskAnalyst

        risk_agent = RiskAnalyst()

        risk_assessment = await risk_agent.assess_company_risk(
            ticker=request.ticker, financial_data=financial_data, ratios=ratios
        )

        memory_manager.update_analysis_status(analysis_id=analysis_id, progress=0.8)

        # Step 4: Generate insights using LLM
        insights = await analyst_agent.generate_financial_insights(
            financial_data=financial_data,
            ratios=ratios,
            risk_assessment=risk_assessment,
            user_context=user_id,
        )

        # Step 5: Compile results
        results = {
            "analysis_id": analysis_id,
            "ticker": request.ticker,
            "financial_data": financial_data,
            "ratios": ratios,
            "risk_assessment": risk_assessment,
            "insights": insights,
            "processing_time": datetime.now().timestamp(),
            "status": "completed",
        }

        # Store results
        memory_manager.store_analysis_results(analysis_id, results)

        # Update metrics
        metrics_collector.track_analysis_completed(
            analysis_type="financial_statements",
            ticker=request.ticker,
            duration=results.get("processing_time", 0),
        )

    except Exception as e:
        memory_manager.update_analysis_status(
            analysis_id=analysis_id, status="failed", error=str(e)
        )
        raise


def _extract_key_insights(industry_data: Dict) -> List[str]:
    """Extract key insights from industry analysis"""
    insights = []

    # Simple extraction logic - in production would use LLM
    if "growth_rate" in industry_data:
        if industry_data["growth_rate"] > 0.1:
            insights.append(
                f"Industry showing strong growth ({industry_data['growth_rate']*100:.1f}%)"
            )

    if "competition_level" in industry_data:
        if industry_data["competition_level"] == "high":
            insights.append("High competition environment - focus on differentiation")

    return insights[:5]  # Return top 5 insights


def _generate_recommendations(industry_data: Dict) -> List[Dict]:
    """Generate investment recommendations based on industry analysis"""
    recommendations = []

    # Simple recommendation logic
    if industry_data.get("market_size", 0) > 1000000000:  # $1B+ market
        recommendations.append(
            {
                "type": "investment_opportunity",
                "confidence": "high",
                "reason": f"Large addressable market (${industry_data['market_size']:,.0f})",
                "action": "Consider strategic investment",
            }
        )

    return recommendations
