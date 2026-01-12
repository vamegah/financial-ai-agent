# src/api/routes/research.py
from fastapi import APIRouter, HTTPException, Query
from typing import Dict, List, Optional
from pydantic import BaseModel
import asyncio
from datetime import datetime, timedelta

from src.agents.specialized_agents.research_analyst import ResearchAnalyst
from src.tools.research_tools import ResearchToolkit
from src.tools.web_search_tools import WebSearchAgent
from src.rag.agentic_rag import AgenticRAGSystem
from src.utils.report_generators import ResearchReportGenerator

router = APIRouter(prefix="/api/v1/research", tags=["research"])


class ResearchQuery(BaseModel):
    query: str
    research_depth: str = "standard"  # quick, standard, deep
    sources: Optional[List[str]] = None
    include_analysis: bool = True
    include_sources: bool = True
    user_id: Optional[str] = None


class DocumentAnalysisRequest(BaseModel):
    document_url: Optional[str] = None
    document_text: Optional[str] = None
    analysis_type: str = "summary"  # summary, sentiment, extraction, qa
    specific_questions: Optional[List[str]] = None


class MarketResearchRequest(BaseModel):
    topic: str
    region: Optional[str] = None
    time_frame: str = "1y"
    include_competition: bool = True
    include_regulatory: bool = False


@router.post("/query")
async def research_query(request: ResearchQuery):
    """
    Perform research using Agentic RAG and web search
    """
    try:
        research_agent = ResearchAnalyst()

        # Determine research strategy based on depth
        if request.research_depth == "quick":
            # Use existing knowledge base
            rag_system = AgenticRAGSystem()
            results = await rag_system.query(
                query=request.query, top_k=5, include_sources=True
            )

            response = {
                "answer": results["answer"],
                "sources": results.get("sources", []),
                "confidence": results.get("confidence", 0.0),
                "research_depth": "quick",
            }

        elif request.research_depth == "deep":
            # Comprehensive multi-source research
            # Step 1: Web search
            web_search = WebSearchAgent()
            search_results = await web_search.search_and_analyze(
                query=request.query, max_results=10, include_analysis=True
            )

            # Step 2: RAG from internal documents
            rag_system = AgenticRAGSystem()
            rag_results = await rag_system.query(
                query=request.query, top_k=10, include_sources=True
            )

            # Step 3: Synthesize results
            synthesis = await research_agent.synthesize_research(
                web_results=search_results,
                rag_results=rag_results,
                original_query=request.query,
            )

            response = {
                "comprehensive_answer": synthesis["answer"],
                "key_findings": synthesis["key_findings"],
                "contradictions": synthesis.get("contradictions", []),
                "confidence_score": synthesis["confidence"],
                "sources_used": {
                    "web": len(search_results.get("sources", [])),
                    "internal": len(rag_results.get("sources", [])),
                },
                "research_depth": "deep",
            }

        else:  # standard
            # Balanced approach
            toolkit = ResearchToolkit()
            results = await toolkit.perform_research(
                query=request.query,
                use_web=True,
                use_rag=True,
                max_web_results=7,
                max_rag_results=7,
            )

            response = {
                "answer": results["synthesized_answer"],
                "supporting_evidence": results["evidence"],
                "confidence": results["confidence"],
                "research_strategy": results["strategy_used"],
                "research_depth": "standard",
            }

        # Generate citation report if requested
        if request.include_sources and "sources" in response:
            from src.utils.report_generators import generate_citation_report

            response["citation_report"] = generate_citation_report(response["sources"])

        # Track research metrics
        from src.evaluation.metrics import track_research_query

        track_research_query(
            query=request.query, depth=request.research_depth, user_id=request.user_id
        )

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/documents/analyze")
async def analyze_document(request: DocumentAnalysisRequest):
    """
    Analyze financial documents (10-K, earnings calls, research reports)
    """
    try:
        research_agent = ResearchAnalyst()

        if request.document_url:
            # Fetch and process document
            from src.tools.web_search_tools import DocumentFetcher

            fetcher = DocumentFetcher()
            document_content = await fetcher.fetch_document(request.document_url)
        elif request.document_text:
            document_content = request.document_text
        else:
            raise HTTPException(
                status_code=400,
                detail="Either document_url or document_text must be provided",
            )

        # Perform analysis based on type
        if request.analysis_type == "summary":
            analysis = await research_agent.summarize_document(
                document_content=document_content, summary_length="detailed"
            )
        elif request.analysis_type == "sentiment":
            analysis = await research_agent.analyze_sentiment(
                document_content=document_content, aspect="financial"
            )
        elif request.analysis_type == "extraction":
            analysis = await research_agent.extract_financial_insights(
                document_content=document_content
            )
        elif request.analysis_type == "qa" and request.specific_questions:
            analysis = await research_agent.answer_document_questions(
                document_content=document_content, questions=request.specific_questions
            )
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported analysis type: {request.analysis_type}",
            )

        # Ingest into RAG system for future queries
        if request.analysis_type in ["summary", "extraction"]:
            rag_system = AgenticRAGSystem()
            await rag_system.ingest_document(
                content=document_content[:5000],  # First 5000 chars
                metadata={
                    "source": request.document_url or "direct_input",
                    "analysis_type": request.analysis_type,
                    "analyzed_at": datetime.now().isoformat(),
                    "analysis_results": analysis.get("summary", "")[:500],
                },
            )

        return {
            "analysis_id": f"doc_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "analysis_type": request.analysis_type,
            "document_source": request.document_url or "text_input",
            "results": analysis,
            "processing_time": datetime.now().timestamp(),
            "confidence": analysis.get("confidence", 0.0),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/market/research")
async def conduct_market_research(request: MarketResearchRequest):
    """
    Conduct comprehensive market research
    """
    try:
        research_agent = ResearchAnalyst()

        # Step 1: Gather market data
        market_data = await research_agent.gather_market_data(
            topic=request.topic, region=request.region, time_frame=request.time_frame
        )

        # Step 2: Analyze trends
        trend_analysis = await research_agent.analyze_market_trends(market_data)

        # Step 3: Competition analysis if requested
        competition_analysis = None
        if request.include_competition:
            competition_analysis = await research_agent.analyze_competition(
                topic=request.topic, region=request.region
            )

        # Step 4: Regulatory analysis if requested
        regulatory_analysis = None
        if request.include_regulatory:
            regulatory_analysis = await research_agent.analyze_regulatory_environment(
                topic=request.topic, region=request.region
            )

        # Step 5: Generate investment thesis
        investment_thesis = await research_agent.generate_investment_thesis(
            market_data=market_data,
            trend_analysis=trend_analysis,
            competition_analysis=competition_analysis,
            regulatory_analysis=regulatory_analysis,
        )

        # Step 6: Create comprehensive report
        report_generator = ResearchReportGenerator()
        report = report_generator.generate_market_research_report(
            {
                "topic": request.topic,
                "region": request.region,
                "time_frame": request.time_frame,
                "market_data": market_data,
                "trend_analysis": trend_analysis,
                "competition_analysis": competition_analysis,
                "regulatory_analysis": regulatory_analysis,
                "investment_thesis": investment_thesis,
            }
        )

        return {
            "research_id": f"market_research_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "topic": request.topic,
            "executive_summary": report["executive_summary"],
            "key_findings": report["key_findings"],
            "market_size": market_data.get("market_size"),
            "growth_rate": trend_analysis.get("growth_rate"),
            "competition_landscape": competition_analysis,
            "regulatory_considerations": regulatory_analysis,
            "investment_recommendation": investment_thesis.get("recommendation"),
            "risk_factors": investment_thesis.get("risk_factors", []),
            "full_report_url": f"/api/v1/research/reports/{report['report_id']}",
            "generated_at": datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/reports/{report_id}")
async def get_research_report(report_id: str):
    """
    Retrieve generated research report
    """
    try:
        from src.memory.memory_manager import MemoryManager

        memory = MemoryManager()

        report = memory.get_research_report(report_id)

        if not report:
            raise HTTPException(status_code=404, detail="Report not found")

        return report

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sources/credibility")
async def assess_source_credibility(url: str = Query(..., description="URL to assess")):
    """
    Assess credibility of a research source
    """
    try:
        web_search = WebSearchAgent()

        credibility = await web_search.assess_source_credibility(url)

        return {
            "url": url,
            "credibility_score": credibility["score"],
            "credibility_level": credibility["level"],
            "factors": credibility["factors"],
            "recommendation": credibility["recommendation"],
            "last_assessed": datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/compare")
async def compare_research_sources(
    sources: List[str] = Query(
        ..., description="List of URLs or document identifiers to compare"
    )
):
    """
    Compare information from multiple research sources
    """
    try:
        research_agent = ResearchAnalyst()

        comparison = await research_agent.compare_sources(
            sources=sources,
            comparison_aspects=["accuracy", "timeliness", "depth", "bias"],
        )

        return {
            "comparison_id": f"compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "sources_compared": sources,
            "consensus_findings": comparison["consensus"],
            "conflicting_information": comparison["conflicts"],
            "source_quality_ranking": comparison["ranking"],
            "recommended_source": comparison["recommended"],
            "synthesis": comparison["synthesis"],
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/trends/{topic}")
async def get_topic_trends(
    topic: str, time_range: str = Query("1y", pattern="^(7d|30d|90d|1y|3y)$")
):
    """
    Get trend analysis for a specific topic
    """
    try:
        research_agent = ResearchAnalyst()

        trends = await research_agent.analyze_topic_trends(
            topic=topic, time_range=time_range
        )

        # Generate visualization data
        from src.utils.visualization import create_trend_visualization

        visualization = create_trend_visualization(trends)

        return {
            "topic": topic,
            "time_range": time_range,
            "trend_direction": trends["direction"],
            "trend_strength": trends["strength"],
            "key_events": trends.get("key_events", []),
            "sentiment_trend": trends.get("sentiment", {}),
            "volume_trend": trends.get("volume", {}),
            "related_topics": trends.get("related_topics", []),
            "visualization": visualization,
            "analysis_date": datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/alert/setup")
async def setup_research_alert(
    topic: str = Query(..., description="Topic to monitor"),
    alert_conditions: Dict = Query(..., description="Alert conditions"),
    notification_channels: List[str] = Query(
        ["email"], description="Notification channels"
    ),
):
    """
    Setup automated research alerts for specific topics
    """
    try:
        from src.tools.research_tools import ResearchAlertSystem

        alert_system = ResearchAlertSystem()

        alert_id = await alert_system.setup_alert(
            topic=topic,
            conditions=alert_conditions,
            channels=notification_channels,
            user_id="system",  # In production, use actual user ID
        )

        return {
            "alert_id": alert_id,
            "topic": topic,
            "status": "active",
            "conditions": alert_conditions,
            "check_frequency": "daily",
            "created_at": datetime.now().isoformat(),
            "next_check": (datetime.now() + timedelta(days=1)).isoformat(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
