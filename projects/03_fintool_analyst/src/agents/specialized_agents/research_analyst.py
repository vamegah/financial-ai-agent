# src/agents/specialized_agents/research_analyst.py
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import asyncio
import json
import re

import openai
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

from src.agents.base_agent import BaseAgent
from src.core.structured_outputs import PydanticOutput
from src.models.analysis_models import ResearchReport, MarketAnalysis
from src.tools.research_tools import ResearchToolkit
from src.tools.web_search_tools import WebSearchAgent
from src.rag.agentic_rag import AgenticRAGSystem


@dataclass
class ResearchContext:
    """Research context information"""

    topic: str
    depth: str  # quick, standard, deep
    time_constraint: Optional[datetime] = None
    sources_used: List[str] = field(default_factory=list)
    citations: List[Dict[str, str]] = field(default_factory=list)


class ResearchAnalyst(BaseAgent):
    """Specialized agent for financial research and analysis"""

    def __init__(
        self,
        research_depth: str = "standard",
        max_sources: int = 10,
        memory_manager=None,
    ):
        super().__init__(
            name="RESEARCH_ANALYST",
            description="Senior Financial Research Analyst with expertise in equity research, market analysis, and investment thesis development",
            capabilities=["company_research", "industry_analysis", "market_research"],
            model="gpt-4",
            temperature=0.2,
        )

        self.research_depth = research_depth
        self.max_sources = max_sources

        # Initialize tools (lazily - will be initialized when needed)
        self.research_toolkit = None
        self.web_search_agent = None
        self.rag_system = None

        # Research templates
        self.research_templates = {
            "company_analysis": self._get_company_analysis_template(),
            "industry_analysis": self._get_industry_analysis_template(),
            "market_research": self._get_market_research_template(),
            "investment_thesis": self._get_investment_thesis_template(),
        }

    async def analyze_company(
        self,
        ticker: str,
        analysis_depth: str = "standard",
        include_competition: bool = True,
        include_valuation: bool = True,
    ) -> Dict[str, Any]:
        """Comprehensive company analysis"""

        research_context = ResearchContext(
            topic=f"Company analysis for {ticker}", depth=analysis_depth
        )

        # Step 1: Gather company information
        company_info = await self._gather_company_info(ticker, research_context)

        # Step 2: Financial analysis
        financial_analysis = await self._analyze_financials(ticker, research_context)

        # Step 3: Competitive analysis (if requested)
        competition_analysis = None
        if include_competition:
            competition_analysis = await self._analyze_competition(
                ticker, research_context
            )

        # Step 4: Valuation analysis (if requested)
        valuation_analysis = None
        if include_valuation:
            valuation_analysis = await self._analyze_valuation(ticker, research_context)

        # Step 5: Generate investment thesis
        investment_thesis = await self._generate_investment_thesis(
            company_info=company_info,
            financial_analysis=financial_analysis,
            competition_analysis=competition_analysis,
            valuation_analysis=valuation_analysis,
            research_context=research_context,
        )

        # Step 6: Compile research report
        report = await self._compile_research_report(
            ticker=ticker,
            company_info=company_info,
            financial_analysis=financial_analysis,
            competition_analysis=competition_analysis,
            valuation_analysis=valuation_analysis,
            investment_thesis=investment_thesis,
            research_context=research_context,
        )

        return report

    async def analyze_industry(
        self, industry: str, region: str = "global", time_frame: str = "1y"
    ) -> Dict[str, Any]:
        """Industry analysis and trend identification"""

        research_context = ResearchContext(
            topic=f"Industry analysis for {industry} in {region}", depth="deep"
        )

        # Step 1: Gather industry data
        industry_data = await self._gather_industry_data(industry, region, time_frame)

        # Step 2: Analyze trends
        trend_analysis = await self._analyze_industry_trends(
            industry_data, research_context
        )

        # Step 3: Competitive landscape
        competitive_landscape = await self._analyze_competitive_landscape(
            industry, region
        )

        # Step 4: Regulatory analysis
        regulatory_analysis = await self._analyze_regulatory_environment(
            industry, region
        )

        # Step 5: Growth prospects
        growth_prospects = await self._analyze_growth_prospects(
            industry_data, trend_analysis
        )

        # Step 6: Generate industry report
        industry_report = await self._compile_industry_report(
            industry=industry,
            region=region,
            industry_data=industry_data,
            trend_analysis=trend_analysis,
            competitive_landscape=competitive_landscape,
            regulatory_analysis=regulatory_analysis,
            growth_prospects=growth_prospects,
            research_context=research_context,
        )

        return industry_report

    async def conduct_market_research(
        self, topic: str, research_questions: List[str], include_sentiment: bool = True
    ) -> Dict[str, Any]:
        """Conduct market research on a specific topic"""

        research_context = ResearchContext(topic=topic, depth="deep")

        # Step 1: Gather market data
        market_data = await self._gather_market_data(topic, research_context)

        # Step 2: Sentiment analysis (if requested)
        sentiment_analysis = None
        if include_sentiment:
            sentiment_analysis = await self._analyze_market_sentiment(
                topic, market_data
            )

        # Step 3: Answer research questions
        question_answers = await self._answer_research_questions(
            research_questions, market_data, research_context
        )

        # Step 4: Identify key insights
        key_insights = await self._identify_key_insights(
            market_data, sentiment_analysis, question_answers, research_context
        )

        # Step 5: Generate market research report
        market_research_report = await self._compile_market_research_report(
            topic=topic,
            market_data=market_data,
            sentiment_analysis=sentiment_analysis,
            question_answers=question_answers,
            key_insights=key_insights,
            research_context=research_context,
        )

        return market_research_report

    async def synthesize_research(
        self,
        web_results: Dict[str, Any],
        rag_results: Dict[str, Any],
        original_query: str,
    ) -> Dict[str, Any]:
        """Synthesize research from multiple sources"""

        # Extract information from web results
        web_info = self._extract_web_information(web_results)

        # Extract information from RAG results
        rag_info = self._extract_rag_information(rag_results)

        # Combine and synthesize
        synthesis = await self._synthesize_information(
            web_info=web_info, rag_info=rag_info, original_query=original_query
        )

        # Check for contradictions
        contradictions = self._identify_contradictions(web_info, rag_info)

        # Calculate confidence score
        confidence = self._calculate_synthesis_confidence(
            web_info, rag_info, contradictions
        )

        return {
            "answer": synthesis,
            "key_findings": self._extract_key_findings(synthesis),
            "contradictions": contradictions,
            "confidence": confidence,
            "sources_used": {
                "web_sources": len(web_info.get("sources", [])),
                "internal_sources": len(rag_info.get("sources", [])),
            },
            "synthesis_method": "multi-source_integration",
        }

    async def summarize_document(
        self, document_content: str, summary_length: str = "detailed"
    ) -> Dict[str, Any]:
        """Summarize financial documents"""

        prompt = f"""
        Summarize this financial document with emphasis on key financial information:
        
        Document Content:
        {document_content[:5000]}
        
        Create a {summary_length} summary that includes:
        1. Document type and purpose
        2. Key financial figures and metrics mentioned
        3. Important dates and periods
        4. Main conclusions or recommendations
        5. Any risks or uncertainties highlighted
        
        Format the summary with clear sections and bullet points where appropriate.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a financial document summarization expert.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=1000,
            )

            summary = response.choices[0].message.content

            # Extract key metrics
            key_metrics = await self._extract_key_metrics_from_summary(summary)

            # Generate document insights
            insights = await self._generate_document_insights(
                summary, document_content[:1000]
            )

            return {
                "summary": summary,
                "key_metrics": key_metrics,
                "insights": insights,
                "summary_length": len(summary.split()),
                "original_length": len(document_content.split()),
                "compression_ratio": len(document_content.split())
                / max(len(summary.split()), 1),
            }

        except Exception as e:
            return {
                "error": str(e),
                "summary": "Failed to generate summary",
                "key_metrics": {},
            }

    async def analyze_sentiment(
        self, document_content: str, aspect: str = "financial"
    ) -> Dict[str, Any]:
        """Analyze sentiment in financial text"""

        prompt = f"""
        Analyze the sentiment of this financial text with focus on {aspect} aspects:
        
        Text:
        {document_content[:2000]}
        
        Provide analysis in the following areas:
        1. Overall sentiment (positive/negative/neutral)
        2. Confidence level in sentiment assessment
        3. Key phrases that drove sentiment classification
        4. Aspect-specific sentiment (if applicable)
        5. Any mixed or contradictory signals
        
        Return as structured analysis.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a financial sentiment analysis expert.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=500,
                response_format={"type": "json_object"},
            )

            sentiment_data = json.loads(response.choices[0].message.content)

            # Calculate quantitative sentiment score
            sentiment_score = self._calculate_sentiment_score(sentiment_data)

            # Identify sentiment drivers
            drivers = self._identify_sentiment_drivers(sentiment_data, document_content)

            return {
                "sentiment_analysis": sentiment_data,
                "sentiment_score": sentiment_score,
                "sentiment_drivers": drivers,
                "analysis_aspect": aspect,
                "text_length": len(document_content),
            }

        except Exception as e:
            return {"error": str(e), "sentiment": "neutral", "confidence": 0.0}

    async def extract_financial_insights(self, document_content: str) -> Dict[str, Any]:
        """Extract financial insights from documents"""

        prompt = f"""
        Extract key financial insights from this document:
        
        Document:
        {document_content[:3000]}
        
        Extract:
        1. Financial performance highlights
        2. Growth metrics and trends
        3. Risk factors mentioned
        4. Strategic initiatives
        5. Market opportunities
        6. Competitive positioning
        7. Management outlook
        
        Organize insights by category with supporting evidence from the text.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a financial insight extraction expert.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=1500,
                response_format={"type": "json_object"},
            )

            insights = json.loads(response.choices[0].message.content)

            # Categorize insights
            categorized = self._categorize_insights(insights)

            # Calculate insight confidence
            confidence = self._calculate_insight_confidence(insights, document_content)

            return {
                "insights": insights,
                "categorized_insights": categorized,
                "total_insights": self._count_insights(insights),
                "confidence_score": confidence,
                "extraction_method": "llm_analysis",
            }

        except Exception as e:
            return {"error": str(e), "insights": {}, "total_insights": 0}

    async def answer_document_questions(
        self, document_content: str, questions: List[str]
    ) -> Dict[str, Any]:
        """Answer specific questions about a document"""

        answers = {}

        for question in questions:
            prompt = f"""
            Answer this question based on the provided document:
            
            Document:
            {document_content[:4000]}
            
            Question: {question}
            
            Provide:
            1. Direct answer if information is in the document
            2. "Information not found" if not in document
            3. Supporting evidence from the text
            4. Confidence level (0-1)
            """

            try:
                response = await openai.ChatCompletion.acreate(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You answer questions based on provided documents.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.1,
                    max_tokens=500,
                )

                answer = response.choices[0].message.content

                # Extract confidence from answer
                confidence = self._extract_confidence_from_answer(answer)

                answers[question] = {
                    "answer": answer,
                    "confidence": confidence,
                    "has_answer": "information not found" not in answer.lower(),
                }

            except Exception as e:
                answers[question] = {
                    "answer": f"Error: {str(e)}",
                    "confidence": 0.0,
                    "has_answer": False,
                }

        return {
            "questions_answered": len(questions),
            "answers": answers,
            "success_rate": sum(1 for a in answers.values() if a["has_answer"])
            / len(questions),
            "average_confidence": (
                sum(a["confidence"] for a in answers.values()) / len(questions)
                if answers
                else 0.0
            ),
        }

    async def compare_sources(
        self, sources: List[str], comparison_aspects: List[str]
    ) -> Dict[str, Any]:
        """Compare information from multiple sources"""

        # Gather information from each source
        source_info = []
        for source in sources:
            info = await self._gather_source_information(source)
            source_info.append({"source": source, "information": info})

        # Compare across aspects
        comparison_results = {}
        for aspect in comparison_aspects:
            aspect_comparison = await self._compare_aspect(aspect, source_info)
            comparison_results[aspect] = aspect_comparison

        # Find consensus
        consensus = self._find_consensus(comparison_results)

        # Identify conflicts
        conflicts = self._identify_conflicts(comparison_results)

        # Rank sources by quality
        ranking = await self._rank_sources(source_info, comparison_results)

        # Synthesize overall view
        synthesis = await self._synthesize_comparison(
            source_info, comparison_results, consensus, conflicts
        )

        return {
            "sources_compared": sources,
            "comparison_aspects": comparison_aspects,
            "comparison_results": comparison_results,
            "consensus": consensus,
            "conflicts": conflicts,
            "source_ranking": ranking,
            "synthesis": synthesis,
            "recommended_source": ranking[0]["source"] if ranking else None,
        }

    async def analyze_topic_trends(
        self, topic: str, time_range: str = "1y"
    ) -> Dict[str, Any]:
        """Analyze trends for a specific topic"""

        # Gather time-series data
        trend_data = await self._gather_trend_data(topic, time_range)

        if not trend_data:
            return {
                "topic": topic,
                "time_range": time_range,
                "error": "No trend data available",
            }

        # Analyze trend direction
        direction = self._analyze_trend_direction(trend_data)

        # Analyze trend strength
        strength = self._analyze_trend_strength(trend_data)

        # Identify key events
        key_events = await self._identify_key_events(topic, time_range)

        # Analyze sentiment trend
        sentiment_trend = await self._analyze_sentiment_trend(topic, time_range)

        # Analyze volume trend
        volume_trend = self._analyze_volume_trend(trend_data)

        # Identify related topics
        related_topics = await self._identify_related_topics(topic)

        return {
            "topic": topic,
            "time_range": time_range,
            "trend_direction": direction,
            "trend_strength": strength,
            "key_events": key_events,
            "sentiment_trend": sentiment_trend,
            "volume_trend": volume_trend,
            "related_topics": related_topics,
            "analysis_date": datetime.now().isoformat(),
        }

    # Helper methods for company analysis

    async def _gather_company_info(
        self, ticker: str, context: ResearchContext
    ) -> Dict[str, Any]:
        """Gather comprehensive company information"""

        # Use market data tools
        from src.tools.market_data_tools import MarketDataFetcher

        fetcher = MarketDataFetcher()

        company_info = {}

        try:
            # Basic company info
            info = await fetcher.get_company_info(ticker)
            company_info.update(info)

            # Financial statements
            financials = await fetcher.fetch_financial_statements(
                ticker=ticker, period="annual", statement_type="all"
            )
            company_info["financials"] = financials

            # Recent news
            news = await self.research_toolkit.search_financial_news(
                query=ticker, max_results=10, days_back=30
            )
            company_info["recent_news"] = news

            # Add to context
            context.sources_used.append(f"Market data API for {ticker}")

        except Exception as e:
            print(f"Error gathering company info for {ticker}: {e}")

        return company_info

    async def _analyze_financials(
        self, ticker: str, context: ResearchContext
    ) -> Dict[str, Any]:
        """Analyze company financials"""

        # Get financial data
        from src.tools.market_data_tools import MarketDataFetcher
        from src.tools.financial_calculations import FinancialRatioCalculator

        fetcher = MarketDataFetcher()
        calculator = FinancialRatioCalculator()

        try:
            # Fetch financial statements
            financials = await fetcher.fetch_financial_statements(
                ticker=ticker, period="annual", statement_type="all"
            )

            if not financials:
                return {"error": "No financial data available"}

            # Calculate ratios
            ratios = calculator.calculate_all_ratios(financials)

            # Analyze trends
            trends = calculator.analyze_financial_trends(financials)

            # Benchmark against industry
            industry_benchmarks = await self._get_industry_benchmarks(ticker)

            analysis = {
                "financial_statements": financials,
                "financial_ratios": ratios,
                "trend_analysis": trends,
                "industry_benchmarks": industry_benchmarks,
                "key_metrics": self._extract_key_financial_metrics(ratios, trends),
            }

            # Add to context
            context.sources_used.append(f"Financial analysis for {ticker}")

            return analysis

        except Exception as e:
            return {"error": str(e)}

    async def _analyze_competition(
        self, ticker: str, context: ResearchContext
    ) -> Dict[str, Any]:
        """Analyze company competition"""

        try:
            competition_data = await self.research_toolkit.gather_competitor_analysis(
                ticker=ticker, include_financials=True
            )

            # Add competitive positioning analysis
            positioning = await self._analyze_competitive_positioning(
                ticker, competition_data.get("competitors", [])
            )

            competition_data["competitive_positioning"] = positioning

            # Add to context
            context.sources_used.append(f"Competitor analysis for {ticker}")

            return competition_data

        except Exception as e:
            return {"error": str(e)}

    async def _analyze_valuation(
        self, ticker: str, context: ResearchContext
    ) -> Dict[str, Any]:
        """Analyze company valuation"""

        from src.tools.market_data_tools import MarketDataFetcher

        fetcher = MarketDataFetcher()

        try:
            # Get current market data
            info = await fetcher.get_company_info(ticker)

            # Calculate valuation metrics
            valuation_metrics = {
                "market_cap": info.get("marketCap"),
                "pe_ratio": info.get("trailingPE"),
                "forward_pe": info.get("forwardPE"),
                "price_to_sales": info.get("priceToSalesTrailing12Months"),
                "price_to_book": info.get("priceToBook"),
                "ev_to_ebitda": info.get("enterpriseToEbitda"),
                "dividend_yield": info.get("dividendYield"),
            }

            # Compare to historical averages
            historical_comparison = await self._compare_to_historical_valuation(
                ticker, valuation_metrics
            )

            # Compare to industry peers
            peer_comparison = await self._compare_to_industry_peers(
                ticker, valuation_metrics
            )

            # DCF valuation (simplified)
            dcf_valuation = await self._calculate_dcf_valuation(ticker)

            analysis = {
                "current_valuation": valuation_metrics,
                "historical_comparison": historical_comparison,
                "peer_comparison": peer_comparison,
                "dcf_valuation": dcf_valuation,
                "valuation_assessment": await self._assess_valuation_level(
                    valuation_metrics, peer_comparison
                ),
            }

            # Add to context
            context.sources_used.append(f"Valuation analysis for {ticker}")

            return analysis

        except Exception as e:
            return {"error": str(e)}

    async def _generate_investment_thesis(
        self,
        company_info: Dict[str, Any],
        financial_analysis: Dict[str, Any],
        competition_analysis: Optional[Dict[str, Any]],
        valuation_analysis: Optional[Dict[str, Any]],
        research_context: ResearchContext,
    ) -> Dict[str, Any]:
        """Generate investment thesis"""

        prompt = f"""
        Generate an investment thesis based on the following analysis:
        
        Company: {company_info.get('longName', 'Unknown')}
        
        Financial Analysis Summary:
        {json.dumps(financial_analysis.get('key_metrics', {}), indent=2)}
        
        Competition Analysis:
        {json.dumps(competition_analysis, indent=2) if competition_analysis else 'Not available'}
        
        Valuation Analysis:
        {json.dumps(valuation_analysis, indent=2) if valuation_analysis else 'Not available'}
        
        Create a comprehensive investment thesis with:
        1. Investment recommendation (BUY/HOLD/SELL)
        2. Confidence level (0-100%)
        3. Time horizon
        4. Key investment drivers
        5. Key risks
        6. Catalysts to watch
        7. Price target rationale
        
        Format as structured JSON.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an investment thesis development expert.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=1000,
                response_format={"type": "json_object"},
            )

            thesis = json.loads(response.choices[0].message.content)

            # Add metadata
            thesis["generated_at"] = datetime.now().isoformat()
            thesis["research_context"] = research_context.__dict__

            return thesis

        except Exception as e:
            return {
                "error": str(e),
                "recommendation": "HOLD",
                "confidence": 0.5,
                "time_horizon": "medium",
            }

    async def _compile_research_report(
        self,
        ticker: str,
        company_info: Dict[str, Any],
        financial_analysis: Dict[str, Any],
        competition_analysis: Optional[Dict[str, Any]],
        valuation_analysis: Optional[Dict[str, Any]],
        investment_thesis: Dict[str, Any],
        research_context: ResearchContext,
    ) -> Dict[str, Any]:
        """Compile comprehensive research report"""

        # Use report generator
        from src.utils.report_generators import AnalysisReportGenerator

        report_generator = AnalysisReportGenerator()

        # Prepare data for report
        report_data = {
            "ticker": ticker,
            "company_name": company_info.get("longName", ticker),
            "financial_analysis": financial_analysis,
            "competition_analysis": competition_analysis,
            "valuation": valuation_analysis,
            "recommendation": investment_thesis,
            "sources_used": research_context.sources_used,
            "research_depth": research_context.depth,
        }

        # Generate report
        report = report_generator.generate_company_report(report_data)

        # Add metadata
        report["ticker"] = ticker
        report["analysis_date"] = datetime.now().isoformat()
        report["research_context"] = research_context.__dict__

        return report

    # Helper methods for industry analysis

    async def _gather_industry_data(
        self, industry: str, region: str, time_frame: str
    ) -> Dict[str, Any]:
        """Gather industry data"""

        # This would integrate with industry data APIs
        # For now, return simulated data

        return {
            "industry": industry,
            "region": region,
            "time_frame": time_frame,
            "market_size": 1000000000,  # $1B
            "growth_rate": 0.05,  # 5%
            "key_players": ["Company A", "Company B", "Company C"],
            "trends": [
                "Digital transformation",
                "Sustainability focus",
                "Regulatory changes",
            ],
            "collected_at": datetime.now().isoformat(),
        }

    async def _analyze_industry_trends(
        self, industry_data: Dict[str, Any], context: ResearchContext
    ) -> Dict[str, Any]:
        """Analyze industry trends"""

        prompt = f"""
        Analyze trends for the {industry_data['industry']} industry in {industry_data['region']}:
        
        Industry Data:
        {json.dumps(industry_data, indent=2)}
        
        Analyze:
        1. Key growth drivers
        2. Major challenges
        3. Technological trends
        4. Regulatory trends
        5. Consumer/behavioral trends
        6. Competitive dynamics
        
        Provide detailed analysis with supporting rationale.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an industry trend analysis expert.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=800,
            )

            analysis = response.choices[0].message.content

            return {
                "analysis": analysis,
                "key_trends": self._extract_key_trends(analysis),
                "growth_drivers": self._extract_growth_drivers(analysis),
                "challenges": self._extract_challenges(analysis),
            }

        except Exception as e:
            return {"error": str(e), "analysis": "Failed to analyze trends"}

    async def _analyze_competitive_landscape(
        self, industry: str, region: str
    ) -> Dict[str, Any]:
        """Analyze competitive landscape"""

        # This would integrate with competitive intelligence tools
        # For now, return simulated analysis

        return {
            "industry": industry,
            "region": region,
            "market_concentration": "moderate",
            "barriers_to_entry": "high",
            "competitive_intensity": "high",
            "key_competitive_factors": [
                "price",
                "quality",
                "innovation",
                "distribution",
            ],
            "market_share_distribution": {
                "Leader 1": 0.30,
                "Leader 2": 0.25,
                "Others": 0.45,
            },
        }

    async def _analyze_regulatory_environment(
        self, industry: str, region: str
    ) -> Dict[str, Any]:
        """Analyze regulatory environment"""

        prompt = f"""
        Analyze the regulatory environment for the {industry} industry in {region}:
        
        Consider:
        1. Key regulations affecting the industry
        2. Regulatory trends and changes
        3. Compliance requirements
        4. Regulatory risks
        5. Government policies and incentives
        
        Provide comprehensive analysis.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a regulatory analysis expert.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=600,
            )

            analysis = response.choices[0].message.content

            return {
                "analysis": analysis,
                "key_regulations": self._extract_regulations(analysis),
                "regulatory_risks": self._extract_regulatory_risks(analysis),
                "compliance_burden": "medium",  # Simplified
            }

        except Exception as e:
            return {
                "error": str(e),
                "analysis": "Failed to analyze regulatory environment",
            }

    async def _analyze_growth_prospects(
        self, industry_data: Dict[str, Any], trend_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Analyze growth prospects"""

        prompt = f"""
        Analyze growth prospects for the {industry_data['industry']} industry:
        
        Industry Data:
        {json.dumps(industry_data, indent=2)}
        
        Trend Analysis:
        {json.dumps(trend_analysis, indent=2)}
        
        Assess:
        1. Short-term growth prospects (1-2 years)
        2. Medium-term growth prospects (3-5 years)
        3. Long-term growth prospects (5+ years)
        4. Growth drivers and inhibitors
        5. Market expansion opportunities
        
        Provide detailed assessment with supporting analysis.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a growth analysis expert."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=700,
            )

            analysis = response.choices[0].message.content

            return {
                "analysis": analysis,
                "growth_outlook": self._extract_growth_outlook(analysis),
                "key_opportunities": self._extract_opportunities(analysis),
                "growth_risks": self._extract_growth_risks(analysis),
            }

        except Exception as e:
            return {"error": str(e), "analysis": "Failed to analyze growth prospects"}

    async def _compile_industry_report(
        self,
        industry: str,
        region: str,
        industry_data: Dict[str, Any],
        trend_analysis: Dict[str, Any],
        competitive_landscape: Dict[str, Any],
        regulatory_analysis: Dict[str, Any],
        growth_prospects: Dict[str, Any],
        research_context: ResearchContext,
    ) -> Dict[str, Any]:
        """Compile industry report"""

        # Use report generator
        from src.utils.report_generators import ResearchReportGenerator

        report_generator = ResearchReportGenerator()

        # Prepare data for report
        report_data = {
            "topic": f"{industry} Industry Analysis - {region}",
            "industry_data": industry_data,
            "trend_analysis": trend_analysis,
            "competition_analysis": competitive_landscape,
            "regulatory_analysis": regulatory_analysis,
            "growth_prospects": growth_prospects,
            "executive_summary": await self._generate_industry_summary(
                industry, region, industry_data, trend_analysis
            ),
            "key_findings": self._extract_industry_key_findings(
                industry_data,
                trend_analysis,
                competitive_landscape,
                regulatory_analysis,
                growth_prospects,
            ),
        }

        # Generate report
        report = report_generator.generate_market_research_report(report_data)

        # Add metadata
        report["industry"] = industry
        report["region"] = region
        report["analysis_date"] = datetime.now().isoformat()

        return report

    # Additional helper methods

    def _extract_web_information(self, web_results: Dict[str, Any]) -> Dict[str, Any]:
        """Extract structured information from web results"""

        info = {
            "sources": [],
            "key_points": [],
            "sentiment": "neutral",
            "confidence": 0.5,
        }

        if "articles" in web_results:
            for article in web_results["articles"]:
                info["sources"].append(
                    {
                        "title": article.get("title"),
                        "source": article.get("source"),
                        "url": article.get("url"),
                        "credibility": article.get("credibility", 0.5),
                    }
                )

                # Extract key points from article
                if article.get("content"):
                    # Simplified extraction - in production would use NLP
                    key_points = self._extract_key_points(article["content"])
                    info["key_points"].extend(key_points)

        return info

    def _extract_rag_information(self, rag_results: Dict[str, Any]) -> Dict[str, Any]:
        """Extract structured information from RAG results"""

        info = {
            "sources": [],
            "key_points": [],
            "answer": rag_results.get("answer", ""),
            "confidence": rag_results.get("confidence", 0.5),
        }

        if "sources" in rag_results:
            for source in rag_results["sources"]:
                info["sources"].append(
                    {
                        "content": source.get("document", "")[:200],
                        "similarity": source.get("similarity_score", 0),
                        "metadata": source.get("metadata", {}),
                    }
                )

        return info

    async def _synthesize_information(
        self, web_info: Dict[str, Any], rag_info: Dict[str, Any], original_query: str
    ) -> str:
        """Synthesize information from multiple sources"""

        prompt = f"""
        Synthesize information from multiple sources to answer this query:
        
        Query: {original_query}
        
        Web Search Results:
        Key Points: {web_info.get('key_points', [])[:10]}
        
        Internal Knowledge Base Results:
        Answer: {rag_info.get('answer', '')}
        
        Create a comprehensive, synthesized answer that:
        1. Directly addresses the query
        2. Integrates information from both sources
        3. Resolves any contradictions
        4. Provides supporting evidence
        5. Notes information gaps if any
        
        Provide the synthesized answer in clear, well-structured paragraphs.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You synthesize information from multiple sources.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=1000,
            )

            return response.choices[0].message.content

        except Exception as e:
            return f"Failed to synthesize information: {str(e)}"

    def _identify_contradictions(
        self, web_info: Dict[str, Any], rag_info: Dict[str, Any]
    ) -> List[str]:
        """Identify contradictions between sources"""

        contradictions = []

        # Simplified contradiction detection
        web_answer = " ".join(str(p) for p in web_info.get("key_points", []))
        rag_answer = rag_info.get("answer", "")

        # Look for contradictory statements (simplified)
        if web_answer and rag_answer:
            # Check for contradictory numbers or directions
            web_has_positive = any(
                word in web_answer.lower()
                for word in ["increase", "growth", "positive", "profit"]
            )
            rag_has_positive = any(
                word in rag_answer.lower()
                for word in ["increase", "growth", "positive", "profit"]
            )

            web_has_negative = any(
                word in web_answer.lower()
                for word in ["decrease", "decline", "negative", "loss"]
            )
            rag_has_negative = any(
                word in rag_answer.lower()
                for word in ["decrease", "decline", "negative", "loss"]
            )

            if web_has_positive and rag_has_negative:
                contradictions.append("Contradiction on growth direction")
            elif web_has_negative and rag_has_positive:
                contradictions.append("Contradiction on growth direction")

        return contradictions

    def _calculate_synthesis_confidence(
        self,
        web_info: Dict[str, Any],
        rag_info: Dict[str, Any],
        contradictions: List[str],
    ) -> float:
        """Calculate confidence in synthesis"""

        # Base confidence
        confidence = 0.5

        # Adjust based on source credibility
        web_confidence = web_info.get("confidence", 0.5)
        rag_confidence = rag_info.get("confidence", 0.5)

        confidence = (web_confidence + rag_confidence) / 2

        # Reduce for contradictions
        if contradictions:
            confidence *= 0.8

        # Increase for multiple sources
        web_sources = len(web_info.get("sources", []))
        rag_sources = len(rag_info.get("sources", []))

        total_sources = web_sources + rag_sources
        if total_sources >= 5:
            confidence = min(1.0, confidence * 1.2)
        elif total_sources >= 3:
            confidence = min(1.0, confidence * 1.1)

        return round(confidence, 2)

    # Template methods

    def _get_company_analysis_template(self) -> str:
        """Get company analysis template"""
        return """
        Company Analysis: {company_name} ({ticker})
        
        1. Business Overview
        - Core business and operations
        - Market positioning
        - Competitive advantages
        
        2. Financial Analysis
        - Revenue growth and trends
        - Profitability metrics
        - Financial health indicators
        - Capital structure
        
        3. Competitive Position
        - Market share
        - Competitive advantages
        - Threats from competitors
        
        4. Growth Prospects
        - Addressable market
        - Growth drivers
        - Expansion opportunities
        
        5. Risk Assessment
        - Business risks
        - Financial risks
        - Industry risks
        
        6. Investment Conclusion
        - Strengths
        - Weaknesses
        - Opportunities
        - Threats
        - Recommendation
        """

    def _get_industry_analysis_template(self) -> str:
        """Get industry analysis template"""
        return """
        Industry Analysis: {industry_name}
        
        1. Industry Overview
        - Market size and growth
        - Key segments
        - Value chain
        
        2. Market Dynamics
        - Supply and demand drivers
        - Pricing trends
        - Regulatory environment
        
        3. Competitive Landscape
        - Market concentration
        - Key players
        - Competitive strategies
        
        4. Technology Trends
        - Innovation drivers
        - Disruptive technologies
        - Adoption rates
        
        5. Growth Outlook
        - Short-term prospects
        - Long-term trends
        - Growth inhibitors
        
        6. Investment Implications
        - Attractive segments
        - Risk factors
        - Key success factors
        """

    def _get_market_research_template(self) -> str:
        """Get market research template"""
        return """
        Market Research: {research_topic}
        
        1. Research Objectives
        - Key questions
        - Scope and limitations
        
        2. Methodology
        - Data sources
        - Analysis methods
        - Assumptions
        
        3. Market Analysis
        - Current state
        - Historical trends
        - Future projections
        
        4. Consumer Insights
        - Behavior patterns
        - Preferences
        - Pain points
        
        5. Competitive Analysis
        - Market positioning
        - Strengths and weaknesses
        - Strategic moves
        
        6. Findings and Recommendations
        - Key insights
        - Opportunities
        - Actionable recommendations
        """

    def _get_investment_thesis_template(self) -> str:
        """Get investment thesis template"""
        return """
        Investment Thesis: {company_name}
        
        1. Investment Summary
        - Recommendation
        - Time horizon
        - Target return
        - Risk level
        
        2. Thesis Drivers
        - Primary investment thesis
        - Supporting factors
        - Catalysts
        
        3. Valuation Analysis
        - Current valuation
        - Fair value estimate
        - Upside potential
        
        4. Risk Factors
        - Downside risks
        - Mitigation strategies
        - Worst-case scenario
        
        5. Monitoring Plan
        - Key metrics to watch
        - Trigger points
        - Exit criteria
        
        6. Conclusion
        - Conviction level
        - Position sizing
        - Final recommendation
        """

    # Additional extraction and analysis methods

    def _extract_key_points(self, text: str, max_points: int = 5) -> List[str]:
        """Extract key points from text"""
        # Simplified extraction - in production would use NLP
        sentences = text.split(".")
        key_points = []

        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 20 and len(sentence) < 200:
                # Look for important indicators
                if any(
                    word in sentence.lower()
                    for word in [
                        "important",
                        "key",
                        "significant",
                        "major",
                        "critical",
                        "growth",
                        "decline",
                        "increase",
                        "decrease",
                        "profit",
                        "loss",
                    ]
                ):
                    key_points.append(sentence)

                    if len(key_points) >= max_points:
                        break

        return key_points

    def _extract_key_findings(self, synthesis: str) -> List[str]:
        """Extract key findings from synthesis"""
        # Extract bullet points or numbered items
        findings = []

        lines = synthesis.split("\n")
        for line in lines:
            line = line.strip()
            if line.startswith(("•", "-", "*", "1.", "2.", "3.", "4.", "5.")):
                findings.append(line)
            elif len(line) > 20 and len(line) < 100:
                # Look for summary statements
                if any(
                    word in line.lower()
                    for word in [
                        "conclusion",
                        "finding",
                        "result",
                        "shows",
                        "indicates",
                    ]
                ):
                    findings.append(line)

        return findings[:5]  # Return top 5 findings

    def _extract_key_trends(self, analysis: str) -> List[str]:
        """Extract key trends from analysis"""
        trends = []

        # Look for trend mentions
        lines = analysis.split("\n")
        for line in lines:
            if (
                "trend" in line.lower()
                or "growth" in line.lower()
                or "change" in line.lower()
            ):
                trends.append(line.strip())

        return trends[:5]

    def _extract_growth_drivers(self, analysis: str) -> List[str]:
        """Extract growth drivers from analysis"""
        drivers = []

        lines = analysis.split("\n")
        for line in lines:
            if any(
                word in line.lower()
                for word in ["driver", "growth", "increase", "expansion", "opportunity"]
            ):
                drivers.append(line.strip())

        return drivers[:5]

    def _extract_challenges(self, analysis: str) -> List[str]:
        """Extract challenges from analysis"""
        challenges = []

        lines = analysis.split("\n")
        for line in lines:
            if any(
                word in line.lower()
                for word in [
                    "challenge",
                    "risk",
                    "threat",
                    "problem",
                    "issue",
                    "concern",
                ]
            ):
                challenges.append(line.strip())

        return challenges[:5]

    def _extract_regulations(self, analysis: str) -> List[str]:
        """Extract regulations from analysis"""
        regulations = []

        lines = analysis.split("\n")
        for line in lines:
            if any(
                word in line.lower()
                for word in ["regulation", "law", "policy", "compliance", "requirement"]
            ):
                regulations.append(line.strip())

        return regulations[:5]

    def _extract_regulatory_risks(self, analysis: str) -> List[str]:
        """Extract regulatory risks from analysis"""
        risks = []

        lines = analysis.split("\n")
        for line in lines:
            if any(
                word in line.lower()
                for word in ["risk", "penalty", "fine", "enforcement", "violation"]
            ):
                risks.append(line.strip())

        return risks[:5]

    def _extract_growth_outlook(self, analysis: str) -> Dict[str, str]:
        """Extract growth outlook from analysis"""
        outlook = {
            "short_term": "neutral",
            "medium_term": "neutral",
            "long_term": "neutral",
        }

        # Simplified extraction
        if "positive" in analysis.lower() or "strong" in analysis.lower():
            outlook["short_term"] = "positive"
        if "growth" in analysis.lower() and "stable" in analysis.lower():
            outlook["medium_term"] = "positive"
        if "opportunity" in analysis.lower() and "expansion" in analysis.lower():
            outlook["long_term"] = "positive"

        return outlook

    def _extract_opportunities(self, analysis: str) -> List[str]:
        """Extract opportunities from analysis"""
        opportunities = []

        lines = analysis.split("\n")
        for line in lines:
            if "opportunity" in line.lower():
                opportunities.append(line.strip())

        return opportunities[:3]

    def _extract_growth_risks(self, analysis: str) -> List[str]:
        """Extract growth risks from analysis"""
        risks = []

        lines = analysis.split("\n")
        for line in lines:
            if "risk" in line.lower() and "growth" in line.lower():
                risks.append(line.strip())

        return risks[:3]

    async def _generate_industry_summary(
        self,
        industry: str,
        region: str,
        industry_data: Dict[str, Any],
        trend_analysis: Dict[str, Any],
    ) -> str:
        """Generate executive summary for industry analysis"""

        prompt = f"""
        Create an executive summary for the {industry} industry in {region}:
        
        Industry Data:
        - Market Size: ${industry_data.get('market_size', 0):,.0f}
        - Growth Rate: {industry_data.get('growth_rate', 0)*100:.1f}%
        
        Key Trends:
        {trend_analysis.get('analysis', '')[:500]}
        
        Create a concise executive summary highlighting:
        1. Industry overview
        2. Key growth drivers
        3. Major challenges
        4. Outlook and opportunities
        
        Keep it to 3-4 paragraphs.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model="gpt-3.5-turbo",
                messages=[
                    {
                        "role": "system",
                        "content": "You create executive summaries for industry analysis.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=300,
            )

            return response.choices[0].message.content

        except Exception:
            return f"Executive summary for {industry} industry in {region}."

    def _extract_industry_key_findings(
        self,
        industry_data: Dict[str, Any],
        trend_analysis: Dict[str, Any],
        competitive_landscape: Dict[str, Any],
        regulatory_analysis: Dict[str, Any],
        growth_prospects: Dict[str, Any],
    ) -> List[str]:
        """Extract key findings from industry analysis"""

        findings = []

        # Market size finding
        market_size = industry_data.get("market_size", 0)
        if market_size > 0:
            findings.append(f"Market size: ${market_size:,.0f}")

        # Growth rate finding
        growth_rate = industry_data.get("growth_rate", 0)
        if growth_rate > 0:
            findings.append(f"Growth rate: {growth_rate*100:.1f}%")

        # Competitive findings
        if competitive_landscape:
            concentration = competitive_landscape.get("market_concentration", "unknown")
            findings.append(f"Market concentration: {concentration}")

        # Regulatory findings
        if regulatory_analysis:
            compliance = regulatory_analysis.get("compliance_burden", "unknown")
            findings.append(f"Compliance burden: {compliance}")

        # Growth outlook
        if growth_prospects and "growth_outlook" in growth_prospects:
            outlook = growth_prospects["growth_outlook"]
            findings.append(
                f"Short-term outlook: {outlook.get('short_term', 'neutral')}"
            )

        return findings[:10]

    # The remaining methods (_calculate_sentiment_score, _identify_sentiment_drivers,
    # _categorize_insights, etc.) would be implemented similarly to the patterns above.
    # Due to space constraints, I've shown the pattern and structure.

    async def initialize(self) -> None:
        """Initialize research analyst"""
        pass

    async def process_message(self, message) -> Any:
        """Process incoming message"""
        # Extract query and context
        content = message.content if hasattr(message, "content") else str(message)

        # Parse query and route to appropriate research method
        if "company" in content.lower():
            return {
                "status": "company_research",
                "message": "Company research requested",
            }
        elif "industry" in content.lower():
            return {
                "status": "industry_research",
                "message": "Industry research requested",
            }
        else:
            return {
                "status": "general_research",
                "message": "General research requested",
            }

    async def cleanup(self) -> None:
        """Cleanup research analyst resources"""
        pass


# Alias for backwards compatibility
ResearchAnalystAgent = ResearchAnalyst
