# src/tools/research_tools.py
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import asyncio
import aiohttp
import json
import re

import openai
from bs4 import BeautifulSoup
import pandas as pd
import yfinance as yf
from newsapi import NewsApiClient

from src.core.structured_outputs import StructuredOutput, PydanticOutput
from src.utils.data_processors import TextProcessor


@dataclass
class ResearchSource:
    """Research source information"""

    name: str
    url: str
    credibility_score: float
    last_accessed: datetime
    content_type: str  # news, report, filing, article


class ResearchToolkit:
    """Comprehensive research toolkit for financial analysis"""

    def __init__(
        self, newsapi_key: Optional[str] = None, sec_api_key: Optional[str] = None
    ):
        self.newsapi_key = newsapi_key
        self.sec_api_key = sec_api_key

        # Initialize clients
        if newsapi_key:
            self.news_client = NewsApiClient(api_key=newsapi_key)

        # Initialize text processor
        self.text_processor = TextProcessor()

        # Source credibility database (in production would be in DB)
        self.source_credibility = {
            "reuters.com": 0.9,
            "bloomberg.com": 0.9,
            "wsj.com": 0.95,
            "ft.com": 0.9,
            "cnbc.com": 0.8,
            "investopedia.com": 0.7,
            "seekingalpha.com": 0.6,
            "yahoo.com/finance": 0.7,
            "sec.gov": 1.0,  # Official source
            "fred.stlouisfed.org": 1.0,  # Official economic data
        }

    async def search_financial_news(
        self, query: str, max_results: int = 10, days_back: int = 7
    ) -> List[Dict[str, Any]]:
        """Search for financial news articles"""

        articles = []

        try:
            # Use NewsAPI if available
            if hasattr(self, "news_client"):
                response = self.news_client.get_everything(
                    q=query,
                    language="en",
                    sort_by="relevancy",
                    page_size=max_results,
                    from_param=(datetime.now() - timedelta(days=days_back)).strftime(
                        "%Y-%m-%d"
                    ),
                )

                for article in response.get("articles", []):
                    articles.append(
                        {
                            "title": article.get("title", ""),
                            "description": article.get("description", ""),
                            "url": article.get("url", ""),
                            "source": article.get("source", {}).get("name", ""),
                            "published_at": article.get("publishedAt", ""),
                            "content": article.get("content", ""),
                            "credibility": self._get_source_credibility(
                                article.get("url", "")
                            ),
                        }
                    )

            # Fallback: Yahoo Finance news
            else:
                articles = await self._search_yahoo_finance_news(query, max_results)

        except Exception as e:
            print(f"News search error: {e}")

        return articles

    async def fetch_company_filings(
        self, ticker: str, filing_type: str = "10-K", year: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Fetch company SEC filings"""

        filings = []

        try:
            # Use yfinance for basic filing info
            stock = yf.Ticker(ticker)

            # Get financials
            if filing_type == "10-K":
                # Get annual financials
                financials = stock.financials
                if not financials.empty:
                    filings.append(
                        {
                            "type": "10-K",
                            "period": "annual",
                            "data": financials.to_dict(),
                            "as_of": datetime.now().isoformat(),
                            "source": "yfinance",
                        }
                    )

            elif filing_type == "10-Q":
                # Get quarterly financials
                quarterly_financials = stock.quarterly_financials
                if not quarterly_financials.empty:
                    filings.append(
                        {
                            "type": "10-Q",
                            "period": "quarterly",
                            "data": quarterly_financials.to_dict(),
                            "as_of": datetime.now().isoformat(),
                            "source": "yfinance",
                        }
                    )

            # Get additional info
            info = stock.info
            if info:
                filings.append(
                    {
                        "type": "company_info",
                        "data": {
                            "name": info.get("longName"),
                            "sector": info.get("sector"),
                            "industry": info.get("industry"),
                            "market_cap": info.get("marketCap"),
                            "employees": info.get("fullTimeEmployees"),
                        },
                        "as_of": datetime.now().isoformat(),
                        "source": "yfinance",
                    }
                )

        except Exception as e:
            print(f"Error fetching filings: {e}")

        return filings

    async def analyze_market_sentiment(
        self, ticker: str, days: int = 30
    ) -> Dict[str, Any]:
        """Analyze market sentiment for a ticker"""

        try:
            # Fetch news articles
            news_articles = await self.search_financial_news(
                query=ticker, max_results=50, days_back=days
            )

            if not news_articles:
                return {
                    "sentiment": "neutral",
                    "confidence": 0.0,
                    "articles_analyzed": 0,
                }

            # Analyze sentiment using LLM
            sentiments = []
            confidence_scores = []

            for article in news_articles[:10]:  # Analyze first 10 articles
                sentiment_result = await self._analyze_article_sentiment(article)
                sentiments.append(sentiment_result["sentiment"])
                confidence_scores.append(sentiment_result["confidence"])

            # Aggregate sentiment
            sentiment_counts = {
                "positive": sentiments.count("positive"),
                "negative": sentiments.count("negative"),
                "neutral": sentiments.count("neutral"),
            }

            # Determine overall sentiment
            total = sum(sentiment_counts.values())
            if total > 0:
                dominant_sentiment = max(sentiment_counts, key=sentiment_counts.get)
                sentiment_score = (
                    sentiment_counts["positive"] - sentiment_counts["negative"]
                ) / total

                # Calculate confidence
                avg_confidence = (
                    sum(confidence_scores) / len(confidence_scores)
                    if confidence_scores
                    else 0.5
                )

                return {
                    "ticker": ticker,
                    "overall_sentiment": dominant_sentiment,
                    "sentiment_score": sentiment_score,
                    "confidence": avg_confidence,
                    "article_count": len(news_articles),
                    "sentiment_breakdown": sentiment_counts,
                    "time_period": f"last_{days}_days",
                    "analysis_date": datetime.now().isoformat(),
                }

        except Exception as e:
            print(f"Sentiment analysis error: {e}")

        return {"sentiment": "neutral", "confidence": 0.0, "error": str(e)}

    async def gather_competitor_analysis(
        self, ticker: str, include_financials: bool = True
    ) -> Dict[str, Any]:
        """Gather competitor analysis for a company"""

        try:
            stock = yf.Ticker(ticker)
            info = stock.info

            if not info:
                return {"error": "No information available for ticker"}

            # Get sector and industry
            sector = info.get("sector")
            industry = info.get("industry")

            # Find competitors in same industry (simplified)
            competitors = []

            # Predefined competitor lists by industry (simplified)
            industry_competitors = {
                "Technology": ["AAPL", "MSFT", "GOOGL", "AMZN", "META"],
                "Financial Services": ["JPM", "BAC", "WFC", "GS", "MS"],
                "Healthcare": ["JNJ", "PFE", "UNH", "MRK", "ABT"],
                "Consumer Cyclical": ["AMZN", "TSLA", "HD", "NKE", "MCD"],
            }

            if sector in industry_competitors:
                competitor_tickers = industry_competitors[sector]
            else:
                # Fallback: major indices
                competitor_tickers = ["SPY", "QQQ", "DIA"]

            # Gather competitor data
            for comp_ticker in competitor_tickers:
                if comp_ticker != ticker:
                    comp_data = await self._get_competitor_data(
                        comp_ticker, include_financials
                    )
                    if comp_data:
                        competitors.append(comp_data)

            return {
                "company": {
                    "ticker": ticker,
                    "name": info.get("longName"),
                    "sector": sector,
                    "industry": industry,
                    "market_cap": info.get("marketCap"),
                },
                "competitors": competitors,
                "total_competitors": len(competitors),
                "analysis_date": datetime.now().isoformat(),
            }

        except Exception as e:
            print(f"Competitor analysis error: {e}")
            return {"error": str(e)}

    async def perform_macro_economic_analysis(
        self, country: str = "US", indicators: List[str] = None
    ) -> Dict[str, Any]:
        """Perform macroeconomic analysis"""

        if indicators is None:
            indicators = ["GDP", "inflation", "unemployment", "interest_rate"]

        macro_data = {}

        try:
            # Fetch economic indicators (simplified - in production would use APIs)
            for indicator in indicators:
                if indicator == "GDP":
                    # Simulated GDP data
                    macro_data["GDP"] = {
                        "value": 28000,  # in billions
                        "growth_rate": 0.025,
                        "period": "Q4 2024",
                        "source": "simulated",
                    }
                elif indicator == "inflation":
                    macro_data["inflation"] = {
                        "cpi": 3.2,
                        "core_cpi": 3.8,
                        "period": "December 2024",
                        "trend": "decreasing",
                        "source": "simulated",
                    }
                elif indicator == "unemployment":
                    macro_data["unemployment"] = {
                        "rate": 3.7,
                        "trend": "stable",
                        "period": "December 2024",
                        "source": "simulated",
                    }
                elif indicator == "interest_rate":
                    macro_data["interest_rate"] = {
                        "fed_funds_rate": 5.5,
                        "trend": "stable",
                        "last_change": "July 2023",
                        "source": "simulated",
                    }

            # Analyze overall economic health
            health_score = await self._assess_economic_health(macro_data)

            return {
                "country": country,
                "indicators": macro_data,
                "overall_health": health_score,
                "analysis_date": datetime.now().isoformat(),
                "recommendations": self._generate_macro_recommendations(
                    macro_data, health_score
                ),
            }

        except Exception as e:
            print(f"Macro analysis error: {e}")
            return {"error": str(e)}

    async def extract_key_financial_metrics(self, document_text: str) -> Dict[str, Any]:
        """Extract key financial metrics from document text"""

        try:
            # Use LLM for extraction
            prompt = f"""
            Extract key financial metrics and information from this document text:
            
            Document Text:
            {document_text[:3000]}  # Limit text for token constraints
            
            Extract the following information if present:
            1. Revenue/Income figures
            2. Profit/Earnings metrics
            3. Growth rates
            4. Key ratios (P/E, P/S, Debt/Equity, etc.)
            5. Important dates and periods
            6. Company mentions
            7. Market trends mentioned
            
            Return as structured JSON.
            """

            response = await openai.ChatCompletion.acreate(
                model="gpt-4",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a financial document analysis expert.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=1000,
                response_format={"type": "json_object"},
            )

            metrics = json.loads(response.choices[0].message.content)

            # Add extraction metadata
            metrics["extraction_metadata"] = {
                "text_length": len(document_text),
                "extracted_at": datetime.now().isoformat(),
                "model_used": "gpt-4",
                "confidence": 0.8,  # Simplified confidence score
            }

            return metrics

        except Exception as e:
            print(f"Metric extraction error: {e}")
            return {"error": str(e)}

    async def compare_multiple_sources(
        self, sources: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compare information from multiple sources"""

        if len(sources) < 2:
            return {"error": "Need at least 2 sources for comparison"}

        try:
            # Extract key information from each source
            source_analyses = []
            for source in sources:
                analysis = await self._analyze_source_content(source)
                source_analyses.append(analysis)

            # Find consensus and conflicts
            consensus, conflicts = self._find_consensus_and_conflicts(source_analyses)

            # Assess source reliability
            reliability_assessment = self._assess_source_reliability(sources)

            return {
                "total_sources": len(sources),
                "source_analyses": source_analyses,
                "consensus_findings": consensus,
                "conflicting_information": conflicts,
                "reliability_assessment": reliability_assessment,
                "recommended_source": self._recommend_best_source(
                    sources, source_analyses
                ),
                "comparison_date": datetime.now().isoformat(),
            }

        except Exception as e:
            print(f"Source comparison error: {e}")
            return {"error": str(e)}

    async def generate_research_report(
        self,
        topic: str,
        sources: List[Dict[str, Any]],
        analysis_depth: str = "standard",
    ) -> Dict[str, Any]:
        """Generate comprehensive research report"""

        try:
            # Gather information
            research_data = await self._gather_research_data(topic, sources)

            # Analyze data
            analysis_results = await self._analyze_research_data(
                research_data, analysis_depth
            )

            # Generate report
            report = await self._generate_report_content(topic, analysis_results)

            return {
                "report_id": f"research_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                "topic": topic,
                "executive_summary": report["executive_summary"],
                "key_findings": report["key_findings"],
                "detailed_analysis": report["detailed_analysis"],
                "recommendations": report["recommendations"],
                "sources_used": [s.get("source", "Unknown") for s in sources],
                "generated_at": datetime.now().isoformat(),
                "analysis_depth": analysis_depth,
            }

        except Exception as e:
            print(f"Report generation error: {e}")
            return {"error": str(e)}

    # Helper methods

    async def _search_yahoo_finance_news(
        self, query: str, max_results: int
    ) -> List[Dict[str, Any]]:
        """Search Yahoo Finance for news"""
        articles = []

        try:
            # Use yfinance for news
            ticker = yf.Ticker(query.split()[0])  # Use first word as ticker
            news = ticker.news

            for item in news[:max_results]:
                articles.append(
                    {
                        "title": item.get("title", ""),
                        "publisher": item.get("publisher", ""),
                        "link": item.get("link", ""),
                        "published_at": datetime.fromtimestamp(
                            item.get("providerPublishTime", 0)
                        ).isoformat(),
                        "content": "",  # Would need to fetch separately
                        "credibility": 0.7,  # Default for financial news
                    }
                )

        except Exception:
            pass

        return articles

    async def _analyze_article_sentiment(
        self, article: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Analyze sentiment of a single article"""

        content = article.get(
            "content", article.get("description", article.get("title", ""))
        )

        if not content or len(content) < 10:
            return {"sentiment": "neutral", "confidence": 0.5}

        prompt = f"""
        Analyze the sentiment of this financial news content regarding market impact:
        
        Content: {content[:500]}
        
        Return sentiment as one of: positive, negative, neutral.
        Also provide a confidence score between 0 and 1.
        
        Return as JSON: {{"sentiment": "sentiment_value", "confidence": confidence_value}}
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model="gpt-3.5-turbo",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a financial sentiment analysis expert.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=100,
                response_format={"type": "json_object"},
            )

            result = json.loads(response.choices[0].message.content)
            return {
                "sentiment": result.get("sentiment", "neutral"),
                "confidence": float(result.get("confidence", 0.5)),
            }

        except Exception:
            return {"sentiment": "neutral", "confidence": 0.5}

    async def _get_competitor_data(
        self, ticker: str, include_financials: bool
    ) -> Dict[str, Any]:
        """Get data for a competitor"""

        try:
            stock = yf.Ticker(ticker)
            info = stock.info

            if not info:
                return None

            competitor_data = {
                "ticker": ticker,
                "name": info.get("longName", ticker),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "market_cap": info.get("marketCap"),
                "pe_ratio": info.get("trailingPE"),
                "price": info.get("currentPrice"),
            }

            if include_financials:
                # Get basic financials
                financials = stock.financials
                if not financials.empty and not financials.columns.empty:
                    latest_year = financials.columns[0]
                    competitor_data["financials"] = {
                        "revenue": (
                            financials.loc["Total Revenue", latest_year]
                            if "Total Revenue" in financials.index
                            else None
                        ),
                        "net_income": (
                            financials.loc["Net Income", latest_year]
                            if "Net Income" in financials.index
                            else None
                        ),
                    }

            return competitor_data

        except Exception:
            return None

    async def _assess_economic_health(self, macro_data: Dict[str, Any]) -> float:
        """Assess overall economic health score (0-1)"""

        # Simple scoring (in production would be more sophisticated)
        score = 0.5

        if "GDP" in macro_data:
            gdp_growth = macro_data["GDP"].get("growth_rate", 0)
            if gdp_growth > 0.03:
                score += 0.2
            elif gdp_growth < 0:
                score -= 0.2

        if "inflation" in macro_data:
            inflation = macro_data["inflation"].get("cpi", 3.0)
            if 1.5 <= inflation <= 2.5:
                score += 0.15
            elif inflation > 4:
                score -= 0.15

        if "unemployment" in macro_data:
            unemployment = macro_data["unemployment"].get("rate", 4.0)
            if unemployment < 4:
                score += 0.1
            elif unemployment > 6:
                score -= 0.1

        # Ensure score is between 0 and 1
        return max(0.0, min(1.0, score))

    def _generate_macro_recommendations(
        self, macro_data: Dict[str, Any], health_score: float
    ) -> List[str]:
        """Generate macroeconomic investment recommendations"""

        recommendations = []

        if health_score > 0.7:
            recommendations.append(
                "Strong economic fundamentals - consider growth-oriented investments"
            )
        elif health_score < 0.3:
            recommendations.append(
                "Economic weakness detected - consider defensive positioning"
            )

        if "inflation" in macro_data:
            inflation = macro_data["inflation"].get("cpi", 3.0)
            if inflation > 3:
                recommendations.append(
                    "Elevated inflation - consider inflation-protected assets"
                )

        if "interest_rate" in macro_data:
            rate = macro_data["interest_rate"].get("fed_funds_rate", 5.0)
            if rate > 4:
                recommendations.append(
                    "High interest rates - fixed income may be attractive"
                )

        return recommendations

    async def _analyze_source_content(self, source: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze content from a single source"""

        content = source.get(
            "content", source.get("description", source.get("title", ""))
        )

        if not content:
            return {"error": "No content to analyze"}

        prompt = f"""
        Analyze this financial source content and extract key information:
        
        Content: {content[:1000]}
        
        Extract:
        1. Main topic/thesis
        2. Key facts/figures mentioned
        3. Conclusions/recommendations
        4. Tone/perspective (bullish, bearish, neutral)
        5. Confidence level of assertions
        
        Return as structured JSON.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model="gpt-3.5-turbo",
                messages=[
                    {
                        "role": "system",
                        "content": "You analyze financial source content.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=500,
                response_format={"type": "json_object"},
            )

            analysis = json.loads(response.choices[0].message.content)

            # Add source metadata
            analysis["source_metadata"] = {
                "url": source.get("url", ""),
                "title": source.get("title", ""),
                "published_at": source.get("published_at", ""),
                "credibility": source.get("credibility", 0.5),
            }

            return analysis

        except Exception as e:
            return {"error": str(e), "content_preview": content[:100]}

    def _find_consensus_and_conflicts(
        self, source_analyses: List[Dict]
    ) -> Tuple[List, List]:
        """Find consensus and conflicts across source analyses"""

        # Simplified implementation
        consensus = []
        conflicts = []

        # Look for common topics
        topics = []
        for analysis in source_analyses:
            if "Main topic/thesis" in analysis:
                topics.append(analysis["Main topic/thesis"])

        # Find most common topic
        if topics:
            from collections import Counter

            topic_counts = Counter(topics)
            most_common = topic_counts.most_common(1)[0]
            if most_common[1] > len(source_analyses) / 2:
                consensus.append(f"Topic consensus: {most_common[0]}")

        # Look for conflicting recommendations
        recommendations = []
        for analysis in source_analyses:
            if "Conclusions/recommendations" in analysis:
                rec = str(analysis["Conclusions/recommendations"])
                if rec and rec != "None":
                    recommendations.append(rec)

        if len(set(recommendations)) > 1:
            conflicts.append(f"Conflicting recommendations: {set(recommendations)}")

        return consensus, conflicts

    def _assess_source_reliability(self, sources: List[Dict]) -> Dict[str, float]:
        """Assess reliability of sources"""

        reliability = {}

        for source in sources:
            source_name = source.get("source", source.get("url", "unknown"))
            credibility = source.get("credibility", 0.5)

            # Additional factors
            factors = {
                "recency": self._assess_recency(source.get("published_at", "")),
                "authority": self._assess_authority(source_name),
                "completeness": len(source.get("content", "")) > 100,
            }

            # Calculate weighted reliability score
            reliability_score = (
                0.5 * credibility
                + 0.2 * factors["recency"]
                + 0.2 * factors["authority"]
                + 0.1 * factors["completeness"]
            )

            reliability[source_name] = reliability_score

        return reliability

    def _recommend_best_source(self, sources: List[Dict], analyses: List[Dict]) -> str:
        """Recommend the best source based on analysis"""

        if not sources:
            return "No sources available"

        # Simple recommendation: highest credibility
        best_source = max(sources, key=lambda x: x.get("credibility", 0))
        return best_source.get("source", best_source.get("url", "unknown"))

    def _assess_recency(self, published_at: str) -> float:
        """Assess recency of source"""
        if not published_at:
            return 0.5

        try:
            pub_date = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
            days_old = (datetime.now(pub_date.tzinfo) - pub_date).days

            if days_old < 1:
                return 1.0
            elif days_old < 7:
                return 0.8
            elif days_old < 30:
                return 0.6
            else:
                return 0.3
        except:
            return 0.5

    def _assess_authority(self, source_name: str) -> float:
        """Assess authority of source"""
        authority_scores = {
            "Reuters": 0.9,
            "Bloomberg": 0.9,
            "Wall Street Journal": 0.95,
            "Financial Times": 0.9,
            "CNBC": 0.8,
            "SEC": 1.0,
            "Federal Reserve": 1.0,
        }

        for key, score in authority_scores.items():
            if key.lower() in source_name.lower():
                return score

        return 0.5

    async def _gather_research_data(
        self, topic: str, sources: List[Dict]
    ) -> Dict[str, Any]:
        """Gather research data for report generation"""

        # Search for additional information if needed
        if len(sources) < 3:
            additional_sources = await self.search_financial_news(
                query=topic, max_results=5
            )
            sources.extend(additional_sources)

        # Analyze each source
        source_analyses = []
        for source in sources:
            analysis = await self._analyze_source_content(source)
            source_analyses.append(analysis)

        return {
            "topic": topic,
            "sources": sources,
            "source_analyses": source_analyses,
            "gathered_at": datetime.now().isoformat(),
        }

    async def _analyze_research_data(
        self, research_data: Dict, analysis_depth: str
    ) -> Dict[str, Any]:
        """Analyze gathered research data"""

        prompt = f"""
        Analyze this research data on '{research_data["topic"]}' and provide insights:
        
        Source Analyses: {json.dumps(research_data["source_analyses"][:3], indent=2)}
        
        Analysis Depth: {analysis_depth}
        
        Provide:
        1. Key findings summary
        2. Trends and patterns identified
        3. Consensus vs conflicting information
        4. Gaps in information
        5. Implications for investors/decision-makers
        
        Return as structured JSON.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model="gpt-4",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a financial research analyst.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=1000,
                response_format={"type": "json_object"},
            )

            analysis = json.loads(response.choices[0].message.content)
            return analysis

        except Exception as e:
            return {"error": str(e), "analysis": "Failed to analyze research data"}

    async def _generate_report_content(
        self, topic: str, analysis_results: Dict
    ) -> Dict[str, Any]:
        """Generate report content from analysis"""

        prompt = f"""
        Generate a comprehensive research report on '{topic}' based on this analysis:
        
        Analysis Results: {json.dumps(analysis_results, indent=2)}
        
        Structure the report with:
        1. Executive Summary (1 paragraph)
        2. Key Findings (bullet points)
        3. Detailed Analysis (several paragraphs)
        4. Recommendations (actionable items)
        5. Risk Factors
        6. Conclusion
        
        Return as structured JSON.
        """

        try:
            response = await openai.ChatCompletion.acreate(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "You are a financial report writer."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=1500,
                response_format={"type": "json_object"},
            )

            report = json.loads(response.choices[0].message.content)
            return report

        except Exception as e:
            return {
                "executive_summary": f"Report generation failed: {str(e)}",
                "key_findings": [],
                "detailed_analysis": "",
                "recommendations": [],
            }

    def _get_source_credibility(self, url: str) -> float:
        """Get credibility score for a source URL"""
        for domain, score in self.source_credibility.items():
            if domain in url:
                return score

        # Default scores for common domains
        if any(ext in url for ext in [".edu", ".gov", ".org"]):
            return 0.8
        elif any(ext in url for ext in [".com", ".net"]):
            return 0.6
        else:
            return 0.5


class ResearchAlertSystem:
    """System for setting up and managing research alerts"""

    def __init__(self):
        self.active_alerts = {}
        self.alert_history = []

    async def setup_alert(
        self, topic: str, conditions: Dict[str, Any], channels: List[str], user_id: str
    ) -> str:
        """Setup a new research alert"""

        alert_id = f"alert_{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        self.active_alerts[alert_id] = {
            "topic": topic,
            "conditions": conditions,
            "channels": channels,
            "user_id": user_id,
            "created_at": datetime.now().isoformat(),
            "last_checked": None,
            "trigger_count": 0,
            "is_active": True,
        }

        return alert_id

    async def check_alerts(self):
        """Check all active alerts"""
        for alert_id, alert in self.active_alerts.items():
            if alert["is_active"]:
                await self._check_single_alert(alert_id, alert)

    async def _check_single_alert(self, alert_id: str, alert: Dict[str, Any]):
        """Check a single alert"""

        # Search for recent information on the topic
        toolkit = ResearchToolkit()
        recent_articles = await toolkit.search_financial_news(
            query=alert["topic"], max_results=10, days_back=1  # Last 24 hours
        )

        # Check conditions
        triggered = self._check_conditions(recent_articles, alert["conditions"])

        if triggered:
            # Update alert
            alert["trigger_count"] += 1
            alert["last_triggered"] = datetime.now().isoformat()

            # Send notifications
            await self._send_notifications(alert, recent_articles)

            # Log trigger
            self.alert_history.append(
                {
                    "alert_id": alert_id,
                    "triggered_at": datetime.now().isoformat(),
                    "topic": alert["topic"],
                    "articles_found": len(recent_articles),
                    "user_id": alert["user_id"],
                }
            )

        alert["last_checked"] = datetime.now().isoformat()

    def _check_conditions(self, articles: List[Dict], conditions: Dict) -> bool:
        """Check if conditions are met"""

        if not articles:
            return False

        # Check volume condition
        if "min_articles" in conditions:
            if len(articles) < conditions["min_articles"]:
                return False

        # Check sentiment condition
        if "sentiment" in conditions:
            # Would need sentiment analysis
            pass

        # Check source credibility condition
        if "min_credibility" in conditions:
            avg_credibility = sum(a.get("credibility", 0.5) for a in articles) / len(
                articles
            )
            if avg_credibility < conditions["min_credibility"]:
                return False

        return True

    async def _send_notifications(self, alert: Dict, articles: List[Dict]):
        """Send notifications for triggered alert"""

        # Simplified - in production would integrate with email/SMS/chat services
        notification_message = f"""
        Research Alert Triggered!
        
        Topic: {alert['topic']}
        Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        Articles Found: {len(articles)}
        
        Top Article: {articles[0].get('title', 'No title')}
        Source: {articles[0].get('source', 'Unknown')}
        """

        print(f"Notification for user {alert['user_id']}: {notification_message}")

    def get_user_alerts(self, user_id: str) -> List[Dict]:
        """Get all alerts for a user"""
        return [
            alert
            for alert_id, alert in self.active_alerts.items()
            if alert["user_id"] == user_id and alert["is_active"]
        ]

    def deactivate_alert(self, alert_id: str) -> bool:
        """Deactivate an alert"""
        if alert_id in self.active_alerts:
            self.active_alerts[alert_id]["is_active"] = False
            return True
        return False

    def get_alert_history(self, user_id: str = None) -> List[Dict]:
        """Get alert history, optionally filtered by user"""
        if user_id:
            return [h for h in self.alert_history if h.get("user_id") == user_id]
        return self.alert_history
