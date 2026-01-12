# projects/04_agentic_alpha/src/multi_agent_rag/specialized_rag_agents.py
"""
Specialized RAG agents for different types of financial information retrieval
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
import json
import hashlib
from pydantic import BaseModel, Field, validator
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings


class DocumentType(str, Enum):
    """Types of financial documents"""

    EARNINGS_REPORT = "earnings_report"
    SEC_FILING = "sec_filing"
    NEWS_ARTICLE = "news_article"
    RESEARCH_REPORT = "research_report"
    REGULATORY_DOC = "regulatory_document"
    COMPANY_PROFILE = "company_profile"
    MARKET_DATA = "market_data"
    TRANSCRIPT = "transcript"


class DocumentSource(str, Enum):
    """Document sources"""

    SEC_EDGAR = "sec_edgar"
    BLOOMBERG = "bloomberg"
    REUTERS = "reuters"
    FINANCIAL_TIMES = "financial_times"
    WALL_STREET_JOURNAL = "wsj"
    COMPANY_WEBSITE = "company_website"
    REGULATORY_BODY = "regulatory_body"
    THIRD_PARTY_RESEARCH = "third_party_research"


class FinancialDocument(BaseModel):
    """Financial document model"""

    document_id: str
    content: str
    document_type: DocumentType
    source: DocumentSource
    company_symbol: Optional[str] = None
    publication_date: Optional[datetime] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = None
    importance_score: float = Field(default=0.5, ge=0.0, le=1.0)
    processed_at: datetime = Field(default_factory=datetime.now)


class QueryResult(BaseModel):
    """Query result from RAG agent"""

    query: str
    documents: List[FinancialDocument]
    relevance_scores: List[float]
    agent_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    processing_time: timedelta
    timestamp: datetime = Field(default_factory=datetime.now)


class BaseRAGAgent:
    """Base class for specialized RAG agents"""

    def __init__(self, agent_type: str, config: Dict[str, Any]):
        self.agent_type = agent_type
        self.config = config

        # Embedding model
        self.embedding_model = SentenceTransformer(
            config.get("embedding_model", "all-MiniLM-L6-v2")
        )

        # ChromaDB client
        chroma_path = config.get("chroma_path", "./chroma_db")
        self.client = chromadb.PersistentClient(
            path=chroma_path, settings=Settings(anonymized_telemetry=False)
        )

        # Document collection for this agent
        self.collection_name = f"{agent_type}_documents"
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name, metadata={"agent_type": agent_type}
        )

        # Query cache
        self.query_cache: Dict[str, Tuple[datetime, QueryResult]] = {}
        self.cache_ttl = timedelta(minutes=config.get("cache_ttl_minutes", 30))

        # Performance metrics
        self.metrics = {
            "queries_processed": 0,
            "cache_hits": 0,
            "avg_processing_time": timedelta(0),
            "documents_retrieved": 0,
            "embedding_generated": 0,
        }

    async def query(
        self, query_text: str, filters: Dict[str, Any] = None, top_k: int = 5
    ) -> QueryResult:
        """
        Query the RAG system
        """
        start_time = datetime.now()

        # Check cache
        cache_key = self._generate_cache_key(query_text, filters, top_k)
        if cache_key in self.query_cache:
            cached_time, cached_result = self.query_cache[cache_key]
            if datetime.now() - cached_time < self.cache_ttl:
                self.metrics["cache_hits"] += 1
                cached_result.timestamp = datetime.now()
                return cached_result

        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode(query_text).tolist()

            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filters,
                include=["documents", "metadatas", "distances"],
            )

            # Process results
            documents = []
            relevance_scores = []

            for i in range(len(results["ids"][0])):
                doc_id = results["ids"][0][i]
                content = results["documents"][0][i]
                metadata = results["metadatas"][0][i]
                distance = results["distances"][0][i]

                # Convert distance to relevance score
                relevance = 1.0 / (1.0 + distance)

                # Create document object
                document = FinancialDocument(
                    document_id=doc_id,
                    content=content,
                    document_type=DocumentType(
                        metadata.get("document_type", "unknown")
                    ),
                    source=DocumentSource(metadata.get("source", "unknown")),
                    company_symbol=metadata.get("company_symbol"),
                    publication_date=(
                        datetime.fromisoformat(metadata.get("publication_date"))
                        if metadata.get("publication_date")
                        else None
                    ),
                    metadata=metadata,
                    importance_score=metadata.get("importance_score", 0.5),
                )

                documents.append(document)
                relevance_scores.append(relevance)

            processing_time = datetime.now() - start_time

            # Calculate confidence
            confidence = self._calculate_confidence(relevance_scores, len(documents))

            result = QueryResult(
                query=query_text,
                documents=documents,
                relevance_scores=relevance_scores,
                agent_type=self.agent_type,
                confidence=confidence,
                processing_time=processing_time,
            )

            # Update cache
            self.query_cache[cache_key] = (datetime.now(), result)

            # Update metrics
            self._update_metrics(processing_time, len(documents))

            return result

        except Exception as e:
            processing_time = datetime.now() - start_time

            return QueryResult(
                query=query_text,
                documents=[],
                relevance_scores=[],
                agent_type=self.agent_type,
                confidence=0.0,
                processing_time=processing_time,
            )

    async def add_documents(self, documents: List[Dict[str, Any]]):
        """Add documents to the agent's collection"""
        try:
            ids = []
            embeddings = []
            metadatas = []
            contents = []

            for doc in documents:
                # Generate embedding
                embedding = self.embedding_model.encode(doc["content"]).tolist()

                # Generate ID
                doc_id = hashlib.md5(doc["content"].encode()).hexdigest()[:16]

                ids.append(doc_id)
                embeddings.append(embedding)
                metadatas.append(doc.get("metadata", {}))
                contents.append(doc["content"])

                self.metrics["embedding_generated"] += 1

            # Add to collection
            self.collection.add(
                ids=ids, embeddings=embeddings, metadatas=metadatas, documents=contents
            )

            self.metrics["documents_retrieved"] += len(documents)

        except Exception as e:
            raise RuntimeError(f"Failed to add documents: {str(e)}")

    def _generate_cache_key(
        self, query: str, filters: Dict[str, Any], top_k: int
    ) -> str:
        """Generate cache key for query"""
        key_data = {
            "query": query,
            "filters": json.dumps(filters, sort_keys=True) if filters else "",
            "top_k": top_k,
            "agent_type": self.agent_type,
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_str.encode()).hexdigest()

    def _calculate_confidence(
        self, relevance_scores: List[float], num_documents: int
    ) -> float:
        """Calculate confidence score for query results"""
        if not relevance_scores:
            return 0.0

        # Average relevance
        avg_relevance = np.mean(relevance_scores)

        # Coverage factor (how many documents were found relative to requested)
        coverage = min(num_documents / 5, 1.0)  # Assuming top_k=5

        # Consistency factor (variance in relevance scores)
        if len(relevance_scores) > 1:
            variance = np.var(relevance_scores)
            consistency = 1.0 / (1.0 + variance)
        else:
            consistency = 1.0

        # Combined confidence
        confidence = (avg_relevance * 0.4) + (coverage * 0.3) + (consistency * 0.3)

        return float(confidence)

    def _update_metrics(self, processing_time: timedelta, documents_found: int):
        """Update performance metrics"""
        self.metrics["queries_processed"] += 1
        self.metrics["documents_retrieved"] += documents_found

        # Update average processing time
        current_avg = self.metrics["avg_processing_time"]
        total_queries = self.metrics["queries_processed"]
        self.metrics["avg_processing_time"] = (
            current_avg * (total_queries - 1) + processing_time
        ) / total_queries

    def get_agent_metrics(self) -> Dict[str, Any]:
        """Get agent performance metrics"""
        return {
            **self.metrics,
            "avg_processing_time_seconds": self.metrics[
                "avg_processing_time"
            ].total_seconds(),
            "collection_size": self.collection.count(),
            "cache_size": len(self.query_cache),
            "agent_type": self.agent_type,
        }


class MarketResearchAgent(BaseRAGAgent):
    """Specialized agent for market research and analysis"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__("market_research", config)

        # Market-specific filters
        self.market_filters = {
            "sectors": config.get("sectors", ["technology", "finance", "healthcare"]),
            "regions": config.get("regions", ["US", "EU", "APAC"]),
            "time_period": config.get(
                "time_period", "recent"
            ),  # recent, historical, all
        }

    async def research_market_trends(
        self, sector: str = None, time_frame: str = "1y"
    ) -> QueryResult:
        """Research market trends for a specific sector"""
        query = f"Market trends and analysis for {sector or 'overall market'} over {time_frame}"

        filters = {}
        if sector:
            filters["sector"] = sector

        if self.market_filters["time_period"] == "recent":
            # Filter for recent documents (last 90 days)
            cutoff_date = (datetime.now() - timedelta(days=90)).isoformat()
            filters["publication_date"] = {"$gte": cutoff_date}

        return await self.query(query, filters)

    async def analyze_market_volatility(self, symbols: List[str] = None) -> QueryResult:
        """Analyze market volatility for specific symbols"""
        if symbols:
            symbols_str = ", ".join(symbols)
            query = f"Market volatility analysis for {symbols_str}"
            filters = {"symbol": {"$in": symbols}}
        else:
            query = "Overall market volatility and risk analysis"
            filters = None

        return await self.query(query, filters)

    async def get_economic_indicators(self, country: str = "US") -> QueryResult:
        """Get economic indicators for a country"""
        query = f"Economic indicators and analysis for {country}"
        filters = {
            "country": country,
            "document_type": {"$in": ["market_data", "research_report"]},
        }

        return await self.query(query, filters)


class CompanyAnalysisAgent(BaseRAGAgent):
    """Specialized agent for company-specific analysis"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__("company_analysis", config)

        # Company analysis settings
        self.analysis_types = config.get(
            "analysis_types",
            [
                "financial_statements",
                "earnings_calls",
                "management_discussion",
                "competitive_position",
            ],
        )

    async def analyze_company_financials(
        self, symbol: str, period: str = "annual"
    ) -> QueryResult:
        """Analyze company financial statements"""
        query = f"{symbol} {period} financial statements and analysis"

        filters = {
            "company_symbol": symbol,
            "document_type": {"$in": ["earnings_report", "sec_filing"]},
            "period": period,
        }

        return await self.query(query, filters)

    async def research_company_news(
        self, symbol: str, days_back: int = 30
    ) -> QueryResult:
        """Research recent news for a company"""
        query = f"Recent news and developments for {symbol}"

        cutoff_date = (datetime.now() - timedelta(days=days_back)).isoformat()
        filters = {
            "company_symbol": symbol,
            "document_type": "news_article",
            "publication_date": {"$gte": cutoff_date},
        }

        return await self.query(query, filters)

    async def get_competitor_analysis(
        self, symbol: str, competitors: List[str] = None
    ) -> QueryResult:
        """Get competitor analysis for a company"""
        if competitors:
            competitors_str = ", ".join(competitors)
            query = f"Competitive analysis: {symbol} vs {competitors_str}"
            filters = {
                "$or": [
                    {"company_symbol": symbol},
                    {"company_symbol": {"$in": competitors}},
                ]
            }
        else:
            query = f"Competitive landscape analysis for {symbol}"
            filters = {"company_symbol": symbol}

        return await self.query(query, filters)

    async def analyze_company_risk(self, symbol: str) -> QueryResult:
        """Analyze risk factors for a company"""
        query = f"Risk factors and risk assessment for {symbol}"

        filters = {
            "company_symbol": symbol,
            "$or": [
                {"document_type": "sec_filing"},
                {"document_type": "research_report"},
                {"metadata.category": "risk_analysis"},
            ],
        }

        return await self.query(query, filters)


class RegulatoryResearchAgent(BaseRAGAgent):
    """Specialized agent for regulatory research"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__("regulatory_research", config)

        # Regulatory settings
        self.regulatory_bodies = config.get(
            "regulatory_bodies", ["SEC", "FINRA", "CFTC", "FCA", "ESMA"]
        )
        self.compliance_topics = config.get(
            "compliance_topics", ["AML", "KYC", "MiFID", "GDPR", "SOX"]
        )

    async def research_regulatory_changes(
        self, regulator: str = None, topic: str = None
    ) -> QueryResult:
        """Research recent regulatory changes"""
        if regulator and topic:
            query = f"Recent regulatory changes from {regulator} regarding {topic}"
            filters = {
                "regulator": regulator,
                "topic": topic,
                "document_type": "regulatory_document",
            }
        elif regulator:
            query = f"Recent regulatory updates from {regulator}"
            filters = {"regulator": regulator, "document_type": "regulatory_document"}
        elif topic:
            query = f"Regulatory developments regarding {topic}"
            filters = {"topic": topic, "document_type": "regulatory_document"}
        else:
            query = "Recent regulatory changes and developments"
            filters = {"document_type": "regulatory_document"}

        # Filter for recent documents
        cutoff_date = (datetime.now() - timedelta(days=180)).isoformat()
        if "filters" in locals():
            filters["publication_date"] = {"$gte": cutoff_date}
        else:
            filters = {"publication_date": {"$gte": cutoff_date}}

        return await self.query(query, filters)

    async def get_compliance_guidelines(self, regulation: str) -> QueryResult:
        """Get compliance guidelines for a specific regulation"""
        query = f"Compliance guidelines and requirements for {regulation}"

        filters = {
            "regulation": regulation,
            "document_type": {"$in": ["regulatory_document", "research_report"]},
            "metadata.category": "compliance_guidance",
        }

        return await self.query(query, filters)

    async def analyze_regulatory_impact(
        self, symbol: str = None, regulation: str = None
    ) -> QueryResult:
        """Analyze regulatory impact on companies or sectors"""
        if symbol and regulation:
            query = f"Impact of {regulation} on {symbol}"
            filters = {"company_symbol": symbol, "regulation": regulation}
        elif symbol:
            query = f"Regulatory impact analysis for {symbol}"
            filters = {"company_symbol": symbol}
        elif regulation:
            query = f"Sector-wide impact of {regulation}"
            filters = {"regulation": regulation}
        else:
            query = "Regulatory impact analysis on financial markets"
            filters = {"metadata.category": "impact_analysis"}

        return await self.query(query, filters)


class NewsAnalysisAgent(BaseRAGAgent):
    """Specialized agent for news analysis"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__("news_analysis", config)

        # News sources configuration
        self.trusted_sources = config.get(
            "trusted_sources", ["reuters", "bloomberg", "financial_times", "wsj"]
        )
        self.sentiment_analysis = config.get("sentiment_analysis", True)

    async def analyze_news_sentiment(
        self, symbol: str = None, time_frame: str = "7d"
    ) -> QueryResult:
        """Analyze news sentiment for a symbol"""
        if symbol:
            query = f"News sentiment analysis for {symbol} over {time_frame}"
            filters = {"company_symbol": symbol, "document_type": "news_article"}
        else:
            query = f"Overall market news sentiment over {time_frame}"
            filters = {"document_type": "news_article"}

        # Time filter
        days = int(time_frame[:-1])
        cutoff_date = (datetime.now() - timedelta(days=days)).isoformat()
        filters["publication_date"] = {"$gte": cutoff_date}

        # Source filter
        filters["source"] = {"$in": self.trusted_sources}

        return await self.query(query, filters)

    async def track_breaking_news(
        self, topics: List[str] = None, hours_back: int = 24
    ) -> QueryResult:
        """Track breaking news on specific topics"""
        if topics:
            topics_str = ", ".join(topics)
            query = f"Breaking news about {topics_str}"
            filters = {
                "topics": {"$in": topics},
                "document_type": "news_article",
                "metadata.breaking": True,
            }
        else:
            query = "Breaking financial news"
            filters = {"document_type": "news_article", "metadata.breaking": True}

        # Time filter for breaking news
        cutoff_time = (datetime.now() - timedelta(hours=hours_back)).isoformat()
        filters["publication_date"] = {"$gte": cutoff_time}

        return await self.query(query, filters)

    async def research_industry_news(
        self, industry: str, days_back: int = 30
    ) -> QueryResult:
        """Research news for a specific industry"""
        query = f"News and developments in the {industry} industry"

        cutoff_date = (datetime.now() - timedelta(days=days_back)).isoformat()
        filters = {
            "industry": industry,
            "document_type": "news_article",
            "publication_date": {"$gte": cutoff_date},
            "source": {"$in": self.trusted_sources},
        }

        return await self.query(query, filters)

    async def get_news_summary(self, date: datetime = None) -> QueryResult:
        """Get news summary for a specific date"""
        target_date = date or datetime.now()
        date_str = target_date.strftime("%Y-%m-%d")

        query = f"Financial news summary for {date_str}"

        start_of_day = target_date.replace(hour=0, minute=0, second=0, microsecond=0)
        end_of_day = start_of_day + timedelta(days=1)

        filters = {
            "document_type": "news_article",
            "publication_date": {
                "$gte": start_of_day.isoformat(),
                "$lt": end_of_day.isoformat(),
            },
            "source": {"$in": self.trusted_sources},
            "metadata.summary_eligible": True,
        }

        return await self.query(query, filters)
