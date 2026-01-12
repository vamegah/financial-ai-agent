# projects/04_agentic_alpha/src/multi_agent_rag/document_collections.py
"""
Document collections for financial research and analysis
Specialized collections for different types of financial documents
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import json
import hashlib
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
import pandas as pd
import numpy as np
from pydantic import BaseModel, Field, validator
import aiofiles
import asyncio
import os


class DocumentType(str, Enum):
    """Types of financial documents"""

    EARNINGS_REPORT = "earnings_report"
    SEC_FILING = "sec_filing"
    NEWS_ARTICLE = "news_article"
    RESEARCH_REPORT = "research_report"
    CONFERENCE_TRANSCRIPT = "conference_transcript"
    PRESS_RELEASE = "press_release"
    REGULATORY_DOCUMENT = "regulatory_document"
    COMPANY_PRESENTATION = "company_presentation"
    ECONOMIC_INDICATOR = "economic_indicator"
    MARKET_COMMENTARY = "market_commentary"


class DocumentSource(str, Enum):
    """Sources of financial documents"""

    SEC_EDGAR = "sec_edgar"
    BLOOMBERG = "bloomberg"
    REUTERS = "reuters"
    FINANCIAL_TIMES = "financial_times"
    WALL_STREET_JOURNAL = "wall_street_journal"
    COMPANY_WEBSITE = "company_website"
    INVESTOR_RELATIONS = "investor_relations"
    FEDERAL_RESERVE = "federal_reserve"
    IMF = "imf"
    WORLD_BANK = "world_bank"


class DocumentMetadata(BaseModel):
    """Metadata for financial documents"""

    document_id: str
    document_type: DocumentType
    source: DocumentSource
    symbol: Optional[str] = None
    company_name: Optional[str] = None
    publication_date: datetime
    filing_date: Optional[datetime] = None
    period_end_date: Optional[datetime] = None
    language: str = "en"
    currency: Optional[str] = None
    page_count: Optional[int] = None
    word_count: Optional[int] = None
    topics: List[str] = Field(default_factory=list)
    entities: Dict[str, List[str]] = Field(default_factory=dict)
    sentiment_score: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    relevance_score: float = Field(default=0.5, ge=0.0, le=1.0)
    access_level: str = Field(
        default="public", regex="^(public|restricted|confidential)$"
    )
    processed_at: datetime = Field(default_factory=datetime.now)

    class Config:
        arbitrary_types_allowed = True


class FinancialDocument(BaseModel):
    """Financial document with content and metadata"""

    content: str
    metadata: DocumentMetadata
    chunks: List[Dict[str, Any]] = Field(default_factory=list)
    summary: Optional[str] = None
    key_points: List[str] = Field(default_factory=list)
    financial_metrics: Dict[str, Any] = Field(default_factory=dict)

    @validator("content")
    def validate_content_length(cls, v):
        if len(v.strip()) == 0:
            raise ValueError("Document content cannot be empty")
        return v

    def to_dict(self) -> Dict[str, Any]:
        """Convert document to dictionary"""
        return {
            "content": self.content,
            "metadata": self.metadata.dict(),
            "summary": self.summary,
            "key_points": self.key_points,
            "financial_metrics": self.financial_metrics,
        }

    def generate_chunks(
        self, chunk_size: int = 1000, overlap: int = 200
    ) -> List[Dict[str, Any]]:
        """Split document into overlapping chunks"""
        text = self.content
        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]

            # Find a good breaking point (sentence boundary)
            if end < len(text):
                # Try to break at sentence boundary
                sentence_endings = [". ", "! ", "? ", "\n\n", "\n"]
                for ending in sentence_endings:
                    pos = chunk.rfind(ending)
                    if pos > chunk_size * 0.7:  # Don't break too early
                        chunk = chunk[: pos + len(ending)]
                        end = start + len(chunk)
                        break

            chunk_metadata = {
                "chunk_id": f"{self.metadata.document_id}_chunk_{len(chunks)}",
                "document_id": self.metadata.document_id,
                "chunk_index": len(chunks),
                "start_pos": start,
                "end_pos": end,
                "symbol": self.metadata.symbol,
                "document_type": self.metadata.document_type.value,
                "publication_date": self.metadata.publication_date.isoformat(),
            }

            chunks.append({"text": chunk.strip(), "metadata": chunk_metadata})

            start = end - overlap  # Overlap for context

        self.chunks = chunks
        return chunks


class DocumentCollection:
    """Collection of financial documents with vector storage"""

    def __init__(
        self,
        collection_name: str,
        chroma_path: str = "./chroma_db",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.collection_name = collection_name
        self.chroma_path = chroma_path

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=chroma_path, settings=Settings(anonymized_telemetry=False)
        )

        # Initialize embedding function
        self.embedding_function = (
            embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=embedding_model
            )
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"description": f"Financial documents: {collection_name}"},
        )

        # Statistics
        self.stats = {
            "total_documents": 0,
            "total_chunks": 0,
            "last_updated": None,
            "document_types": {},
            "sources": {},
        }

        # Load existing stats
        self._load_stats()

    async def add_document(self, document: FinancialDocument) -> str:
        """Add a document to the collection"""

        # Generate chunks if not already done
        if not document.chunks:
            document.generate_chunks()

        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []

        for chunk in document.chunks:
            chunk_id = chunk["metadata"]["chunk_id"]
            ids.append(chunk_id)
            documents.append(chunk["text"])
            metadatas.append(
                {
                    **chunk["metadata"],
                    "document_type": document.metadata.document_type.value,
                    "source": document.metadata.source.value,
                    "symbol": document.metadata.symbol,
                    "publication_date": document.metadata.publication_date.isoformat(),
                    "sentiment_score": document.metadata.sentiment_score,
                    "topics": json.dumps(document.metadata.topics),
                    "summary": document.summary or "",
                }
            )

        # Add to collection
        self.collection.add(ids=ids, documents=documents, metadatas=metadatas)

        # Update statistics
        self.stats["total_documents"] += 1
        self.stats["total_chunks"] += len(document.chunks)

        doc_type = document.metadata.document_type.value
        self.stats["document_types"][doc_type] = (
            self.stats["document_types"].get(doc_type, 0) + 1
        )

        source = document.metadata.source.value
        self.stats["sources"][source] = self.stats["sources"].get(source, 0) + 1

        self.stats["last_updated"] = datetime.now().isoformat()

        # Save stats
        self._save_stats()

        return document.metadata.document_id

    async def add_documents_batch(
        self, documents: List[FinancialDocument]
    ) -> List[str]:
        """Add multiple documents in batch"""
        added_ids = []

        for document in documents:
            doc_id = await self.add_document(document)
            added_ids.append(doc_id)

        return added_ids

    async def search(
        self, query: str, filters: Optional[Dict[str, Any]] = None, n_results: int = 10
    ) -> List[Dict[str, Any]]:
        """Search documents by query"""

        # Prepare where clause
        where = {}
        if filters:
            for key, value in filters.items():
                if value is not None:
                    where[key] = value

        # Search in ChromaDB
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        # Process results
        processed_results = []
        if results["ids"] and len(results["ids"][0]) > 0:
            for i in range(len(results["ids"][0])):
                chunk_id = results["ids"][0][i]
                text = results["documents"][0][i]
                metadata = results["metadatas"][0][i]
                distance = results["distances"][0][i]

                # Convert distance to similarity score
                similarity = 1.0 / (1.0 + distance)

                processed_results.append(
                    {
                        "chunk_id": chunk_id,
                        "text": text,
                        "metadata": metadata,
                        "similarity_score": similarity,
                        "distance": distance,
                    }
                )

        return processed_results

    async def search_by_date_range(
        self,
        start_date: datetime,
        end_date: datetime,
        symbol: Optional[str] = None,
        document_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search documents by date range"""

        # Build where clause
        where = {
            "$and": [
                {"publication_date": {"$gte": start_date.isoformat()}},
                {"publication_date": {"$lte": end_date.isoformat()}},
            ]
        }

        if symbol:
            where["symbol"] = symbol

        if document_type:
            where["document_type"] = document_type

        # Get all documents in date range
        results = self.collection.get(where=where, include=["metadatas", "documents"])

        # Group by document
        documents_by_id = {}
        for i in range(len(results["ids"])):
            metadata = results["metadatas"][i]
            document_id = metadata.get("document_id")

            if document_id not in documents_by_id:
                documents_by_id[document_id] = {
                    "document_id": document_id,
                    "chunks": [],
                    "metadata": metadata,
                }

            documents_by_id[document_id]["chunks"].append(
                {"text": results["documents"][i], "chunk_metadata": metadata}
            )

        # Convert to list
        documents = list(documents_by_id.values())

        # Sort by publication date
        documents.sort(
            key=lambda x: x["metadata"].get("publication_date", ""), reverse=True
        )

        return documents

    async def search_by_symbol(
        self, symbol: str, document_type: Optional[str] = None, limit: int = 20
    ) -> List[Dict[str, Any]]:
        """Search documents by symbol"""

        where = {"symbol": symbol}
        if document_type:
            where["document_type"] = document_type

        results = self.collection.get(
            where=where, limit=limit, include=["metadatas", "documents"]
        )

        # Group by document type
        documents_by_type = {}
        for i in range(len(results["ids"])):
            metadata = results["metadatas"][i]
            doc_type = metadata.get("document_type", "unknown")

            if doc_type not in documents_by_type:
                documents_by_type[doc_type] = []

            documents_by_type[doc_type].append(
                {"text": results["documents"][i], "metadata": metadata}
            )

        return documents_by_type

    async def semantic_search(
        self,
        query: str,
        filters: Optional[Dict[str, Any]] = None,
        n_results: int = 10,
        similarity_threshold: float = 0.7,
    ) -> Dict[str, Any]:
        """Perform semantic search with filtering"""

        search_results = await self.search(
            query, filters, n_results * 2
        )  # Get extra for filtering

        # Apply similarity threshold
        filtered_results = [
            r for r in search_results if r["similarity_score"] >= similarity_threshold
        ][:n_results]

        # Group by document
        documents_by_id = {}
        for result in filtered_results:
            document_id = result["metadata"].get("document_id")

            if document_id not in documents_by_id:
                documents_by_id[document_id] = {
                    "document_id": document_id,
                    "chunks": [],
                    "metadata": result["metadata"],
                    "max_similarity": result["similarity_score"],
                    "avg_similarity": result["similarity_score"],
                }
            else:
                doc = documents_by_id[document_id]
                doc["chunks"].append(result)
                doc["max_similarity"] = max(
                    doc["max_similarity"], result["similarity_score"]
                )
                # Update average
                total_chunks = len(doc["chunks"])
                doc["avg_similarity"] = (
                    doc["avg_similarity"] * (total_chunks - 1)
                    + result["similarity_score"]
                ) / total_chunks

        # Sort documents by max similarity
        sorted_documents = sorted(
            documents_by_id.values(), key=lambda x: x["max_similarity"], reverse=True
        )

        return {
            "query": query,
            "total_results": len(filtered_results),
            "documents": sorted_documents,
            "filters_applied": filters,
            "similarity_threshold": similarity_threshold,
        }

    async def delete_document(self, document_id: str) -> bool:
        """Delete a document and all its chunks"""

        # Find all chunks for this document
        chunks = self.collection.get(where={"document_id": document_id})

        if chunks["ids"]:
            # Delete all chunks
            self.collection.delete(ids=chunks["ids"])

            # Update statistics
            self.stats["total_documents"] = max(0, self.stats["total_documents"] - 1)
            self.stats["total_chunks"] = max(
                0, self.stats["total_chunks"] - len(chunks["ids"])
            )

            # Update document type count
            if chunks["metadatas"]:
                doc_type = chunks["metadatas"][0].get("document_type")
                if doc_type in self.stats["document_types"]:
                    self.stats["document_types"][doc_type] = max(
                        0, self.stats["document_types"][doc_type] - 1
                    )

            self._save_stats()
            return True

        return False

    async def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""

        # Get count from ChromaDB
        count = self.collection.count()

        stats = {
            **self.stats,
            "chroma_count": count,
            "collection_name": self.collection_name,
            "embedding_model": self.embedding_function.model_name,
            "updated_at": self.stats.get("last_updated"),
        }

        return stats

    async def export_collection(self, export_path: str) -> bool:
        """Export collection to file"""
        try:
            # Get all documents
            all_docs = self.collection.get(include=["documents", "metadatas"])

            # Create export data
            export_data = {
                "collection_name": self.collection_name,
                "export_date": datetime.now().isoformat(),
                "total_documents": self.stats["total_documents"],
                "total_chunks": len(all_docs["ids"]),
                "documents": [],
            }

            # Group by document
            documents_by_id = {}
            for i in range(len(all_docs["ids"])):
                metadata = all_docs["metadatas"][i]
                document_id = metadata.get("document_id")

                if document_id not in documents_by_id:
                    documents_by_id[document_id] = {
                        "document_id": document_id,
                        "chunks": [],
                        "metadata": metadata,
                    }

                documents_by_id[document_id]["chunks"].append(
                    {"text": all_docs["documents"][i], "chunk_metadata": metadata}
                )

            # Convert to list
            export_data["documents"] = list(documents_by_id.values())

            # Save to file
            async with aiofiles.open(export_path, "w") as f:
                await f.write(json.dumps(export_data, indent=2, default=str))

            return True

        except Exception as e:
            print(f"Export failed: {e}")
            return False

    def _save_stats(self):
        """Save statistics to file"""
        stats_path = os.path.join(
            self.chroma_path, f"{self.collection_name}_stats.json"
        )
        try:
            with open(stats_path, "w") as f:
                json.dump(self.stats, f, indent=2, default=str)
        except Exception as e:
            print(f"Failed to save stats: {e}")

    def _load_stats(self):
        """Load statistics from file"""
        stats_path = os.path.join(
            self.chroma_path, f"{self.collection_name}_stats.json"
        )
        if os.path.exists(stats_path):
            try:
                with open(stats_path, "r") as f:
                    self.stats = json.load(f)
            except Exception as e:
                print(f"Failed to load stats: {e}")


class DocumentCollectionManager:
    """Manager for multiple document collections"""

    def __init__(self, chroma_path: str = "./chroma_db"):
        self.chroma_path = chroma_path
        self.collections: Dict[str, DocumentCollection] = {}
        self.collection_configs = self._load_collection_configs()

        # Initialize default collections
        self._initialize_default_collections()

    def _initialize_default_collections(self):
        """Initialize default financial document collections"""
        default_collections = [
            {
                "name": "earnings_reports",
                "description": "Company earnings reports and financial statements",
                "document_types": [DocumentType.EARNINGS_REPORT],
                "sources": [DocumentSource.SEC_EDGAR, DocumentSource.COMPANY_WEBSITE],
            },
            {
                "name": "sec_filings",
                "description": "SEC filings including 10-K, 10-Q, 8-K",
                "document_types": [DocumentType.SEC_FILING],
                "sources": [DocumentSource.SEC_EDGAR],
            },
            {
                "name": "financial_news",
                "description": "Financial news articles and market commentary",
                "document_types": [
                    DocumentType.NEWS_ARTICLE,
                    DocumentType.MARKET_COMMENTARY,
                ],
                "sources": [
                    DocumentSource.BLOOMBERG,
                    DocumentSource.REUTERS,
                    DocumentSource.FINANCIAL_TIMES,
                    DocumentSource.WALL_STREET_JOURNAL,
                ],
            },
            {
                "name": "research_reports",
                "description": "Analyst research reports and investment recommendations",
                "document_types": [DocumentType.RESEARCH_REPORT],
                "sources": [DocumentSource.BLOOMBERG, DocumentSource.REUTERS],
            },
            {
                "name": "company_presentations",
                "description": "Company investor presentations and conference materials",
                "document_types": [
                    DocumentType.COMPANY_PRESENTATION,
                    DocumentType.CONFERENCE_TRANSCRIPT,
                ],
                "sources": [
                    DocumentSource.INVESTOR_RELATIONS,
                    DocumentSource.COMPANY_WEBSITE,
                ],
            },
            {
                "name": "regulatory_documents",
                "description": "Regulatory documents and economic indicators",
                "document_types": [
                    DocumentType.REGULATORY_DOCUMENT,
                    DocumentType.ECONOMIC_INDICATOR,
                ],
                "sources": [
                    DocumentSource.FEDERAL_RESERVE,
                    DocumentSource.IMF,
                    DocumentSource.WORLD_BANK,
                ],
            },
        ]

        for config in default_collections:
            if config["name"] not in self.collections:
                self.create_collection(config["name"], config["description"])

    def create_collection(self, name: str, description: str) -> DocumentCollection:
        """Create a new document collection"""
        if name in self.collections:
            raise ValueError(f"Collection {name} already exists")

        collection = DocumentCollection(name, self.chroma_path)
        self.collections[name] = collection

        # Update config
        self.collection_configs[name] = {
            "description": description,
            "created_at": datetime.now().isoformat(),
            "document_count": 0,
        }

        self._save_collection_configs()

        return collection

    def get_collection(self, name: str) -> Optional[DocumentCollection]:
        """Get a document collection by name"""
        return self.collections.get(name)

    async def search_across_collections(
        self,
        query: str,
        collection_names: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        n_results_per_collection: int = 5,
    ) -> Dict[str, Any]:
        """Search across multiple collections"""

        if collection_names is None:
            collection_names = list(self.collections.keys())

        search_tasks = []
        for collection_name in collection_names:
            collection = self.collections.get(collection_name)
            if collection:
                task = collection.semantic_search(
                    query, filters, n_results_per_collection
                )
                search_tasks.append((collection_name, task))

        # Execute searches in parallel
        results = {}
        for collection_name, task in search_tasks:
            try:
                result = await task
                results[collection_name] = result
            except Exception as e:
                results[collection_name] = {"error": str(e), "documents": []}

        # Combine and rank results
        all_documents = []
        for collection_name, result in results.items():
            if "documents" in result:
                for doc in result["documents"]:
                    doc["collection"] = collection_name
                    all_documents.append(doc)

        # Sort by similarity score
        all_documents.sort(key=lambda x: x.get("max_similarity", 0), reverse=True)

        return {
            "query": query,
            "collections_searched": collection_names,
            "total_documents_found": len(all_documents),
            "results_by_collection": results,
            "combined_results": all_documents[
                : n_results_per_collection * len(collection_names)
            ],
        }

    async def get_cross_collection_stats(self) -> Dict[str, Any]:
        """Get statistics across all collections"""
        stats = {}
        total_documents = 0
        total_chunks = 0

        for name, collection in self.collections.items():
            try:
                collection_stats = await collection.get_collection_stats()
                stats[name] = collection_stats
                total_documents += collection_stats.get("total_documents", 0)
                total_chunks += collection_stats.get("total_chunks", 0)
            except Exception as e:
                stats[name] = {"error": str(e)}

        overall_stats = {
            "total_collections": len(self.collections),
            "total_documents": total_documents,
            "total_chunks": total_chunks,
            "collections": list(self.collections.keys()),
            "collection_stats": stats,
            "timestamp": datetime.now().isoformat(),
        }

        return overall_stats

    def _load_collection_configs(self) -> Dict[str, Any]:
        """Load collection configurations"""
        config_path = os.path.join(self.chroma_path, "collection_configs.json")
        if os.path.exists(config_path):
            try:
                with open(config_path, "r") as f:
                    return json.load(f)
            except Exception as e:
                print(f"Failed to load collection configs: {e}")

        return {}

    def _save_collection_configs(self):
        """Save collection configurations"""
        config_path = os.path.join(self.chroma_path, "collection_configs.json")
        try:
            with open(config_path, "w") as f:
                json.dump(self.collection_configs, f, indent=2, default=str)
        except Exception as e:
            print(f"Failed to save collection configs: {e}")
