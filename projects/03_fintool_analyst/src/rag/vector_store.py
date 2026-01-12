# src/rag/vector_store.py
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from datetime import datetime
import hashlib
import json
from dataclasses import dataclass, field
import asyncio

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from src.utils.data_processors import TextProcessor


@dataclass
class VectorDocument:
    """Document for vector storage"""

    id: str
    content: str
    metadata: Dict[str, Any]
    embedding: Optional[np.ndarray] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


class FinancialVectorStore:
    """Vector store specialized for financial documents"""

    def __init__(
        self,
        persist_directory: str = "./data/vector_databases/financial",
        embedding_model: str = "all-MiniLM-L6-v2",
        collection_name: str = "financial_documents",
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        # Initialize embedding model
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()

        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=persist_directory, settings=Settings(anonymized_telemetry=False)
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # Cosine similarity for text
        )

        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )

        # Initialize text processor
        self.text_processor = TextProcessor()

    async def add_document(
        self, content: str, metadata: Dict[str, Any], chunk_size: int = 1000
    ) -> List[str]:
        """Add document to vector store with chunking"""

        # Process and clean text
        processed_content = self.text_processor.clean_financial_text(content)

        # Split into chunks
        chunks = self.text_splitter.split_text(processed_content)

        # Generate embeddings for each chunk
        embeddings = self.embedding_model.encode(chunks, show_progress_bar=False)

        # Generate unique IDs for chunks
        doc_ids = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            # Create unique ID based on content hash and chunk index
            chunk_hash = hashlib.sha256(chunk.encode()).hexdigest()[:16]
            doc_id = f"doc_{chunk_hash}_{i}"
            doc_ids.append(doc_id)

            # Prepare metadata for chunk
            chunk_metadata = {
                **metadata,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "content_hash": chunk_hash,
                "processed_at": datetime.now().isoformat(),
                "chunk_size": len(chunk),
            }

            # Add to collection
            self.collection.add(
                embeddings=[embedding.tolist()],
                documents=[chunk],
                metadatas=[chunk_metadata],
                ids=[doc_id],
            )

        return doc_ids

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict] = None,
        score_threshold: float = 0.7,
    ) -> List[Dict[str, Any]]:
        """Search for similar documents"""

        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])[0]

        # Perform search
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=filter_metadata,
            include=["documents", "metadatas", "distances"],
        )

        # Process results
        formatted_results = []
        if results["documents"]:
            for i, (doc, metadata, distance) in enumerate(
                zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0],
                )
            ):
                # Convert distance to similarity score (cosine distance to similarity)
                similarity_score = 1 - distance

                if similarity_score >= score_threshold:
                    formatted_results.append(
                        {
                            "document": doc,
                            "metadata": metadata,
                            "similarity_score": similarity_score,
                            "rank": i + 1,
                        }
                    )

        return formatted_results

    async def semantic_search(
        self, query: str, top_k: int = 10, use_reranking: bool = True
    ) -> List[Dict[str, Any]]:
        """Perform semantic search with optional reranking"""

        # First, get initial results
        initial_results = await self.search(
            query=query,
            top_k=top_k * 2,  # Get more results for reranking
            score_threshold=0.5,  # Lower threshold for initial fetch
        )

        if not initial_results or not use_reranking:
            return initial_results[:top_k]

        # Rerank using cross-encoder for better relevance
        try:
            from sentence_transformers import CrossEncoder

            cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

            # Prepare pairs for cross-encoder
            pairs = [[query, result["document"]] for result in initial_results]

            # Get reranking scores
            rerank_scores = cross_encoder.predict(pairs)

            # Combine with original scores
            for i, result in enumerate(initial_results):
                result["rerank_score"] = float(rerank_scores[i])
                # Combine scores (weighted average)
                result["combined_score"] = (
                    0.3 * result["similarity_score"] + 0.7 * result["rerank_score"]
                )

            # Sort by combined score
            initial_results.sort(key=lambda x: x["combined_score"], reverse=True)

        except Exception as e:
            # Fall back to similarity score if reranking fails
            print(f"Reranking failed: {e}")
            for result in initial_results:
                result["combined_score"] = result["similarity_score"]

        return initial_results[:top_k]

    async def hybrid_search(
        self, query: str, top_k: int = 10, alpha: float = 0.5
    ) -> List[Dict[str, Any]]:
        """Hybrid search combining semantic and keyword search"""

        # Semantic search
        semantic_results = await self.semantic_search(
            query=query, top_k=top_k, use_reranking=False
        )

        # Simple keyword matching (in production, would use proper keyword search)
        keyword_results = []
        query_keywords = set(query.lower().split())

        # Get all documents for keyword matching (simplified)
        all_docs = self.collection.get(include=["documents", "metadatas"])

        for doc, metadata in zip(all_docs["documents"], all_docs["metadatas"]):
            doc_keywords = set(doc.lower().split())
            keyword_overlap = len(query_keywords.intersection(doc_keywords))

            if keyword_overlap > 0:
                keyword_results.append(
                    {
                        "document": doc,
                        "metadata": metadata,
                        "keyword_score": keyword_overlap / len(query_keywords),
                        "rank": len(keyword_results) + 1,
                    }
                )

        # Sort keyword results
        keyword_results.sort(key=lambda x: x["keyword_score"], reverse=True)
        keyword_results = keyword_results[:top_k]

        # Combine results
        combined_results = []
        seen_docs = set()

        # Add semantic results with weight
        for result in semantic_results:
            doc_id = result["metadata"].get("content_hash", result["document"][:50])
            if doc_id not in seen_docs:
                result["final_score"] = alpha * result.get("similarity_score", 0)
                combined_results.append(result)
                seen_docs.add(doc_id)

        # Add keyword results with weight
        for result in keyword_results:
            doc_id = result["metadata"].get("content_hash", result["document"][:50])
            if doc_id not in seen_docs:
                result["final_score"] = (1 - alpha) * result["keyword_score"]
                combined_results.append(result)
                seen_docs.add(doc_id)

        # Sort by final score
        combined_results.sort(key=lambda x: x.get("final_score", 0), reverse=True)

        return combined_results[:top_k]

    async def get_document_by_id(self, doc_id: str) -> Optional[VectorDocument]:
        """Retrieve document by ID"""
        try:
            result = self.collection.get(
                ids=[doc_id], include=["documents", "metadatas"]
            )

            if result["documents"]:
                return VectorDocument(
                    id=doc_id,
                    content=result["documents"][0],
                    metadata=result["metadatas"][0],
                )
        except Exception:
            pass

        return None

    async def delete_document(self, doc_id: str) -> bool:
        """Delete document by ID"""
        try:
            self.collection.delete(ids=[doc_id])
            return True
        except Exception:
            return False

    async def update_document_metadata(
        self, doc_id: str, new_metadata: Dict[str, Any]
    ) -> bool:
        """Update document metadata"""
        try:
            # Get existing document
            result = self.collection.get(
                ids=[doc_id], include=["documents", "metadatas", "embeddings"]
            )

            if not result["documents"]:
                return False

            # Update metadata
            existing_metadata = result["metadatas"][0]
            updated_metadata = {**existing_metadata, **new_metadata}
            updated_metadata["updated_at"] = datetime.now().isoformat()

            # Update in collection
            self.collection.update(ids=[doc_id], metadatas=[updated_metadata])

            return True

        except Exception:
            return False

    async def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store"""
        # Get all documents
        all_docs = self.collection.get(include=["metadatas"])

        total_documents = len(all_docs["ids"])

        # Calculate metadata statistics
        metadata_stats = {}
        if all_docs["metadatas"]:
            # Count by document type
            doc_types = {}
            for metadata in all_docs["metadatas"]:
                doc_type = metadata.get("document_type", "unknown")
                doc_types[doc_type] = doc_types.get(doc_type, 0) + 1

            metadata_stats["document_types"] = doc_types

            # Average chunk size
            chunk_sizes = [m.get("chunk_size", 0) for m in all_docs["metadatas"]]
            metadata_stats["avg_chunk_size"] = (
                sum(chunk_sizes) / len(chunk_sizes) if chunk_sizes else 0
            )

        return {
            "collection_name": self.collection_name,
            "total_documents": total_documents,
            "embedding_dimension": self.embedding_dim,
            "metadata_stats": metadata_stats,
            "persist_directory": self.persist_directory,
            "last_updated": datetime.now().isoformat(),
        }

    async def clear_collection(self) -> bool:
        """Clear entire collection"""
        try:
            self.collection.delete(where={})  # Delete all documents
            return True
        except Exception:
            return False

    async def export_collection(self, filepath: str) -> bool:
        """Export collection to file"""
        try:
            # Get all documents
            all_docs = self.collection.get(
                include=["documents", "metadatas", "embeddings"]
            )

            export_data = {
                "collection_name": self.collection_name,
                "documents": [],
                "exported_at": datetime.now().isoformat(),
            }

            for i, doc_id in enumerate(all_docs["ids"]):
                export_data["documents"].append(
                    {
                        "id": doc_id,
                        "content": all_docs["documents"][i],
                        "metadata": all_docs["metadatas"][i],
                        "embedding": (
                            all_docs["embeddings"][i]
                            if all_docs["embeddings"]
                            else None
                        ),
                    }
                )

            # Save to file
            with open(filepath, "w") as f:
                json.dump(export_data, f, indent=2, default=str)

            return True

        except Exception as e:
            print(f"Export failed: {e}")
            return False

    async def import_collection(self, filepath: str) -> bool:
        """Import collection from file"""
        try:
            with open(filepath, "r") as f:
                import_data = json.load(f)

            # Clear existing collection
            await self.clear_collection()

            # Import documents
            for doc_data in import_data.get("documents", []):
                self.collection.add(
                    embeddings=[doc_data["embedding"]] if doc_data["embedding"] else [],
                    documents=[doc_data["content"]],
                    metadatas=[doc_data["metadata"]],
                    ids=[doc_data["id"]],
                )

            return True

        except Exception as e:
            print(f"Import failed: {e}")
            return False
