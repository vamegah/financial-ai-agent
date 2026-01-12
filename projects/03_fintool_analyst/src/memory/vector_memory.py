# src/memory/vector_memory.py
from typing import List, Dict, Any, Optional, Tuple
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
import numpy as np
from datetime import datetime, timedelta
import json
from uuid import uuid4
from sentence_transformers import SentenceTransformer
import asyncio


class VectorMemory:
    """Vector-based memory for semantic search"""

    def __init__(
        self,
        persist_directory: str = "./data/vector_databases/chroma",
        embedding_model: str = "all-MiniLM-L6-v2",
        collection_name: str = "financial_documents",
    ):
        self.persist_directory = persist_directory
        self.embedding_model_name = embedding_model
        self.collection_name = collection_name

        # Initialize embedding model
        self.embedding_model = SentenceTransformer(embedding_model)

        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=persist_directory, settings=Settings(anonymized_telemetry=False)
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    async def initialize(self) -> None:
        """Initialize vector memory"""
        print(f"[OK] Vector memory initialized: {self.collection_name}")
        print(f"   Embedding model: {self.embedding_model_name}")
        print(f"   Total documents: {self.collection.count()}")

    async def store_document(
        self,
        document_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        chunks: Optional[List[str]] = None,
    ) -> str:
        """Store a document with chunking and embedding"""
        try:
            # If chunks not provided, create them
            if chunks is None:
                chunks = self._chunk_document(content)

            # Generate embeddings for chunks
            embeddings = await self._generate_embeddings(chunks)

            # Prepare data for storage
            ids = [f"{document_id}_{i}" for i in range(len(chunks))]
            metadatas = []

            for i, chunk in enumerate(chunks):
                chunk_metadata = {
                    "document_id": document_id,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "chunk_size": len(chunk),
                    "timestamp": datetime.now().isoformat(),
                }

                if metadata:
                    chunk_metadata.update(metadata)

                metadatas.append(chunk_metadata)

            # Store in ChromaDB
            self.collection.add(
                embeddings=embeddings, documents=chunks, metadatas=metadatas, ids=ids
            )

            return document_id

        except Exception as e:
            print(f"Error storing document: {e}")
            raise

    async def search_similar(
        self,
        query: str,
        n_results: int = 5,
        filter_conditions: Optional[Dict[str, Any]] = None,
        min_score: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        try:
            # Generate query embedding
            query_embedding = await self._generate_embedding(query)

            # Search in collection
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=filter_conditions,
                include=["documents", "metadatas", "distances"],
            )

            # Process results
            processed_results = []

            if results["documents"]:
                for i in range(len(results["documents"][0])):
                    document = results["documents"][0][i]
                    metadata = results["metadatas"][0][i]
                    distance = results["distances"][0][i]

                    # Convert distance to similarity score
                    similarity_score = 1 - distance

                    if similarity_score >= min_score:
                        processed_results.append(
                            {
                                "document": document,
                                "metadata": metadata,
                                "similarity_score": similarity_score,
                                "distance": distance,
                            }
                        )

            return processed_results

        except Exception as e:
            print(f"Error searching documents: {e}")
            return []

    async def store_conversation_memory(
        self,
        conversation_id: str,
        user_query: str,
        agent_response: str,
        analysis_type: str,
        key_points: List[str],
        sentiment: Optional[str] = None,
    ) -> str:
        """Store conversation memory for future reference"""

        memory_id = str(uuid4())

        # Create memory document
        memory_content = f"""
        Conversation ID: {conversation_id}
        User Query: {user_query}
        Agent Response: {agent_response}
        Analysis Type: {analysis_type}
        Key Points: {', '.join(key_points)}
        Timestamp: {datetime.now().isoformat()}
        """

        metadata = {
            "memory_id": memory_id,
            "conversation_id": conversation_id,
            "analysis_type": analysis_type,
            "sentiment": sentiment,
            "key_points": json.dumps(key_points),
            "memory_type": "conversation",
            "timestamp": datetime.now().isoformat(),
        }

        return await self.store_document(
            document_id=memory_id, content=memory_content, metadata=metadata
        )

    async def search_relevant_memories(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        analysis_type: Optional[str] = None,
        n_results: int = 3,
    ) -> List[Dict[str, Any]]:
        """Search for relevant conversation memories"""

        filter_conditions = {"memory_type": "conversation"}

        if conversation_id:
            filter_conditions["conversation_id"] = conversation_id

        if analysis_type:
            filter_conditions["analysis_type"] = analysis_type

        return await self.search_similar(
            query=query,
            n_results=n_results,
            filter_conditions=filter_conditions,
            min_score=0.4,
        )

    async def store_financial_knowledge(
        self,
        knowledge_id: str,
        title: str,
        content: str,
        knowledge_type: str,
        source: str,
        tags: List[str],
    ) -> str:
        """Store financial knowledge for reference"""

        knowledge_content = f"""
        Title: {title}
        Content: {content}
        Type: {knowledge_type}
        Source: {source}
        Tags: {', '.join(tags)}
        """

        metadata = {
            "knowledge_id": knowledge_id,
            "title": title,
            "knowledge_type": knowledge_type,
            "source": source,
            "tags": json.dumps(tags),
            "memory_type": "knowledge",
            "timestamp": datetime.now().isoformat(),
        }

        return await self.store_document(
            document_id=knowledge_id, content=knowledge_content, metadata=metadata
        )

    async def search_financial_knowledge(
        self,
        query: str,
        knowledge_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        n_results: int = 5,
    ) -> List[Dict[str, Any]]:
        """Search for financial knowledge"""

        filter_conditions = {"memory_type": "knowledge"}

        if knowledge_type:
            filter_conditions["knowledge_type"] = knowledge_type

        if tags:
            filter_conditions["tags"] = {"$in": tags}

        return await self.search_similar(
            query=query,
            n_results=n_results,
            filter_conditions=filter_conditions,
            min_score=0.5,
        )

    async def _chunk_document(
        self, content: str, chunk_size: int = 1000, overlap: int = 200
    ) -> List[str]:
        """Split document into overlapping chunks"""
        chunks = []
        start = 0

        while start < len(content):
            end = start + chunk_size

            # Try to end at sentence boundary
            if end < len(content):
                # Look for sentence endings
                sentence_endings = [".", "!", "?", "\n\n"]
                for ending in sentence_endings:
                    pos = content.rfind(ending, start, end)
                    if pos != -1:
                        end = pos + 1
                        break

            chunks.append(content[start:end].strip())
            start = end - overlap  # Overlap chunks

        return chunks

    async def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        # Use SentenceTransformer
        embedding = self.embedding_model.encode(text)
        return embedding.tolist()

    async def _generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        embeddings = self.embedding_model.encode(texts)
        return embeddings.tolist()

    async def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        try:
            count = self.collection.count()

            # Get sample metadata to understand types
            sample = self.collection.get(limit=1)
            types_present = set()

            if sample["metadatas"]:
                for metadata in sample["metadatas"]:
                    if metadata and "memory_type" in metadata:
                        types_present.add(metadata["memory_type"])

            return {
                "collection_name": self.collection_name,
                "total_documents": count,
                "memory_types_present": list(types_present),
                "embedding_model": self.embedding_model_name,
                "persist_directory": self.persist_directory,
            }

        except Exception as e:
            return {"error": str(e)}

    async def cleanup(self, older_than_days: Optional[int] = None) -> int:
        """Cleanup old vector memories"""
        try:
            if older_than_days is None:
                return 0

            cutoff_date = (datetime.now() - timedelta(days=older_than_days)).isoformat()

            # Get old documents
            old_docs = self.collection.get(
                where={"timestamp": {"$lt": cutoff_date}},
                include=["metadatas", "embeddings"],
            )

            if old_docs["ids"]:
                self.collection.delete(ids=old_docs["ids"])
                return len(old_docs["ids"])

            return 0

        except Exception as e:
            print(f"Error cleaning up vector memory: {e}")
            return 0

    async def delete_document(self, document_id: str) -> bool:
        """Delete a document and all its chunks"""
        try:
            # Get all chunks for this document
            chunks = self.collection.get(
                where={"document_id": document_id}, include=["ids"]
            )

            if chunks["ids"]:
                self.collection.delete(ids=chunks["ids"])
                return True

            return False

        except Exception as e:
            print(f"Error deleting document: {e}")
            return False
