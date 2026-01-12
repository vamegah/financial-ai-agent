# src/memory/memory_manager.py
from typing import Dict, Any, List, Optional, Union
import asyncio
from datetime import datetime

from .short_term_memory import ShortTermMemory, MemoryType
from .long_term_memory import LongTermMemory
from .vector_memory import VectorMemory
from config.settings import settings


class MemoryManager:
    """Unified memory management system"""

    def __init__(
        self,
        user_id: str = "default",
        agent_id: str = "fintool_analyst",
        use_short_term: bool = True,
        use_long_term: bool = True,
        use_vector: bool = True,
    ):
        self.user_id = user_id
        self.agent_id = agent_id

        # Initialize memory systems
        self.short_term_memory: Optional[ShortTermMemory] = None
        self.long_term_memory: Optional[LongTermMemory] = None
        self.vector_memory: Optional[VectorMemory] = None

        # Configuration
        self.use_short_term = use_short_term
        self.use_long_term = use_long_term
        self.use_vector = use_vector

        # Cache for frequently accessed memories
        self._cache: Dict[str, Any] = {}
        self._cache_ttl = 300  # 5 minutes

    async def initialize(self) -> None:
        """Initialize all memory systems"""
        print("[*] Initializing Memory Manager...")

        # Initialize short-term memory
        if self.use_short_term:
            self.short_term_memory = ShortTermMemory(
                redis_url=settings.redis_url, default_ttl=3600
            )
            await self.short_term_memory.initialize()
            print("[OK] Short-term memory initialized")

        # Initialize long-term memory
        if self.use_long_term:
            self.long_term_memory = LongTermMemory(database_url=settings.database_url)
            await self.long_term_memory.initialize()
            print("[OK] Long-term memory initialized")

        # Initialize vector memory
        if self.use_vector:
            self.vector_memory = VectorMemory(
                persist_directory=settings.chroma_db_path,
                embedding_model=settings.embedding_model,
                collection_name="financial_memories",
            )
            await self.vector_memory.initialize()
            print("[OK] Vector memory initialized")

        print("[OK] Memory Manager fully initialized")

    async def store(
        self,
        key: str,
        value: Any,
        memory_systems: List[str] = ["short_term"],
        ttl: Optional[int] = None,
        importance: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """Store memory in specified systems"""

        results = {}

        # Store in short-term memory
        if "short_term" in memory_systems and self.short_term_memory:
            memory_type = MemoryType.EPHEMERAL
            if "conversation" in key:
                memory_type = MemoryType.CONTEXTUAL

            success = await self.short_term_memory.store(
                key=key,
                value=value,
                memory_type=memory_type,
                ttl=ttl,
                metadata=metadata,
            )

            if success:
                results["short_term"] = "stored"
            else:
                results["short_term"] = "failed"

        # Store in long-term memory
        if "long_term" in memory_systems and self.long_term_memory:
            # Determine memory type from key
            if "preference" in key:
                memory_type = "preference"
            elif "knowledge" in key:
                memory_type = "knowledge"
            else:
                memory_type = "interaction"

            try:
                memory_id = await self.long_term_memory.store(
                    user_id=self.user_id,
                    agent_id=self.agent_id,
                    memory_type=memory_type,
                    key=key,
                    value=value,
                    metadata=metadata,
                    importance_score=importance,
                )
                results["long_term"] = memory_id
            except Exception as e:
                results["long_term"] = f"failed: {str(e)}"

        # Store in vector memory
        if "vector" in memory_systems and self.vector_memory:
            if isinstance(value, str) and len(value) > 50:
                try:
                    # Create a document ID from key
                    doc_id = f"{self.user_id}_{key}_{datetime.now().timestamp()}"

                    memory_id = await self.vector_memory.store_document(
                        document_id=doc_id,
                        content=value,
                        metadata={
                            "user_id": self.user_id,
                            "agent_id": self.agent_id,
                            "key": key,
                            **(metadata or {}),
                        },
                    )
                    results["vector"] = memory_id
                except Exception as e:
                    results["vector"] = f"failed: {str(e)}"

        return results

    async def retrieve(
        self, key: str, memory_systems: List[str] = ["short_term", "long_term"]
    ) -> Optional[Any]:
        """Retrieve memory from specified systems"""

        # Check cache first
        cache_key = f"{key}_{'_'.join(memory_systems)}"
        if cache_key in self._cache:
            cached_data, timestamp = self._cache[cache_key]
            if (datetime.now() - timestamp).seconds < self._cache_ttl:
                return cached_data

        # Try short-term memory first
        if "short_term" in memory_systems and self.short_term_memory:
            item = await self.short_term_memory.retrieve(key)
            if item and not item.is_expired():
                # Cache the result
                self._cache[cache_key] = (item.value, datetime.now())
                return item.value

        # Try long-term memory
        if "long_term" in memory_systems and self.long_term_memory:
            record = await self.long_term_memory.retrieve(
                user_id=self.user_id, agent_id=self.agent_id, key=key
            )

            if record and record.get("value"):
                # Also store in short-term cache for faster access
                if self.short_term_memory:
                    await self.short_term_memory.store(
                        key=key,
                        value=record["value"],
                        memory_type=MemoryType.EPHEMERAL,
                        ttl=300,  # 5 minutes
                    )

                # Cache the result
                self._cache[cache_key] = (record["value"], datetime.now())
                return record["value"]

        # Try vector memory (semantic search)
        if "vector" in memory_systems and self.vector_memory:
            # Search for semantically similar memories
            results = await self.vector_memory.search_similar(
                query=key,
                n_results=1,
                filter_conditions={"user_id": self.user_id},
                min_score=0.7,
            )

            if results:
                best_match = results[0]

                # Cache the result
                self._cache[cache_key] = (best_match["document"], datetime.now())
                return best_match["document"]

        return None

    async def search(
        self,
        query: str,
        memory_systems: List[str] = ["vector", "long_term"],
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Search for memories across systems"""

        results = []

        # Search in vector memory (semantic search)
        if "vector" in memory_systems and self.vector_memory:
            vector_results = await self.vector_memory.search_similar(
                query=query, n_results=limit, min_score=0.4
            )

            for result in vector_results:
                results.append(
                    {
                        "source": "vector",
                        "content": result["document"],
                        "score": result["similarity_score"],
                        "metadata": result["metadata"],
                    }
                )

        # Search in long-term memory (keyword search)
        if "long_term" in memory_systems and self.long_term_memory:
            long_term_results = await self.long_term_memory.search(
                user_id=self.user_id, agent_id=self.agent_id, query=query, limit=limit
            )

            for result in long_term_results:
                results.append(
                    {
                        "source": "long_term",
                        "content": result["value"],
                        "score": result["importance_score"],
                        "metadata": result,
                    }
                )

        # Search in short-term memory
        if "short_term" in memory_systems and self.short_term_memory:
            short_term_results = await self.short_term_memory.search(
                pattern=f"*{query}*"
            )

            for item in short_term_results[:limit]:
                results.append(
                    {
                        "source": "short_term",
                        "content": item.value,
                        "score": 0.8,  # Higher score for recent memories
                        "metadata": item.metadata,
                    }
                )

        # Sort by score and deduplicate
        results.sort(key=lambda x: x["score"], reverse=True)

        # Simple deduplication
        seen_content = set()
        deduplicated = []

        for result in results:
            content_str = str(result["content"])
            if content_str not in seen_content:
                seen_content.add(content_str)
                deduplicated.append(result)

        return deduplicated[:limit]

    async def store_conversation(
        self,
        conversation_id: str,
        user_message: str,
        agent_response: str,
        analysis_type: str,
        key_points: Optional[List[str]] = None,
        sentiment: Optional[str] = None,
    ) -> Dict[str, str]:
        """Store conversation in all memory systems"""

        if key_points is None:
            # Extract key points from conversation
            key_points = await self._extract_key_points(user_message, agent_response)

        # Store in short-term memory
        short_term_key = f"conversation:{conversation_id}:latest"
        short_term_result = await self.store(
            key=short_term_key,
            value={
                "user_message": user_message,
                "agent_response": agent_response,
                "timestamp": datetime.now().isoformat(),
            },
            memory_systems=["short_term"],
            ttl=86400,  # 24 hours
        )

        # Store summary in long-term memory
        summary = (
            f"User asked about {analysis_type}. Key points: {', '.join(key_points[:3])}"
        )

        long_term_key = f"conversation_summary:{conversation_id}"
        long_term_result = await self.store(
            key=long_term_key,
            value={
                "summary": summary,
                "analysis_type": analysis_type,
                "key_points": key_points,
                "sentiment": sentiment,
                "timestamp": datetime.now().isoformat(),
            },
            memory_systems=["long_term"],
            importance=0.6,
        )

        # Store in vector memory for semantic search
        vector_result = {}
        if self.vector_memory:
            try:
                vector_id = await self.vector_memory.store_conversation_memory(
                    conversation_id=conversation_id,
                    user_query=user_message,
                    agent_response=agent_response,
                    analysis_type=analysis_type,
                    key_points=key_points,
                    sentiment=sentiment,
                )
                vector_result["vector"] = vector_id
            except Exception as e:
                vector_result["vector"] = f"failed: {str(e)}"

        return {**short_term_result, **long_term_result, **vector_result}

    async def get_conversation_history(
        self, conversation_id: str, limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Get conversation history"""

        if self.short_term_memory:
            return await self.short_term_memory.get_conversation_context(
                conversation_id=conversation_id, limit=limit
            )

        return []

    async def get_user_preferences(self) -> Dict[str, Any]:
        """Get user preferences from memory"""

        if self.long_term_memory:
            return await self.long_term_memory.get_user_preferences(
                user_id=self.user_id, agent_id=self.agent_id
            )

        return {}

    async def store_user_preference(
        self, preference_key: str, preference_value: Any, importance: float = 0.8
    ) -> str:
        """Store user preference"""

        key = f"preference:{preference_key}"

        results = await self.store(
            key=key,
            value=preference_value,
            memory_systems=["long_term", "short_term"],
            importance=importance,
            metadata={"preference_type": preference_key},
        )

        return results.get("long_term", "unknown")

    async def search_relevant_memories(
        self, query: str, context: Optional[str] = None, limit: int = 3
    ) -> List[Dict[str, Any]]:
        """Search for relevant memories for current context"""

        # Enhance query with context
        enhanced_query = query
        if context:
            enhanced_query = f"{context} {query}"

        # Search across all memory systems
        results = await self.search(
            query=enhanced_query,
            memory_systems=["vector", "long_term", "short_term"],
            limit=limit * 2,  # Get more for filtering
        )

        # Filter by relevance to context
        if context:
            filtered_results = []
            for result in results:
                content = str(result["content"]).lower()
                query_terms = query.lower().split()

                # Count matching terms
                match_count = sum(1 for term in query_terms if term in content)

                if match_count > 0:
                    # Adjust score based on term matches
                    result["adjusted_score"] = result["score"] * (1 + match_count * 0.1)
                    filtered_results.append(result)

            # Sort by adjusted score
            filtered_results.sort(
                key=lambda x: x.get("adjusted_score", x["score"]), reverse=True
            )
            return filtered_results[:limit]

        return results[:limit]

    async def _extract_key_points(
        self, user_message: str, agent_response: str
    ) -> List[str]:
        """Extract key points from conversation"""

        # Simple extraction - in production would use LLM
        key_points = []

        # Extract from user message
        message_lower = user_message.lower()

        financial_terms = [
            "portfolio",
            "stock",
            "market",
            "risk",
            "investment",
            "return",
            "volatility",
            "diversification",
            "allocation",
        ]

        for term in financial_terms:
            if term in message_lower:
                key_points.append(term)

        # Limit to 5 key points
        return list(set(key_points))[:5]

    async def get_memory_stats(self) -> Dict[str, Any]:
        """Get statistics from all memory systems"""

        stats = {
            "user_id": self.user_id,
            "agent_id": self.agent_id,
            "systems_initialized": {
                "short_term": self.short_term_memory is not None,
                "long_term": self.long_term_memory is not None,
                "vector": self.vector_memory is not None,
            },
        }

        # Get stats from each system
        if self.short_term_memory:
            stats["short_term"] = await self.short_term_memory.get_stats()

        if self.long_term_memory:
            stats["long_term"] = await self.long_term_memory.get_statistics(
                user_id=self.user_id, agent_id=self.agent_id
            )

        if self.vector_memory:
            stats["vector"] = await self.vector_memory.get_collection_stats()

        return stats

    async def cleanup(self) -> None:
        """Cleanup all memory systems"""

        cleanup_tasks = []

        if self.short_term_memory:
            cleanup_tasks.append(self.short_term_memory.cleanup())

        if self.long_term_memory:
            cleanup_tasks.append(self.long_term_memory.cleanup())

        if self.vector_memory:
            # Optional: Cleanup old vector memories
            cleanup_tasks.append(self.vector_memory.cleanup(older_than_days=30))

        if cleanup_tasks:
            await asyncio.gather(*cleanup_tasks)

        # Clear cache
        self._cache.clear()

        print("[OK] Memory Manager cleaned up")
