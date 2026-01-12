# src/memory/short_term_memory.py
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
import redis
import asyncio
from enum import Enum


class MemoryType(str, Enum):
    EPHEMERAL = "ephemeral"  # Temporary, session-based
    CONTEXTUAL = "contextual"  # Conversation context
    STRUCTURED = "structured"  # Extracted structured data


@dataclass
class MemoryItem:
    """Single memory item"""

    key: str
    value: Any
    memory_type: MemoryType
    timestamp: datetime = field(default_factory=datetime.now)
    ttl: Optional[int] = None  # Time to live in seconds
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_expired(self) -> bool:
        """Check if memory item has expired"""
        if self.ttl is None:
            return False
        expiration = self.timestamp + timedelta(seconds=self.ttl)
        return datetime.now() > expiration

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "memory_type": self.memory_type.value,
            "timestamp": self.timestamp.isoformat(),
            "ttl": self.ttl,
            "metadata": self.metadata,
        }


class ShortTermMemory:
    """Short-term memory management using Redis"""

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        default_ttl: int = 3600,  # 1 hour default
    ):
        self.redis_url = redis_url
        self.default_ttl = default_ttl
        self.redis_client: Optional[redis.Redis] = None

    async def initialize(self) -> None:
        """Initialize Redis connection"""
        try:
            self.redis_client = redis.Redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_keepalive=True,
            )
            # Test connection
            self.redis_client.ping()
            print(f"[OK] Redis connected: {self.redis_url}")
        except Exception as e:
            print(f"[ERROR] Redis connection failed: {e}")
            # Fallback to in-memory storage
            self.redis_client = None
            self._in_memory_store: Dict[str, MemoryItem] = {}

    async def store(
        self,
        key: str,
        value: Any,
        memory_type: MemoryType = MemoryType.EPHEMERAL,
        ttl: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Store an item in memory"""
        try:
            memory_item = MemoryItem(
                key=key,
                value=value,
                memory_type=memory_type,
                ttl=ttl or self.default_ttl,
                metadata=metadata or {},
            )

            if self.redis_client:
                # Store in Redis
                serialized = json.dumps(memory_item.to_dict())
                success = self.redis_client.setex(
                    key, memory_item.ttl or self.default_ttl, serialized
                )
                return bool(success)
            else:
                # Store in memory
                self._in_memory_store[key] = memory_item
                return True

        except Exception as e:
            print(f"Error storing memory: {e}")
            return False

    async def retrieve(self, key: str) -> Optional[MemoryItem]:
        """Retrieve an item from memory"""
        try:
            if self.redis_client:
                # Retrieve from Redis
                serialized = self.redis_client.get(key)
                if serialized:
                    data = json.loads(serialized)
                    memory_item = MemoryItem(
                        key=data["key"],
                        value=data["value"],
                        memory_type=MemoryType(data["memory_type"]),
                        timestamp=datetime.fromisoformat(data["timestamp"]),
                        ttl=data["ttl"],
                        metadata=data["metadata"],
                    )

                    # Check expiration
                    if memory_item.is_expired():
                        await self.delete(key)
                        return None

                    return memory_item
            else:
                # Retrieve from memory
                memory_item = self._in_memory_store.get(key)
                if memory_item and memory_item.is_expired():
                    del self._in_memory_store[key]
                    return None
                return memory_item

        except Exception as e:
            print(f"Error retrieving memory: {e}")
            return None

    async def delete(self, key: str) -> bool:
        """Delete an item from memory"""
        try:
            if self.redis_client:
                return bool(self.redis_client.delete(key))
            else:
                if key in self._in_memory_store:
                    del self._in_memory_store[key]
                return True
        except Exception as e:
            print(f"Error deleting memory: {e}")
            return False

    async def search(
        self, pattern: str = "*", memory_type: Optional[MemoryType] = None
    ) -> List[MemoryItem]:
        """Search for memory items"""
        try:
            items = []

            if self.redis_client:
                # Search in Redis
                keys = self.redis_client.keys(pattern)
                for key in keys:
                    item = await self.retrieve(key)
                    if item and (
                        memory_type is None or item.memory_type == memory_type
                    ):
                        items.append(item)
            else:
                # Search in memory
                for key, item in self._in_memory_store.items():
                    if (pattern == "*" or pattern in key) and (
                        memory_type is None or item.memory_type == memory_type
                    ):
                        if not item.is_expired():
                            items.append(item)

            return items

        except Exception as e:
            print(f"Error searching memory: {e}")
            return []

    async def get_conversation_context(
        self, conversation_id: str, limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Get conversation context from memory"""
        pattern = f"conversation:{conversation_id}:*"
        items = await self.search(pattern, MemoryType.CONTEXTUAL)

        # Sort by timestamp
        items.sort(key=lambda x: x.timestamp)

        # Get recent items
        recent_items = items[-limit:] if items else []

        return [item.to_dict() for item in recent_items]

    async def store_conversation_turn(
        self,
        conversation_id: str,
        user_message: str,
        agent_response: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Store a conversation turn"""
        turn_id = f"{conversation_id}:{datetime.now().timestamp()}"

        turn_data = {
            "user_message": user_message,
            "agent_response": agent_response,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {},
        }

        return await self.store(
            key=f"conversation:{conversation_id}:turn:{turn_id}",
            value=turn_data,
            memory_type=MemoryType.CONTEXTUAL,
            ttl=86400,  # 24 hours
        )

    async def get_running_summary(
        self, conversation_id: str, max_turns: int = 20
    ) -> Optional[str]:
        """Generate a running summary of conversation"""
        pattern = f"conversation:{conversation_id}:*"
        items = await self.search(pattern, MemoryType.CONTEXTUAL)

        if not items:
            return None

        # Sort and get recent turns
        items.sort(key=lambda x: x.timestamp)
        recent_items = items[-max_turns:]

        # Extract messages
        messages = []
        for item in recent_items:
            if isinstance(item.value, dict):
                messages.append(f"User: {item.value.get('user_message', '')}")
                messages.append(f"Assistant: {item.value.get('agent_response', '')}")

        # Generate summary (in production, would use LLM)
        summary = f"Recent conversation ({len(recent_items)} turns): " + " ".join(
            msg[:50] + "..." if len(msg) > 50 else msg for msg in messages[:3]
        )

        return summary

    async def cleanup_expired(self) -> int:
        """Cleanup expired memory items"""
        try:
            count = 0

            if self.redis_client:
                # Redis handles TTL automatically
                return 0
            else:
                # Manual cleanup for in-memory store
                expired_keys = []
                for key, item in self._in_memory_store.items():
                    if item.is_expired():
                        expired_keys.append(key)

                for key in expired_keys:
                    del self._in_memory_store[key]
                    count += 1

                return count

        except Exception as e:
            print(f"Error cleaning up expired memory: {e}")
            return 0

    async def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics"""
        try:
            if self.redis_client:
                info = self.redis_client.info()
                return {
                    "type": "redis",
                    "connected": True,
                    "used_memory": info.get("used_memory_human", "unknown"),
                    "total_keys": self.redis_client.dbsize(),
                }
            else:
                return {
                    "type": "in_memory",
                    "connected": False,
                    "total_items": len(self._in_memory_store),
                    "ephemeral_items": len(
                        [
                            i
                            for i in self._in_memory_store.values()
                            if i.memory_type == MemoryType.EPHEMERAL
                        ]
                    ),
                    "contextual_items": len(
                        [
                            i
                            for i in self._in_memory_store.values()
                            if i.memory_type == MemoryType.CONTEXTUAL
                        ]
                    ),
                }
        except Exception as e:
            return {"error": str(e)}

    async def cleanup(self) -> None:
        """Cleanup memory resources"""
        if self.redis_client:
            self.redis_client.close()
