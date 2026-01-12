# projects/04_agentic_alpha/src/routing/priority_queue.py
"""
Priority queue implementation for task and message prioritization
"""

from typing import Dict, List, Optional, Any, Tuple, Generic, TypeVar
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
import heapq
from pydantic import BaseModel, Field, validator
import json

T = TypeVar("T")


class PriorityLevel(str, Enum):
    """Priority levels for queue items"""

    CRITICAL = "critical"  # Highest priority
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    BACKGROUND = "background"  # Lowest priority


class QueueItem(BaseModel, Generic[T]):
    """Item in the priority queue"""

    item_id: str
    data: T
    priority: PriorityLevel = PriorityLevel.MEDIUM
    priority_score: float = Field(default=0.0, ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=datetime.now)
    scheduled_for: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    retry_count: int = Field(default=0, ge=0)
    max_retries: int = Field(default=3, ge=0)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        """Check if item has expired"""
        if self.expires_at:
            return datetime.now() > self.expires_at
        return False

    @property
    def is_scheduled(self) -> bool:
        """Check if item is scheduled for future"""
        if self.scheduled_for:
            return datetime.now() < self.scheduled_for
        return False

    @property
    def can_retry(self) -> bool:
        """Check if item can be retried"""
        return self.retry_count < self.max_retries

    def calculate_priority_score(self) -> float:
        """Calculate priority score for heap ordering"""
        base_scores = {
            PriorityLevel.CRITICAL: 1.0,
            PriorityLevel.HIGH: 0.8,
            PriorityLevel.MEDIUM: 0.6,
            PriorityLevel.LOW: 0.4,
            PriorityLevel.BACKGROUND: 0.2,
        }

        base_score = base_scores[self.priority]

        # Adjust for age (older items get higher priority)
        age = (datetime.now() - self.created_at).total_seconds()
        age_factor = min(age / 3600, 1.0) * 0.2  # +20% for 1 hour old

        # Adjust for retry count
        retry_factor = self.retry_count * -0.1  # -10% per retry

        # Combine factors
        score = base_score + age_factor + retry_factor

        return max(0.0, min(1.0, score))


class PriorityQueue(Generic[T]):
    """
    Priority queue with support for different priority levels,
    scheduling, expiration, and retry logic
    """

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}

        # Main priority heap (min-heap)
        self.heap: List[Tuple[float, int, QueueItem[T]]] = []
        self.counter = 0  # For stable ordering

        # Item lookup for fast access
        self.items: Dict[str, QueueItem[T]] = {}

        # Statistics
        self.stats = {
            "total_enqueued": 0,
            "total_dequeued": 0,
            "total_expired": 0,
            "total_retried": 0,
            "current_size": 0,
            "avg_wait_time": timedelta(0),
            "priority_distribution": {level.value: 0 for level in PriorityLevel},
        }

        # Lock for thread safety
        self.lock = asyncio.Lock()

        # Cleanup task
        self.cleanup_task: Optional[asyncio.Task] = None
        self.running = False

        # Waiters for empty queue
        self.waiters: List[asyncio.Future] = []

    async def start(self):
        """Start the priority queue"""
        self.running = True
        self.cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def stop(self):
        """Stop the priority queue"""
        self.running = False

        if self.cleanup_task:
            self.cleanup_task.cancel()
            try:
                await self.cleanup_task
            except asyncio.CancelledError:
                pass

        # Wake up all waiters
        for waiter in self.waiters:
            if not waiter.done():
                waiter.set_result(None)

    async def enqueue(self, item: QueueItem[T]) -> str:
        """
        Enqueue an item with priority
        """
        async with self.lock:
            # Calculate priority score
            item.priority_score = item.calculate_priority_score()

            # Add to heap (min-heap, so we use negative score for max priority)
            # Use negative score so higher priority items come first
            heap_score = -item.priority_score
            heapq.heappush(self.heap, (heap_score, self.counter, item))
            self.counter += 1

            # Add to lookup
            self.items[item.item_id] = item

            # Update statistics
            self._update_enqueue_stats(item)

            # Notify waiters
            self._notify_waiters()

            return item.item_id

    async def dequeue(self, timeout: Optional[float] = None) -> Optional[QueueItem[T]]:
        """
        Dequeue the highest priority item
        """
        try:
            # Wait for item if queue is empty
            if timeout is not None:
                item = await asyncio.wait_for(self._dequeue_with_wait(), timeout)
            else:
                item = await self._dequeue_with_wait()

            return item

        except asyncio.TimeoutError:
            return None

    async def batch_enqueue(self, items: List[QueueItem[T]]) -> List[str]:
        """
        Enqueue multiple items efficiently
        """
        item_ids = []

        async with self.lock:
            for item in items:
                item.priority_score = item.calculate_priority_score()
                heap_score = -item.priority_score
                heapq.heappush(self.heap, (heap_score, self.counter, item))
                self.counter += 1

                self.items[item.item_id] = item
                self._update_enqueue_stats(item)
                item_ids.append(item.item_id)

            # Notify waiters after all items are added
            self._notify_waiters()

        return item_ids

    async def batch_dequeue(
        self, count: int, timeout: Optional[float] = None
    ) -> List[QueueItem[T]]:
        """
        Dequeue multiple items
        """
        items = []

        for _ in range(count):
            try:
                if timeout is not None:
                    # Adjust timeout for each item
                    item = await asyncio.wait_for(self.dequeue(), timeout)
                    if item:
                        items.append(item)
                    else:
                        break
                else:
                    item = await self.dequeue()
                    if item:
                        items.append(item)
                    else:
                        break

            except asyncio.TimeoutError:
                break

        return items

    async def peek(self) -> Optional[QueueItem[T]]:
        """
        Peek at the highest priority item without removing it
        """
        async with self.lock:
            # Clean expired items first
            await self._clean_expired_items()

            if not self.heap:
                return None

            # Get highest priority item
            while self.heap:
                score, counter, item = self.heap[0]

                # Check if item is scheduled
                if item.is_scheduled:
                    # This item is scheduled for future, skip it
                    heapq.heappop(self.heap)
                    # Re-insert with updated score
                    item.priority_score = item.calculate_priority_score()
                    heapq.heappush(
                        self.heap, (-item.priority_score, self.counter, item)
                    )
                    self.counter += 1
                    continue

                # Check if item is expired
                if item.is_expired:
                    heapq.heappop(self.heap)
                    del self.items[item.item_id]
                    self.stats["total_expired"] += 1
                    continue

                return item

            return None

    async def remove(self, item_id: str) -> bool:
        """
        Remove an item from the queue
        """
        async with self.lock:
            if item_id not in self.items:
                return False

            # Mark for removal (lazy deletion)
            item = self.items[item_id]
            item.metadata["removed"] = True

            # Remove from lookup
            del self.items[item_id]

            # Update stats
            self.stats["current_size"] = max(0, self.stats["current_size"] - 1)

            return True

    async def update_priority(self, item_id: str, new_priority: PriorityLevel) -> bool:
        """
        Update priority of an existing item
        """
        async with self.lock:
            if item_id not in self.items:
                return False

            item = self.items[item_id]
            old_priority = item.priority
            item.priority = new_priority

            # Recalculate priority score
            item.priority_score = item.calculate_priority_score()

            # The item will be naturally reordered when dequeued
            # For immediate reordering, we'd need to rebuild heap

            # Update stats
            self.stats["priority_distribution"][old_priority.value] = max(
                0, self.stats["priority_distribution"][old_priority.value] - 1
            )
            self.stats["priority_distribution"][new_priority.value] += 1

            return True

    async def retry_item(self, item_id: str, delay: Optional[timedelta] = None) -> bool:
        """
        Retry an item that failed processing
        """
        async with self.lock:
            if item_id not in self.items:
                return False

            item = self.items[item_id]

            if not item.can_retry:
                return False

            # Increment retry count
            item.retry_count += 1

            # Set scheduled time if delay is specified
            if delay:
                item.scheduled_for = datetime.now() + delay

            # Recalculate priority
            item.priority_score = item.calculate_priority_score()

            # Re-insert into heap
            heapq.heappush(self.heap, (-item.priority_score, self.counter, item))
            self.counter += 1

            # Update stats
            self.stats["total_retried"] += 1

            # Notify waiters
            self._notify_waiters()

            return True

    async def get_item_status(self, item_id: str) -> Optional[Dict[str, Any]]:
        """Get status of an item"""
        async with self.lock:
            if item_id not in self.items:
                return None

            item = self.items[item_id]

            # Find position in heap
            position = -1
            for i, (score, counter, heap_item) in enumerate(self.heap):
                if heap_item.item_id == item_id:
                    position = i
                    break

            return {
                "item_id": item_id,
                "priority": item.priority.value,
                "priority_score": item.priority_score,
                "position_in_queue": position,
                "created_at": item.created_at.isoformat(),
                "scheduled_for": (
                    item.scheduled_for.isoformat() if item.scheduled_for else None
                ),
                "expires_at": item.expires_at.isoformat() if item.expires_at else None,
                "retry_count": item.retry_count,
                "max_retries": item.max_retries,
                "is_expired": item.is_expired,
                "is_scheduled": item.is_scheduled,
                "can_retry": item.can_retry,
                "metadata": item.metadata,
            }

    async def get_queue_stats(self) -> Dict[str, Any]:
        """Get queue statistics"""
        async with self.lock:
            # Clean expired items first
            await self._clean_expired_items()

            # Calculate age distribution
            now = datetime.now()
            age_distribution = {
                "under_1_min": 0,
                "1_to_5_min": 0,
                "5_to_15_min": 0,
                "15_to_60_min": 0,
                "over_60_min": 0,
            }

            for item in self.items.values():
                age = (now - item.created_at).total_seconds()

                if age < 60:
                    age_distribution["under_1_min"] += 1
                elif age < 300:
                    age_distribution["1_to_5_min"] += 1
                elif age < 900:
                    age_distribution["5_to_15_min"] += 1
                elif age < 3600:
                    age_distribution["15_to_60_min"] += 1
                else:
                    age_distribution["over_60_min"] += 1

            # Calculate average wait time
            avg_wait_seconds = self.stats["avg_wait_time"].total_seconds()

            return {
                "current_size": self.stats["current_size"],
                "total_enqueued": self.stats["total_enqueued"],
                "total_dequeued": self.stats["total_dequeued"],
                "total_expired": self.stats["total_expired"],
                "total_retried": self.stats["total_retried"],
                "priority_distribution": self.stats["priority_distribution"],
                "age_distribution": age_distribution,
                "avg_wait_time_seconds": avg_wait_seconds,
                "waiters_count": len(self.waiters),
                "heap_size": len(self.heap),
                "timestamp": datetime.now().isoformat(),
            }

    async def clear(self, priority: Optional[PriorityLevel] = None):
        """Clear queue, optionally filtered by priority"""
        async with self.lock:
            if priority:
                # Clear only items with specific priority
                new_heap = []
                new_items = {}

                for score, counter, item in self.heap:
                    if item.priority != priority:
                        heapq.heappush(new_heap, (score, counter, item))
                        new_items[item.item_id] = item

                self.heap = new_heap
                self.items = new_items

                # Update stats
                removed_count = self.stats["current_size"] - len(self.items)
                self.stats["current_size"] = len(self.items)
                self.stats["priority_distribution"][priority.value] = 0

            else:
                # Clear everything
                self.heap.clear()
                self.items.clear()
                self.stats["current_size"] = 0
                self.stats["priority_distribution"] = {
                    level.value: 0 for level in PriorityLevel
                }

            # Notify waiters
            self._notify_waiters()

    async def _cleanup_loop(self):
        """Periodic cleanup of expired items"""
        while self.running:
            try:
                await self._clean_expired_items()
                await asyncio.sleep(60)  # Cleanup every minute
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"Queue cleanup error: {e}")
                await asyncio.sleep(1)

    async def _clean_expired_items(self):
        """Clean expired items from heap"""
        async with self.lock:
            if not self.heap:
                return

            # Create new heap without expired items
            new_heap = []
            expired_count = 0

            for score, counter, item in self.heap:
                if item.is_expired:
                    # Remove from lookup
                    if item.item_id in self.items:
                        del self.items[item.item_id]
                    expired_count += 1
                else:
                    heapq.heappush(new_heap, (score, counter, item))

            self.heap = new_heap

            # Update stats
            if expired_count > 0:
                self.stats["total_expired"] += expired_count
                self.stats["current_size"] = max(
                    0, self.stats["current_size"] - expired_count
                )

    async def _dequeue_with_wait(self) -> Optional[QueueItem[T]]:
        """Dequeue with waiting for available items"""
        while True:
            async with self.lock:
                # Clean expired items first
                await self._clean_expired_items()

                # Try to get an item
                item = await self._try_dequeue()

                if item is not None:
                    return item

                # No items available, wait
                waiter = asyncio.Future()
                self.waiters.append(waiter)

            # Wait for notification
            try:
                await waiter
            except asyncio.CancelledError:
                # Remove from waiters if cancelled
                if waiter in self.waiters:
                    self.waiters.remove(waiter)
                raise

    async def _try_dequeue(self) -> Optional[QueueItem[T]]:
        """Try to dequeue an item without waiting"""
        if not self.heap:
            return None

        # Get highest priority item
        while self.heap:
            score, counter, item = heapq.heappop(self.heap)

            # Check if item is scheduled
            if item.is_scheduled:
                # Re-insert with updated score
                item.priority_score = item.calculate_priority_score()
                heapq.heappush(self.heap, (-item.priority_score, self.counter, item))
                self.counter += 1
                continue

            # Check if item is expired
            if item.is_expired:
                # Remove from lookup
                if item.item_id in self.items:
                    del self.items[item.item_id]
                self.stats["total_expired"] += 1
                continue

            # Check if item is marked for removal
            if item.metadata.get("removed", False):
                # Remove from lookup
                if item.item_id in self.items:
                    del self.items[item.item_id]
                continue

            # Valid item found
            # Remove from lookup
            if item.item_id in self.items:
                del self.items[item.item_id]

            # Update statistics
            self._update_dequeue_stats(item)

            return item

        return None

    def _update_enqueue_stats(self, item: QueueItem[T]):
        """Update statistics when item is enqueued"""
        self.stats["total_enqueued"] += 1
        self.stats["current_size"] += 1
        self.stats["priority_distribution"][item.priority.value] += 1

    def _update_dequeue_stats(self, item: QueueItem[T]):
        """Update statistics when item is dequeued"""
        self.stats["total_dequeued"] += 1
        self.stats["current_size"] = max(0, self.stats["current_size"] - 1)
        self.stats["priority_distribution"][item.priority.value] = max(
            0, self.stats["priority_distribution"][item.priority.value] - 1
        )

        # Update average wait time
        wait_time = datetime.now() - item.created_at
        current_avg = self.stats["avg_wait_time"]
        total_dequeued = self.stats["total_dequeued"]

        if total_dequeued == 0:
            self.stats["avg_wait_time"] = wait_time
        else:
            self.stats["avg_wait_time"] = (
                current_avg * (total_dequeued - 1) + wait_time
            ) / total_dequeued

    def _notify_waiters(self):
        """Notify waiting tasks that items are available"""
        if self.waiters:
            # Notify one waiter
            waiter = self.waiters.pop(0)
            if not waiter.done():
                waiter.set_result(None)

    def __len__(self) -> int:
        """Get current queue size"""
        return self.stats["current_size"]

    @property
    def is_empty(self) -> bool:
        """Check if queue is empty"""
        return self.stats["current_size"] == 0
