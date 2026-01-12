# src/memory/long_term_memory.py
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import json
from sqlalchemy import (
    create_engine,
    Column,
    String,
    Text,
    DateTime,
    JSON,
    Integer,
    Float,
    Boolean,
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.sql import func
import uuid

Base = declarative_base()


class LongTermMemoryRecord(Base):
    """Database model for long-term memory"""

    __tablename__ = "agent_memory"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String, index=True, nullable=False)
    agent_id = Column(String, index=True, nullable=False)
    memory_type = Column(
        String, nullable=False
    )  # "preference", "knowledge", "interaction"
    key = Column(String, index=True, nullable=False)
    value = Column(Text)  # JSON serialized value
    meta = Column(JSON, default=dict)

    # Timestamps
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    accessed_at = Column(DateTime, default=func.now())

    # Usage tracking
    access_count = Column(Integer, default=0)
    importance_score = Column(Float, default=1.0)
    is_active = Column(Boolean, default=True)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "agent_id": self.agent_id,
            "memory_type": self.memory_type,
            "key": self.key,
            "value": json.loads(self.value) if self.value else None,
            "metadata": self.meta,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "accessed_at": self.accessed_at.isoformat() if self.accessed_at else None,
            "access_count": self.access_count,
            "importance_score": self.importance_score,
            "is_active": self.is_active,
        }


class LongTermMemory:
    """Long-term memory using PostgreSQL"""

    def __init__(self, database_url: str):
        self.database_url = database_url
        self.engine = None
        self.SessionLocal = None

    async def initialize(self) -> None:
        """Initialize database connection"""
        try:
            self.engine = create_engine(
                self.database_url, pool_pre_ping=True, pool_recycle=3600
            )

            # Create tables
            Base.metadata.create_all(bind=self.engine)

            self.SessionLocal = sessionmaker(
                autocommit=False, autoflush=False, bind=self.engine
            )

            print(f"[OK] Database connected: {self.database_url}")

        except Exception as e:
            print(f"[ERROR] Database connection failed: {e}")
            raise

    async def store(
        self,
        user_id: str,
        agent_id: str,
        memory_type: str,
        key: str,
        value: Any,
        metadata: Optional[Dict[str, Any]] = None,
        importance_score: float = 1.0,
    ) -> str:
        """Store a long-term memory record"""
        session = self.SessionLocal()

        try:
            # Check if record exists
            existing = (
                session.query(LongTermMemoryRecord)
                .filter_by(user_id=user_id, agent_id=agent_id, key=key, is_active=True)
                .first()
            )

            if existing:
                # Update existing record
                existing.value = json.dumps(value)
                existing.meta = metadata or {}
                existing.importance_score = importance_score
                existing.updated_at = datetime.now()
                memory_id = existing.id
            else:
                # Create new record
                record = LongTermMemoryRecord(
                    user_id=user_id,
                    agent_id=agent_id,
                    memory_type=memory_type,
                    key=key,
                    value=json.dumps(value),
                    meta=metadata or {},
                    importance_score=importance_score,
                )
                session.add(record)
                memory_id = record.id

            session.commit()
            return memory_id

        except Exception as e:
            session.rollback()
            print(f"Error storing long-term memory: {e}")
            raise

        finally:
            session.close()

    async def retrieve(
        self, user_id: str, agent_id: str, key: str
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a long-term memory record"""
        session = self.SessionLocal()

        try:
            record = (
                session.query(LongTermMemoryRecord)
                .filter_by(user_id=user_id, agent_id=agent_id, key=key, is_active=True)
                .first()
            )

            if record:
                # Update access tracking
                record.access_count += 1
                record.accessed_at = datetime.now()
                session.commit()

                return record.to_dict()

            return None

        except Exception as e:
            print(f"Error retrieving long-term memory: {e}")
            return None

        finally:
            session.close()

    async def search(
        self,
        user_id: str,
        agent_id: str,
        memory_type: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 10,
        min_importance: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Search for long-term memory records"""
        session = self.SessionLocal()

        try:
            query_builder = session.query(LongTermMemoryRecord).filter_by(
                user_id=user_id, agent_id=agent_id, is_active=True
            )

            if memory_type:
                query_builder = query_builder.filter_by(memory_type=memory_type)

            if query:
                query_builder = query_builder.filter(
                    LongTermMemoryRecord.key.ilike(f"%{query}%")
                    | LongTermMemoryRecord.value.ilike(f"%{query}%")
                )

            query_builder = query_builder.filter(
                LongTermMemoryRecord.importance_score >= min_importance
            )

            # Order by importance and recency
            records = (
                query_builder.order_by(
                    LongTermMemoryRecord.importance_score.desc(),
                    LongTermMemoryRecord.accessed_at.desc(),
                )
                .limit(limit)
                .all()
            )

            return [record.to_dict() for record in records]

        except Exception as e:
            print(f"Error searching long-term memory: {e}")
            return []

        finally:
            session.close()

    async def get_user_preferences(self, user_id: str, agent_id: str) -> Dict[str, Any]:
        """Get user preferences from memory"""
        preferences = await self.search(
            user_id=user_id,
            agent_id=agent_id,
            memory_type="preference",
            min_importance=0.5,
        )

        # Combine preferences
        combined = {}
        for pref in preferences:
            if pref["value"]:
                combined.update(pref["value"])

        return combined

    async def store_conversation_summary(
        self,
        user_id: str,
        agent_id: str,
        conversation_id: str,
        summary: str,
        key_topics: List[str],
        sentiment: Optional[str] = None,
    ) -> str:
        """Store conversation summary in long-term memory"""

        memory_data = {
            "conversation_id": conversation_id,
            "summary": summary,
            "key_topics": key_topics,
            "sentiment": sentiment,
            "timestamp": datetime.now().isoformat(),
        }

        return await self.store(
            user_id=user_id,
            agent_id=agent_id,
            memory_type="interaction",
            key=f"conversation_summary:{conversation_id}",
            value=memory_data,
            importance_score=0.7,
        )

    async def update_importance(self, memory_id: str, importance_score: float) -> bool:
        """Update importance score of a memory"""
        session = self.SessionLocal()

        try:
            record = session.query(LongTermMemoryRecord).filter_by(id=memory_id).first()

            if record:
                record.importance_score = max(0.0, min(1.0, importance_score))
                session.commit()
                return True

            return False

        except Exception as e:
            session.rollback()
            print(f"Error updating importance: {e}")
            return False

        finally:
            session.close()

    async def archive(self, memory_id: str) -> bool:
        """Archive (soft delete) a memory"""
        session = self.SessionLocal()

        try:
            record = session.query(LongTermMemoryRecord).filter_by(id=memory_id).first()

            if record:
                record.is_active = False
                session.commit()
                return True

            return False

        except Exception as e:
            session.rollback()
            print(f"Error archiving memory: {e}")
            return False

        finally:
            session.close()

    async def get_statistics(
        self, user_id: Optional[str] = None, agent_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Get memory statistics"""
        session = self.SessionLocal()

        try:
            query = session.query(LongTermMemoryRecord)

            if user_id:
                query = query.filter_by(user_id=user_id)
            if agent_id:
                query = query.filter_by(agent_id=agent_id)

            total = query.count()
            active = query.filter_by(is_active=True).count()

            # Count by type
            type_counts = {}
            for record_type in ["preference", "knowledge", "interaction"]:
                count = query.filter_by(memory_type=record_type, is_active=True).count()
                type_counts[record_type] = count

            # Average importance
            avg_importance = (
                session.query(func.avg(LongTermMemoryRecord.importance_score))
                .filter_by(is_active=True)
                .scalar()
                or 0.0
            )

            return {
                "total_memories": total,
                "active_memories": active,
                "archived_memories": total - active,
                "memory_type_counts": type_counts,
                "average_importance": float(avg_importance),
                "database_url": self.database_url,
            }

        except Exception as e:
            print(f"Error getting statistics: {e}")
            return {"error": str(e)}

        finally:
            session.close()

    async def cleanup_old_memories(
        self, max_age_days: int = 365, min_importance: float = 0.1
    ) -> int:
        """Archive old, unimportant memories"""
        session = self.SessionLocal()

        try:
            cutoff_date = datetime.now() - timedelta(days=max_age_days)

            records_to_archive = (
                session.query(LongTermMemoryRecord)
                .filter(
                    LongTermMemoryRecord.created_at < cutoff_date,
                    LongTermMemoryRecord.importance_score < min_importance,
                    LongTermMemoryRecord.is_active == True,
                )
                .all()
            )

            count = 0
            for record in records_to_archive:
                record.is_active = False
                count += 1

            session.commit()
            return count

        except Exception as e:
            session.rollback()
            print(f"Error cleaning up old memories: {e}")
            return 0

        finally:
            session.close()

    async def cleanup(self) -> None:
        """Cleanup database connections"""
        if self.engine:
            self.engine.dispose()
