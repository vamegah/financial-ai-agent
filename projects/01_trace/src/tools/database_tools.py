"""
Database tools and utilities for TRACE system.
"""

from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
import asyncio
import aiopg
from aiopg import Pool
from sqlalchemy import text
import redis
import json
import logging
from decimal import Decimal
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class DatabaseConfig:
    """Database configuration"""

    host: str
    port: int
    database: str
    username: str
    password: str
    min_pool_size: int = 5
    max_pool_size: int = 20
    timeout: int = 30


class DatabaseManager:
    """Manages database connections and operations"""

    def __init__(self, config: DatabaseConfig):
        self.config = config
        self.pool: Optional[Pool] = None
        self.redis_client: Optional[redis.Redis] = None

    async def initialize(self):
        """Initialize database connections"""
        await self._init_postgres()
        await self._init_redis()

    async def _init_postgres(self):
        """Initialize PostgreSQL connection pool"""
        dsn = (
            f"dbname={self.config.database} user={self.config.username} "
            f"password={self.config.password} host={self.config.host} "
            f"port={self.config.port}"
        )

        try:
            self.pool = await aiopg.create_pool(
                dsn,
                minsize=self.config.min_pool_size,
                maxsize=self.config.max_pool_size,
                timeout=self.config.timeout,
            )
            logger.info("PostgreSQL connection pool initialized")
        except Exception as e:
            logger.error(f"Failed to initialize PostgreSQL: {str(e)}")
            raise

    async def _init_redis(self):
        """Initialize Redis connection"""
        try:
            self.redis_client = redis.Redis(
                host=self.config.host,
                port=6379,  # Default Redis port
                password=(
                    self.config.password
                    if hasattr(self.config, "redis_password")
                    else None
                ),
                decode_responses=True,
            )
            # Test connection
            self.redis_client.ping()
            logger.info("Redis connection initialized")
        except Exception as e:
            logger.error(f"Failed to initialize Redis: {str(e)}")
            self.redis_client = None

    async def execute_query(self, query: str, params: Tuple = None) -> List[Dict]:
        """Execute a SQL query"""
        if not self.pool:
            raise ConnectionError("Database not initialized")

        async with self.pool.acquire() as conn:
            async with conn.cursor() as cursor:
                await cursor.execute(query, params or ())

                if cursor.description:
                    columns = [desc[0] for desc in cursor.description]
                    rows = await cursor.fetchall()
                    return [dict(zip(columns, row)) for row in rows]
                else:
                    return []

    async def execute_transaction(self, queries: List[Tuple[str, Tuple]]) -> bool:
        """Execute multiple queries in a transaction"""
        if not self.pool:
            raise ConnectionError("Database not initialized")

        async with self.pool.acquire() as conn:
            async with conn.cursor() as cursor:
                try:
                    await conn.begin()

                    for query, params in queries:
                        await cursor.execute(query, params)

                    await conn.commit()
                    return True
                except Exception as e:
                    await conn.rollback()
                    logger.error(f"Transaction failed: {str(e)}")
                    raise

    async def cache_get(self, key: str) -> Optional[Any]:
        """Get value from Redis cache"""
        if not self.redis_client:
            return None

        try:
            value = self.redis_client.get(key)
            if value:
                return json.loads(value)
        except Exception as e:
            logger.warning(f"Cache get failed for key {key}: {str(e)}")

        return None

    async def cache_set(self, key: str, value: Any, ttl: int = 300) -> bool:
        """Set value in Redis cache with TTL"""
        if not self.redis_client:
            return False

        try:
            self.redis_client.setex(key, ttl, json.dumps(value, default=str))
            return True
        except Exception as e:
            logger.warning(f"Cache set failed for key {key}: {str(e)}")
            return False

    async def close(self):
        """Close all database connections"""
        if self.pool:
            self.pool.close()
            await self.pool.wait_closed()
            logger.info("PostgreSQL connection pool closed")

        if self.redis_client:
            self.redis_client.close()
            logger.info("Redis connection closed")


class TransactionDatabase:
    """Transaction-specific database operations"""

    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager

    async def get_transaction_by_id(self, transaction_id: str) -> Optional[Dict]:
        """Get transaction by ID"""
        query = """
            SELECT * FROM transactions 
            WHERE transaction_id = %s
            AND status != 'deleted'
        """

        result = await self.db.execute_query(query, (transaction_id,))
        return result[0] if result else None

    async def get_customer_transactions(
        self, customer_id: str, days: int = 90, limit: int = 100
    ) -> List[Dict]:
        """Get recent transactions for a customer"""
        cache_key = f"customer_tx:{customer_id}:{days}:{limit}"

        # Try cache first
        cached = await self.db.cache_get(cache_key)
        if cached:
            return cached

        cutoff_date = datetime.utcnow() - timedelta(days=days)

        query = """
            SELECT * FROM transactions 
            WHERE (sender_id = %s OR recipient_id = %s)
            AND timestamp >= %s
            AND status = 'completed'
            ORDER BY timestamp DESC
            LIMIT %s
        """

        result = await self.db.execute_query(
            query, (customer_id, customer_id, cutoff_date, limit)
        )

        # Cache result
        await self.db.cache_set(cache_key, result, ttl=300)

        return result

    async def get_transaction_statistics(
        self, customer_id: str, days: int = 90
    ) -> Dict[str, Any]:
        """Get transaction statistics for a customer"""
        cache_key = f"tx_stats:{customer_id}:{days}"

        cached = await self.db.cache_get(cache_key)
        if cached:
            return cached

        cutoff_date = datetime.utcnow() - timedelta(days=days)

        query = """
            SELECT 
                COUNT(*) as total_transactions,
                SUM(CASE WHEN sender_id = %s THEN amount ELSE 0 END) as total_sent,
                SUM(CASE WHEN recipient_id = %s THEN amount ELSE 0 END) as total_received,
                AVG(amount) as average_amount,
                MAX(amount) as max_amount,
                MIN(amount) as min_amount,
                COUNT(DISTINCT CASE WHEN sender_id = %s THEN recipient_country END) as unique_countries_sent,
                COUNT(DISTINCT CASE WHEN recipient_id = %s THEN sender_country END) as unique_countries_received
            FROM transactions 
            WHERE (sender_id = %s OR recipient_id = %s)
            AND timestamp >= %s
            AND status = 'completed'
        """

        result = await self.db.execute_query(
            query,
            (
                customer_id,
                customer_id,
                customer_id,
                customer_id,
                customer_id,
                customer_id,
                cutoff_date,
            ),
        )

        stats = result[0] if result else {}

        # Calculate additional metrics
        if stats:
            stats["velocity_24h"] = await self._calculate_velocity(
                customer_id, hours=24
            )
            stats["velocity_7d"] = await self._calculate_velocity(
                customer_id, hours=168
            )
            stats["behavioral_pattern"] = await self._analyze_behavioral_pattern(
                customer_id
            )

        await self.db.cache_set(cache_key, stats, ttl=600)

        return stats

    async def _calculate_velocity(self, customer_id: str, hours: int) -> float:
        """Calculate transaction velocity"""
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)

        query = """
            SELECT COUNT(*) as count, SUM(amount) as volume
            FROM transactions 
            WHERE (sender_id = %s OR recipient_id = %s)
            AND timestamp >= %s
        """

        result = await self.db.execute_query(
            query, (customer_id, customer_id, cutoff_time)
        )

        if result and result[0]["count"] > 0:
            return result[0]["volume"] / result[0]["count"]

        return 0.0

    async def _analyze_behavioral_pattern(self, customer_id: str) -> Dict[str, Any]:
        """Analyze customer transaction patterns"""
        query = """
            SELECT 
                EXTRACT(HOUR FROM timestamp) as hour_of_day,
                EXTRACT(DOW FROM timestamp) as day_of_week,
                COUNT(*) as frequency,
                AVG(amount) as avg_amount,
                transaction_type
            FROM transactions 
            WHERE (sender_id = %s OR recipient_id = %s)
            AND timestamp >= NOW() - INTERVAL '90 days'
            GROUP BY hour_of_day, day_of_week, transaction_type
            ORDER BY frequency DESC
        """

        result = await self.db.execute_query(query, (customer_id, customer_id))

        patterns = {
            "peak_hours": [],
            "common_days": [],
            "preferred_types": [],
            "anomalies": [],
        }

        for row in result[:5]:  # Top 5 patterns
            if row["frequency"] > 10:  # Significant pattern
                patterns["preferred_types"].append(
                    {
                        "type": row["transaction_type"],
                        "frequency": row["frequency"],
                        "avg_amount": float(row["avg_amount"]),
                    }
                )

        return patterns

    async def store_risk_assessment(
        self,
        transaction_id: str,
        assessment: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Store risk assessment in database"""
        query = """
            INSERT INTO risk_assessments 
            (transaction_id, assessment_data, metadata, created_at)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (transaction_id) 
            DO UPDATE SET 
                assessment_data = EXCLUDED.assessment_data,
                metadata = EXCLUDED.metadata,
                updated_at = NOW()
        """

        try:
            await self.db.execute_query(
                query,
                (
                    transaction_id,
                    json.dumps(assessment),
                    json.dumps(metadata or {}),
                    datetime.utcnow(),
                ),
            )
            return True
        except Exception as e:
            logger.error(f"Failed to store risk assessment: {str(e)}")
            return False


class SanctionsDatabase:
    """Sanctions and watchlist database operations"""

    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager

    async def search_sanctions(
        self, name: str, country: Optional[str] = None, threshold: float = 0.7
    ) -> List[Dict]:
        """Search for entity in sanctions lists with fuzzy matching"""
        cache_key = f"sanctions:{name}:{country}:{threshold}"

        cached = await self.db.cache_get(cache_key)
        if cached:
            return cached

        query = """
            SELECT 
                s.id,
                s.entity_name,
                s.entity_type,
                s.country,
                s.sanctions_list,
                s.reason,
                s.effective_date,
                s.expiration_date,
                s.match_score,
                s.aliases,
                s.source_url
            FROM sanctions s
            WHERE 
                (s.entity_name % %s OR %s = ANY(s.aliases))
                AND (s.country = %s OR %s IS NULL)
                AND (s.expiration_date IS NULL OR s.expiration_date > NOW())
                AND s.match_score >= %s
            ORDER BY s.match_score DESC
            LIMIT 20
        """

        result = await self.db.execute_query(
            query, (name, name, country, country, threshold)
        )

        # Enhance with fuzzy matching scores
        enhanced_results = []
        for row in result:
            enhanced_row = dict(row)
            enhanced_row["confidence"] = await self._calculate_confidence(row, name)
            enhanced_results.append(enhanced_row)

        await self.db.cache_set(cache_key, enhanced_results, ttl=3600)

        return enhanced_results

    async def _calculate_confidence(self, sanction: Dict, search_name: str) -> float:
        """Calculate match confidence"""
        import difflib

        # Exact match
        if sanction["entity_name"].lower() == search_name.lower():
            return 1.0

        # Check aliases
        aliases = sanction.get("aliases", [])
        for alias in aliases:
            if alias.lower() == search_name.lower():
                return 0.95

        # Fuzzy matching
        similarity = difflib.SequenceMatcher(
            None, sanction["entity_name"].lower(), search_name.lower()
        ).ratio()

        # Adjust with match_score from database
        base_score = sanction.get("match_score", 0.5)
        adjusted_score = (similarity + base_score) / 2

        return min(adjusted_score, 1.0)

    async def check_country_risk(self, country_code: str) -> Dict[str, Any]:
        """Check country risk level"""
        cache_key = f"country_risk:{country_code}"

        cached = await self.db.cache_get(cache_key)
        if cached:
            return cached

        query = """
            SELECT 
                c.country_code,
                c.country_name,
                c.risk_level,
                c.risk_factors,
                c.sanctions_regime,
                c.fatf_status,
                c.transparency_index,
                c.corruption_index,
                c.last_updated
            FROM country_risk c
            WHERE c.country_code = %s
        """

        result = await self.db.execute_query(query, (country_code,))

        country_data = (
            result[0]
            if result
            else {
                "country_code": country_code,
                "risk_level": "medium",
                "risk_factors": [],
                "sanctions_regime": "none",
            }
        )

        await self.db.cache_set(cache_key, country_data, ttl=86400)

        return country_data

    async def get_pep_status(
        self, name: str, country: Optional[str] = None, position: Optional[str] = None
    ) -> Dict[str, Any]:
        """Check Politically Exposed Person status"""
        cache_key = f"pep:{name}:{country}:{position}"

        cached = await self.db.cache_get(cache_key)
        if cached:
            return cached

        query = """
            SELECT 
                p.id,
                p.full_name,
                p.position,
                p.country,
                p.pep_level,
                p.risk_score,
                p.associates,
                p.source,
                p.effective_date,
                p.expiration_date
            FROM pep_database p
            WHERE 
                (p.full_name % %s OR %s = ANY(p.aliases))
                AND (p.country = %s OR %s IS NULL)
                AND (p.position ILIKE %s OR %s IS NULL)
                AND (p.expiration_date IS NULL OR p.expiration_date > NOW())
            ORDER BY p.risk_score DESC
            LIMIT 10
        """

        result = await self.db.execute_query(
            query,
            (
                name,
                name,
                country,
                country,
                f"%{position}%" if position else None,
                position,
            ),
        )

        pep_data = {
            "is_pep": len(result) > 0,
            "matches": result,
            "highest_risk": (
                max([r.get("risk_score", 0) for r in result]) if result else 0
            ),
            "confidence": 0.8 if result else 0.95,  # Confidence in negative result
        }

        await self.db.cache_set(cache_key, pep_data, ttl=86400)

        return pep_data


class CustomerDatabase:
    """Customer information and risk database"""

    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager

    async def get_customer_profile(self, customer_id: str) -> Optional[Dict]:
        """Get complete customer profile"""
        cache_key = f"customer:{customer_id}:profile"

        cached = await self.db.cache_get(cache_key)
        if cached:
            return cached

        # Get basic customer info
        query = """
            SELECT 
                c.customer_id,
                c.customer_type,
                c.full_name,
                c.date_of_birth,
                c.nationality,
                c.country_of_residence,
                c.occupation,
                c.industry,
                c.annual_income,
                c.net_worth,
                c.risk_score,
                c.kyc_status,
                c.kyc_date,
                c.pep_status,
                c.adverse_media_flag,
                c.created_at,
                c.last_updated
            FROM customers c
            WHERE c.customer_id = %s
        """

        result = await self.db.execute_query(query, (customer_id,))

        if not result:
            return None

        customer = result[0]

        # Get related entities
        customer["accounts"] = await self.get_customer_accounts(customer_id)
        customer["related_parties"] = await self.get_related_parties(customer_id)
        customer["risk_history"] = await self.get_risk_history(customer_id)

        await self.db.cache_set(cache_key, customer, ttl=300)

        return customer

    async def get_customer_accounts(self, customer_id: str) -> List[Dict]:
        """Get all accounts for a customer"""
        query = """
            SELECT 
                a.account_id,
                a.account_type,
                a.currency,
                a.balance,
                a.opening_date,
                a.status,
                a.limit_amount,
                a.overdraft_limit
            FROM accounts a
            WHERE a.customer_id = %s
            AND a.status = 'active'
        """

        return await self.db.execute_query(query, (customer_id,))

    async def get_related_parties(self, customer_id: str) -> List[Dict]:
        """Get related parties for a customer"""
        query = """
            SELECT 
                rp.related_party_id,
                rp.relationship_type,
                rp.full_name,
                rp.customer_id as related_customer_id,
                rp.risk_score,
                rp.pep_status
            FROM related_parties rp
            WHERE rp.customer_id = %s
        """

        return await self.db.execute_query(query, (customer_id,))

    async def get_risk_history(self, customer_id: str, limit: int = 10) -> List[Dict]:
        """Get risk score history for a customer"""
        query = """
            SELECT 
                rh.risk_score,
                rh.reason,
                rh.assessed_by,
                rh.assessed_at
            FROM risk_history rh
            WHERE rh.customer_id = %s
            ORDER BY rh.assessed_at DESC
            LIMIT %s
        """

        return await self.db.execute_query(query, (customer_id, limit))

    async def update_customer_risk(
        self,
        customer_id: str,
        new_risk_score: float,
        reason: str,
        assessed_by: str = "system",
    ) -> bool:
        """Update customer risk score"""

        # Update current risk score
        update_query = """
            UPDATE customers 
            SET risk_score = %s, last_updated = NOW()
            WHERE customer_id = %s
        """

        # Insert into history
        history_query = """
            INSERT INTO risk_history 
            (customer_id, risk_score, reason, assessed_by, assessed_at)
            VALUES (%s, %s, %s, %s, %s)
        """

        try:
            await self.db.execute_transaction(
                [
                    (update_query, (new_risk_score, customer_id)),
                    (
                        history_query,
                        (
                            customer_id,
                            new_risk_score,
                            reason,
                            assessed_by,
                            datetime.utcnow(),
                        ),
                    ),
                ]
            )

            # Clear cache
            cache_key = f"customer:{customer_id}:profile"
            await self.db.cache_set(cache_key, None, ttl=1)

            return True
        except Exception as e:
            logger.error(f"Failed to update customer risk: {str(e)}")
            return False
