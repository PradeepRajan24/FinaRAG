"""Redis-based KV cache implementation."""

import json
import hashlib
from typing import Any, Optional
from redis.asyncio import Redis, ConnectionPool
import structlog

from ..config import settings

logger = structlog.get_logger()


class RedisCache:
    """Redis cache manager with KV caching support."""

    def __init__(self) -> None:
        """Initialize Redis connection pool."""
        self.pool = ConnectionPool.from_url(
            settings.redis_url,
            max_connections=settings.redis_max_connections,
            decode_responses=True,
        )
        self._redis: Optional[Redis] = None

    async def get_client(self) -> Redis:
        """Get Redis client."""
        if self._redis is None:
            self._redis = Redis(connection_pool=self.pool)
        return self._redis

    async def close(self) -> None:
        """Close Redis connection."""
        if self._redis:
            await self._redis.close()
            await self.pool.disconnect()

    @staticmethod
    def _make_key(prefix: str, identifier: str) -> str:
        """Create cache key."""
        return f"{prefix}:{identifier}"

    @staticmethod
    def _hash_content(content: str) -> str:
        """Hash content for cache key."""
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    async def get_static_prompt(self, prompt_version: str) -> Optional[str]:
        """Get static system prompt from cache."""
        client = await self.get_client()
        key = self._make_key("sys_prompt", prompt_version)
        value = await client.get(key)
        if value:
            logger.info("cache_hit", cache_type="static_prompt", key=key)
        return value

    async def set_static_prompt(self, prompt_version: str, prompt: str) -> None:
        """Set static system prompt (no TTL)."""
        client = await self.get_client()
        key = self._make_key("sys_prompt", prompt_version)
        await client.set(key, prompt)
        logger.info("cache_set", cache_type="static_prompt", key=key)

    async def get_planner_output(self, user_id: str, query_hash: str) -> Optional[dict]:
        """Get cached planner output."""
        client = await self.get_client()
        key = self._make_key("planner", f"{user_id}:{query_hash}")
        value = await client.get(key)
        if value:
            logger.info("cache_hit", cache_type="planner", key=key)
            return json.loads(value)
        return None

    async def set_planner_output(
        self, user_id: str, query_hash: str, plan: dict
    ) -> None:
        """Set planner output with TTL."""
        client = await self.get_client()
        key = self._make_key("planner", f"{user_id}:{query_hash}")
        await client.setex(
            key,
            settings.cache_planner_ttl,
            json.dumps(plan),
        )
        logger.info("cache_set", cache_type="planner", key=key)

    async def get_retrieval_context(self, docids_hash: str) -> Optional[list]:
        """Get cached retrieval context."""
        client = await self.get_client()
        key = self._make_key("ctx", docids_hash)
        value = await client.get(key)
        if value:
            logger.info("cache_hit", cache_type="retrieval_context", key=key)
            return json.loads(value)
        return None

    async def set_retrieval_context(
        self, docids_hash: str, chunks: list
    ) -> None:
        """Set retrieval context with TTL."""
        client = await self.get_client()
        key = self._make_key("ctx", docids_hash)
        await client.setex(
            key,
            settings.cache_retrieval_context_ttl,
            json.dumps(chunks),
        )
        logger.info("cache_set", cache_type="retrieval_context", key=key)

    async def get_embedding(self, query_hash: str) -> Optional[list]:
        """Get cached embedding vector."""
        client = await self.get_client()
        key = self._make_key("embed", query_hash)
        value = await client.get(key)
        if value:
            logger.info("cache_hit", cache_type="embedding", key=key)
            return json.loads(value)
        return None

    async def set_embedding(self, query_hash: str, embedding: list) -> None:
        """Set embedding vector with TTL."""
        client = await self.get_client()
        key = self._make_key("embed", query_hash)
        await client.setex(
            key,
            settings.cache_embedding_ttl,
            json.dumps(embedding),
        )
        logger.info("cache_set", cache_type="embedding", key=key)

    async def get_agent_step(
        self, session_id: str, step_number: int
    ) -> Optional[dict]:
        """Get cached agent step."""
        client = await self.get_client()
        key = self._make_key("agent", f"{session_id}:step:{step_number}")
        value = await client.get(key)
        if value:
            logger.info("cache_hit", cache_type="agent_step", key=key)
            return json.loads(value)
        return None

    async def set_agent_step(
        self, session_id: str, step_number: int, step_data: dict, ttl: int
    ) -> None:
        """Set agent step with custom TTL."""
        client = await self.get_client()
        key = self._make_key("agent", f"{session_id}:step:{step_number}")
        await client.setex(key, ttl, json.dumps(step_data))
        logger.info("cache_set", cache_type="agent_step", key=key)

    async def get_verification(self, report_id: str) -> Optional[dict]:
        """Get cached verification result."""
        client = await self.get_client()
        key = self._make_key("verify", report_id)
        value = await client.get(key)
        if value:
            logger.info("cache_hit", cache_type="verification", key=key)
            return json.loads(value)
        return None

    async def set_verification(self, report_id: str, result: dict) -> None:
        """Set verification result with TTL."""
        client = await self.get_client()
        key = self._make_key("verify", report_id)
        await client.setex(
            key,
            settings.cache_verification_ttl,
            json.dumps(result),
        )
        logger.info("cache_set", cache_type="verification", key=key)

    async def invalidate_pattern(self, pattern: str) -> int:
        """Invalidate all keys matching pattern."""
        client = await self.get_client()
        keys = []
        async for key in client.scan_iter(match=pattern):
            keys.append(key)
        if keys:
            deleted = await client.delete(*keys)
            logger.info("cache_invalidate", pattern=pattern, count=deleted)
            return deleted
        return 0


# Global cache instance
cache = RedisCache()
