"""Granite client for IBM watsonx.ai integration."""

import asyncio
import hashlib
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
import structlog

from ..config import Settings
from ..cache.redis_cache import RedisCache

logger = structlog.get_logger()


@dataclass
class GraniteResponse:
    """Response from Granite model."""

    content: str
    success: bool
    from_cache: bool = False
    error: Optional[str] = None
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class GraniteClient:
    """Client for IBM Granite-4.0-H-Small via watsonx.ai."""

    def __init__(self, config: Settings, cache: Optional[RedisCache] = None):
        """
        Initialize Granite client.

        Args:
            config: Application settings
            cache: Redis cache instance (optional)
        """
        self.config = config
        self.cache = cache or RedisCache()

        # Lazy import to avoid dependency issues if not using Granite
        self._model = None
        self._model_initialized = False

    def _initialize_model(self):
        """Initialize IBM watsonx.ai model (lazy loading)."""
        if self._model_initialized:
            return

        try:
            from ibm_watsonx_ai.foundation_models import Model
            from ibm_watsonx_ai import Credentials

            if not self.config.granite_api_key or not self.config.granite_project_id:
                raise ValueError(
                    "Granite API key and project ID must be set in configuration"
                )

            credentials = Credentials(
                url=self.config.granite_api_url,
                api_key=self.config.granite_api_key,
            )

            self._model = Model(
                model_id=self.config.granite_model,
                credentials=credentials,
                project_id=self.config.granite_project_id,
                params={
                    "temperature": self.config.granite_temperature,
                    "max_new_tokens": self.config.granite_max_tokens,
                },
            )

            self._model_initialized = True
            logger.info(
                "granite_client_initialized",
                model=self.config.granite_model,
                project_id=self.config.granite_project_id,
            )

        except ImportError as e:
            logger.error(
                "granite_import_error",
                error=str(e),
                message="Install watsonx-ai: pip install ibm-watsonx-ai",
            )
            raise
        except Exception as e:
            logger.error("granite_initialization_error", error=str(e))
            raise

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> GraniteResponse:
        """
        Generate response from Granite model.

        Args:
            prompt: User prompt
            system_prompt: System prompt (prepended to user prompt)
            temperature: Override default temperature
            max_tokens: Override default max tokens

        Returns:
            GraniteResponse with generated content
        """
        self._initialize_model()

        # Build full prompt
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        # Override params if provided
        params = {
            "temperature": temperature or self.config.granite_temperature,
            "max_new_tokens": max_tokens or self.config.granite_max_tokens,
        }

        logger.info(
            "granite_generate_start",
            prompt_length=len(full_prompt),
            params=params,
        )

        try:
            # Call Granite with timeout
            response = await asyncio.wait_for(
                self._generate_async(full_prompt, params),
                timeout=self.config.granite_timeout_seconds,
            )

            logger.info(
                "granite_generate_success",
                response_length=len(response),
            )

            return GraniteResponse(
                content=response,
                success=True,
                metadata={"params": params},
            )

        except asyncio.TimeoutError:
            logger.warning(
                "granite_timeout",
                timeout=self.config.granite_timeout_seconds,
            )

            # Retry once with simplified prompt
            if self.config.granite_max_retries > 0:
                logger.info("granite_retry_with_simplified_prompt")
                simplified_prompt = self._simplify_prompt(full_prompt)

                try:
                    response = await asyncio.wait_for(
                        self._generate_async(simplified_prompt, params),
                        timeout=self.config.granite_timeout_seconds,
                    )

                    logger.info("granite_retry_success")

                    return GraniteResponse(
                        content=response,
                        success=True,
                        metadata={"params": params, "retried": True},
                    )

                except Exception as retry_error:
                    logger.error("granite_retry_failed", error=str(retry_error))
                    return GraniteResponse(
                        content="",
                        success=False,
                        error=f"Timeout after retry: {str(retry_error)}",
                    )

            return GraniteResponse(
                content="",
                success=False,
                error="Timeout and no retries configured",
            )

        except Exception as e:
            logger.error("granite_generate_error", error=str(e))
            return GraniteResponse(
                content="",
                success=False,
                error=str(e),
            )

    async def _generate_async(self, prompt: str, params: Dict[str, Any]) -> str:
        """
        Async wrapper for Granite generation.

        Args:
            prompt: Full prompt
            params: Generation parameters

        Returns:
            Generated text
        """
        # Run in thread pool since watsonx SDK is synchronous
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self._model.generate_text(prompt=prompt, params=params),
        )
        return response

    def _simplify_prompt(self, prompt: str, max_length: int = 2000) -> str:
        """
        Simplify prompt by truncating context.

        Args:
            prompt: Original prompt
            max_length: Maximum prompt length

        Returns:
            Simplified prompt
        """
        if len(prompt) <= max_length:
            return prompt

        # Try to keep system prompt and truncate user content
        lines = prompt.split("\n")

        # Keep first few lines (likely system prompt) and last line (likely query)
        if len(lines) > 10:
            simplified = "\n".join(lines[:5] + ["...(context truncated)..."] + lines[-2:])
            return simplified[:max_length]

        # Simple truncation
        return prompt[:max_length] + "...(truncated)"

    async def generate_with_cache(
        self,
        prompt: str,
        cache_key: str,
        system_prompt: Optional[str] = None,
        ttl: int = 3600,
    ) -> GraniteResponse:
        """
        Generate response with cache check.

        Args:
            prompt: User prompt
            cache_key: Cache key for storing result
            system_prompt: System prompt
            ttl: Cache TTL in seconds

        Returns:
            GraniteResponse (possibly from cache)
        """
        # Check cache
        cached = await self.cache.get(cache_key)
        if cached:
            logger.info("granite_cache_hit", cache_key=cache_key)
            return GraniteResponse(
                content=cached,
                success=True,
                from_cache=True,
            )

        logger.info("granite_cache_miss", cache_key=cache_key)

        # Generate
        response = await self.generate(prompt, system_prompt)

        # Cache successful responses
        if response.success:
            await self.cache.set(cache_key, response.content, ttl=ttl)
            logger.info("granite_cached", cache_key=cache_key, ttl=ttl)

        return response

    @staticmethod
    def generate_cache_key(prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Generate cache key from prompts.

        Args:
            prompt: User prompt
            system_prompt: System prompt

        Returns:
            Cache key (hash)
        """
        content = f"{system_prompt or ''}|||{prompt}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]
