"""Configuration management using Pydantic settings."""

from typing import Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # API Configuration
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    api_workers: int = Field(default=4, description="Number of API workers")
    environment: str = Field(default="development", description="Environment name")

    # Database
    database_url: str = Field(..., description="PostgreSQL connection URL")
    database_pool_size: int = Field(default=20, description="Database connection pool size")
    database_max_overflow: int = Field(default=10, description="Max overflow connections")

    # Redis
    redis_url: str = Field(..., description="Redis connection URL")
    redis_max_connections: int = Field(default=50, description="Max Redis connections")

    # S3 (Optional - for document storage)
    enable_s3_storage: bool = Field(default=False, description="Enable S3 storage")
    aws_access_key_id: Optional[str] = Field(default=None, description="AWS access key")
    aws_secret_access_key: Optional[str] = Field(default=None, description="AWS secret key")
    aws_region: str = Field(default="us-east-1", description="AWS region")
    s3_bucket_name: Optional[str] = Field(default=None, description="S3 bucket for documents")
    s3_endpoint_url: Optional[str] = Field(default=None, description="Custom S3 endpoint")

    # FAISS (Local vector store)
    faiss_index_path: str = Field(default="./data/faiss_index", description="FAISS index path")
    faiss_dimension: int = Field(default=768, description="Embedding dimension (Nomic Embed v1.5)")

    # OpenAI (Optional - not used if using Nomic embeddings)
    openai_api_key: Optional[str] = Field(default=None, description="OpenAI API key (optional)")
    openai_org_id: Optional[str] = Field(default=None, description="OpenAI organization ID")

    # Granite Configuration (Direct API)
    granite_api_url: str = Field(
        default="http://localhost:11434",
        description="Granite API endpoint URL (e.g., Ollama, vLLM, or IBM endpoint)"
    )
    granite_api_key: Optional[str] = Field(default=None, description="API key if required")
    granite_model: str = Field(
        default="granite",
        description="Granite model identifier"
    )
    granite_temperature: float = Field(default=0.0, description="Granite temperature (deterministic)")
    granite_max_tokens: int = Field(default=2048, description="Granite max output tokens")
    granite_timeout_seconds: int = Field(default=30, description="Granite API timeout")
    granite_max_retries: int = Field(default=1, description="Granite max retry attempts")

    # LLM Models
    task_decomposer_model: str = Field(
        default="ibm/granite-4.0-h-small", description="Model for task decomposition"
    )
    agentic_reasoner_model: str = Field(
        default="ibm/granite-4.0-h-small", description="Model for agentic reasoning"
    )
    verifier_model: str = Field(
        default="ibm/granite-4.0-h-small", description="Model for verification"
    )
    embedding_model: str = Field(
        default="nomic-ai/nomic-embed-text-v1.5", description="Embedding model (Nomic Embed v1.5 - local)"
    )

    # Cache TTLs (seconds)
    cache_static_prompt_ttl: int = Field(default=0, description="Static prompt cache TTL")
    cache_planner_ttl: int = Field(default=43200, description="Planner cache TTL (12h)")
    cache_retrieval_context_ttl: int = Field(
        default=86400, description="Retrieval context cache TTL (24h)"
    )
    cache_embedding_ttl: int = Field(default=3600, description="Embedding cache TTL (1h)")
    cache_verification_ttl: int = Field(
        default=3600, description="Verification cache TTL (1h)"
    )

    # Document Processing
    max_chunk_size: int = Field(default=500, description="Maximum chunk size in tokens")
    min_chunk_size: int = Field(default=300, description="Minimum chunk size in tokens")
    chunk_overlap: int = Field(default=50, description="Chunk overlap in tokens")
    max_retrieval_chunks: int = Field(default=8, description="Max chunks to retrieve")

    # Verification
    verification_delta_threshold: float = Field(
        default=0.015, description="Verification delta threshold (1.5%)"
    )
    min_source_ids_per_claim: int = Field(
        default=1, description="Minimum source IDs per claim"
    )

    # Performance
    max_concurrent_tasks: int = Field(default=10, description="Max concurrent tasks")
    request_timeout: int = Field(default=300, description="Request timeout in seconds")
    celery_broker_url: str = Field(..., description="Celery broker URL")
    celery_result_backend: str = Field(..., description="Celery result backend URL")

    # Monitoring
    log_level: str = Field(default="INFO", description="Logging level")
    sentry_dsn: Optional[str] = Field(default=None, description="Sentry DSN for error tracking")

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Validate log level."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        v_upper = v.upper()
        if v_upper not in valid_levels:
            raise ValueError(f"log_level must be one of {valid_levels}")
        return v_upper

    @property
    def is_production(self) -> bool:
        """Check if running in production."""
        return self.environment.lower() == "production"

    @property
    def is_development(self) -> bool:
        """Check if running in development."""
        return self.environment.lower() == "development"


# Global settings instance
settings = Settings()
