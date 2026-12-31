"""Embedding generation service with caching using Nomic Embed v2."""

import hashlib
from typing import List, Optional
import structlog
from sentence_transformers import SentenceTransformer

from ..config import settings
from ..cache import cache

logger = structlog.get_logger()


class EmbeddingService:
    """Generate embeddings with caching using Nomic Embed v2 (local)."""

    def __init__(self) -> None:
        """Initialize embedding service with Nomic Embed v2."""
        # Load Nomic Embed v2 model
        # This runs locally, no API key needed
        self.model_name = "nomic-ai/nomic-embed-text-v1.5"
        self.client = SentenceTransformer(
            self.model_name,
            trust_remote_code=True
        )
        
        # Nomic Embed v1.5 produces 768-dimensional embeddings
        self.dimension = 768
        
        logger.info(
            "embedding_service_initialized",
            model=self.model_name,
            dimension=self.dimension,
            provider="nomic_local",
        )

    async def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        # Check cache first
        text_hash = self._hash_text(text)
        cached = await cache.get_embedding(text_hash)
        
        if cached:
            logger.debug("embedding_cache_hit", text_hash=text_hash)
            return cached
        
        # Generate embedding using Nomic Embed
        # Add prefix for better retrieval performance
        prefixed_text = f"search_document: {text}"
        embedding = self.client.encode(prefixed_text, convert_to_tensor=False).tolist()
        
        # Cache result
        await cache.set_embedding(text_hash, embedding)
        
        logger.debug("embedding_generated", text_hash=text_hash, dimension=len(embedding))
        
        return embedding

    async def embed_batch(
        self, texts: List[str], batch_size: int = 32
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batches.
        
        Args:
            texts: List of texts to embed
            batch_size: Maximum texts per batch (Nomic works well with 32)
            
        Returns:
            List of embedding vectors
        """
        logger.info("embedding_batch", count=len(texts), batch_size=batch_size)
        
        all_embeddings = []
        cache_hits = 0
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            
            # Check cache for each text
            batch_embeddings = []
            texts_to_generate = []
            text_indices = []
            
            for idx, text in enumerate(batch):
                text_hash = self._hash_text(text)
                cached = await cache.get_embedding(text_hash)
                
                if cached:
                    batch_embeddings.append((idx, cached))
                    cache_hits += 1
                else:
                    texts_to_generate.append(text)
                    text_indices.append(idx)
            
            # Generate embeddings for uncached texts
            if texts_to_generate:
                # Add prefix for better retrieval
                prefixed_texts = [f"search_document: {text}" for text in texts_to_generate]
                new_embeddings = self.client.encode(
                    prefixed_texts,
                    convert_to_tensor=False,
                    show_progress_bar=False
                )
                
                # Convert to list and cache
                for j, (text, embedding) in enumerate(zip(texts_to_generate, new_embeddings)):
                    text_hash = self._hash_text(text)
                    embedding_list = embedding.tolist()
                    await cache.set_embedding(text_hash, embedding_list)
                    batch_embeddings.append((text_indices[j], embedding_list))
            
            # Sort by original index
            batch_embeddings.sort(key=lambda x: x[0])
            all_embeddings.extend([emb for _, emb in batch_embeddings])
        
        logger.info(
            "batch_embedded",
            total=len(texts),
            cache_hits=cache_hits,
        )
        
        return all_embeddings

    def _hash_text(self, text: str) -> str:
        """Generate hash for text caching."""
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    async def embed_with_cache(self, text: str) -> List[float]:
        """Alias for embed_text (for backward compatibility)."""
        return await self.embed_text(text)
    
    def embed_query(self, query: str) -> List[float]:
        """
        Embed a search query (synchronous version for queries).
        Uses 'search_query' prefix for better retrieval.
        
        Args:
            query: Search query text
            
        Returns:
            Embedding vector
        """
        prefixed_query = f"search_query: {query}"
        embedding = self.client.encode(prefixed_query, convert_to_tensor=False).tolist()
        logger.debug("query_embedded", dimension=len(embedding))
        return embedding
