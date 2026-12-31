"""Hybrid retriever combining vector and keyword search."""

import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import structlog

from .embeddings import EmbeddingService
from .vector_store import VectorStore
from ..cache import cache
from ..schemas import RetrievedChunk

logger = structlog.get_logger()


@dataclass
class SearchResult:
    """Search result with scoring."""

    chunk_id: str
    doc_id: str
    text: str
    page: int
    type: str
    vector_score: float
    keyword_score: float
    final_score: float
    metadata: Dict[str, Any]


class HybridRetriever:
    """Hybrid retrieval combining vector similarity and keyword matching."""

    def __init__(
        self,
        vector_weight: float = 0.7,
        keyword_weight: float = 0.2,
        recency_weight: float = 0.1,
    ) -> None:
        """
        Initialize hybrid retriever.
        
        Args:
            vector_weight: Weight for vector similarity score
            keyword_weight: Weight for keyword match score
            recency_weight: Weight for recency boost
        """
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight
        self.recency_weight = recency_weight
        
        logger.info(
            "hybrid_retriever_initialized",
            vector_weight=vector_weight,
            keyword_weight=keyword_weight,
            recency_weight=recency_weight,
        )

    async def retrieve(
        self,
        query: str,
        k: int = 8,
        filters: Optional[Dict[str, Any]] = None,
        boost_keywords: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        """
        Retrieve relevant chunks using hybrid search.
        
        Args:
            query: Search query
            k: Number of results to return
            filters: Metadata filters (company, fiscal_quarter, etc.)
            boost_keywords: Keywords to boost in scoring
            
        Returns:
            List of retrieved chunks
        """
        logger.info("hybrid_retrieval", query=query[:100], k=k, filters=filters)
        
        # Check cache first
        cache_key = self._generate_cache_key(query, k, filters)
        cached_results = await cache.get_retrieval_context(cache_key)
        
        if cached_results:
            logger.info("retrieval_cache_hit", cache_key=cache_key)
            return [RetrievedChunk(**r) for r in cached_results]
        
        # 1. Vector search
        query_embedding = await self.embedding_service.embed_text(query)
        vector_results = await self.vector_store.search(
            query_embedding=query_embedding,
            k=k * 3,  # Get more for re-ranking
            filters=filters,
        )
        
        # 2. Extract keywords from query
        keywords = self._extract_keywords(query)
        if boost_keywords:
            keywords.extend(boost_keywords)
        
        # 3. Score and re-rank results
        scored_results = await self._score_results(
            vector_results, keywords, query
        )
        
        # 4. Take top k
        top_results = scored_results[:k]
        
        # 5. Convert to RetrievedChunk format
        chunks = await self._format_results(top_results)
        
        # Cache results
        await cache.set_retrieval_context(
            cache_key,
            [chunk.dict() for chunk in chunks],
        )
        
        logger.info(
            "retrieval_complete",
            query=query[:50],
            results=len(chunks),
            avg_score=sum(r.final_score for r in scored_results[:k]) / k if scored_results else 0,
        )
        
        return chunks

    async def _score_results(
        self,
        vector_results: List[Dict[str, Any]],
        keywords: List[str],
        query: str,
    ) -> List[SearchResult]:
        """Score and rank results using hybrid scoring."""
        from sqlalchemy import select
        from ..database.models import Chunk
        from ..database.session import AsyncSessionLocal
        
        scored_results = []
        
        # Get chunk texts from database
        chunk_ids = [r["chunk_id"] for r in vector_results]
        
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(Chunk).where(Chunk.chunk_id.in_(chunk_ids))
            )
            chunks = {chunk.chunk_id: chunk for chunk in result.scalars().all()}
        
        for vector_result in vector_results:
            chunk_id = vector_result["chunk_id"]
            chunk = chunks.get(chunk_id)
            
            if not chunk:
                continue
            
            # Vector similarity score (already normalized 0-1)
            vector_score = vector_result["score"]
            
            # Keyword match score
            keyword_score = self._calculate_keyword_score(
                chunk.text, keywords
            )
            
            # Recency boost (if applicable)
            recency_score = 0.0  # TODO: Implement based on fiscal_quarter
            
            # Combined score
            final_score = (
                self.vector_weight * vector_score +
                self.keyword_weight * keyword_score +
                self.recency_weight * recency_score
            )
            
            scored_results.append(
                SearchResult(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    text=chunk.text,
                    page=chunk.page,
                    type=chunk.type.value,
                    vector_score=vector_score,
                    keyword_score=keyword_score,
                    final_score=final_score,
                    metadata=vector_result,
                )
            )
        
        # Sort by final score
        scored_results.sort(key=lambda x: x.final_score, reverse=True)
        
        return scored_results

    def _extract_keywords(self, query: str) -> List[str]:
        """Extract important keywords from query."""
        # Remove common words
        stop_words = {
            "what", "when", "where", "who", "how", "why", "is", "are", "was",
            "were", "the", "a", "an", "and", "or", "but", "in", "on", "at",
            "to", "for", "of", "with", "by", "from", "about",
        }
        
        # Extract words
        words = re.findall(r'\b\w+\b', query.lower())
        
        # Filter stop words and short words
        keywords = [
            w for w in words
            if w not in stop_words and len(w) > 2
        ]
        
        # Extract numbers and financial terms
        numbers = re.findall(r'\b\d+(?:\.\d+)?%?\b', query)
        keywords.extend(numbers)
        
        # Extract company tickers (all caps, 1-5 letters)
        tickers = re.findall(r'\b[A-Z]{1,5}\b', query)
        keywords.extend(tickers)
        
        return keywords

    def _calculate_keyword_score(
        self, text: str, keywords: List[str]
    ) -> float:
        """Calculate keyword match score for text."""
        if not keywords:
            return 0.0
        
        text_lower = text.lower()
        matches = 0
        
        for keyword in keywords:
            # Exact match
            if keyword.lower() in text_lower:
                matches += 1
            # Partial match (for longer keywords)
            elif len(keyword) > 4:
                if any(keyword.lower() in word for word in text_lower.split()):
                    matches += 0.5
        
        # Normalize to 0-1
        score = min(1.0, matches / len(keywords))
        
        return score

    async def _format_results(
        self, scored_results: List[SearchResult]
    ) -> List[RetrievedChunk]:
        """Format search results as RetrievedChunk objects."""
        from sqlalchemy import select
        from ..database.models import Chunk
        from ..database.session import AsyncSessionLocal
        
        chunks = []
        
        for result in scored_results:
            # Determine content type
            if result.type == "table":
                # Parse table JSON
                async with AsyncSessionLocal() as session:
                    db_result = await session.execute(
                        select(Chunk).where(Chunk.chunk_id == result.chunk_id)
                    )
                    chunk = db_result.scalar_one_or_none()
                    
                    if chunk and chunk.table_json:
                        content = chunk.table_json
                    else:
                        content = result.text
            else:
                content = result.text
            
            chunks.append(
                RetrievedChunk(
                    type=result.type,
                    content=content,
                    source_id=result.chunk_id,
                    page=result.page,
                    metadata={
                        "doc_id": result.doc_id,
                        "vector_score": result.vector_score,
                        "keyword_score": result.keyword_score,
                        "final_score": result.final_score,
                    },
                )
            )
        
        return chunks

    def _generate_cache_key(
        self,
        query: str,
        k: int,
        filters: Optional[Dict[str, Any]],
    ) -> str:
        """Generate cache key for retrieval results."""
        import hashlib
        
        key_parts = [query, str(k)]
        if filters:
            key_parts.append(str(sorted(filters.items())))
        
        key_string = "|".join(key_parts)
        return hashlib.sha256(key_string.encode()).hexdigest()[:16]
