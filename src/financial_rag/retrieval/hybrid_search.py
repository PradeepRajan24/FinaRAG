"""
Hybrid Retrieval System: Dense Vectors + BM25
Combines semantic similarity with keyword matching for optimal retrieval
"""

from typing import List, Dict, Optional, Any
import numpy as np
from dataclasses import dataclass
import structlog
from rank_bm25 import BM25Okapi
import re
from sqlalchemy import select

from ..database.session import get_db
from ..database.models import Chunk
from .embeddings import EmbeddingService

logger = structlog.get_logger()


@dataclass
class SearchResult:
    """Search result with multiple scores."""
    chunk: Chunk
    semantic_score: float
    bm25_score: float
    hybrid_score: float
    rank: int


class HybridSearchEngine:
    """Hybrid search combining dense vectors and BM25."""
    
    def __init__(self):
        """Initialize hybrid search engine."""
        self.embedding_service = EmbeddingService()
        self.bm25_index = None
        self.chunks_cache = []
        self.index_built = False
        
        logger.info("hybrid_search_initialized")
    
    async def build_bm25_index(self, force_rebuild: bool = False) -> None:
        """Build BM25 index from all chunks."""
        
        if self.index_built and not force_rebuild:
            logger.debug("bm25_index_already_built")
            return
        
        logger.info("building_bm25_index")
        
        async for db in get_db():
            # Get all chunks with embeddings (stored in FAISS with embedding_id)
            result = await db.execute(
                select(Chunk).where(Chunk.embedding_id.is_not(None))
            )
            chunks = result.scalars().all()
            
            # Tokenize texts for BM25
            tokenized_texts = []
            self.chunks_cache = []
            
            for chunk in chunks:
                # Simple tokenization (can be improved with proper tokenizer)
                tokens = self._tokenize_text(chunk.text)
                tokenized_texts.append(tokens)
                self.chunks_cache.append(chunk)
            
            # Build BM25 index
            self.bm25_index = BM25Okapi(tokenized_texts)
            self.index_built = True
            
            logger.info(
                "bm25_index_built",
                total_chunks=len(chunks),
                avg_tokens=np.mean([len(tokens) for tokens in tokenized_texts])
            )
    
    def _tokenize_text(self, text: str) -> List[str]:
        """Tokenize text for BM25 indexing."""
        # Convert to lowercase and split on non-alphanumeric
        text = text.lower()
        tokens = re.findall(r'\b\w+\b', text)
        return tokens
    
    async def search(
        self,
        query: str,
        top_k: int = 10,
        semantic_weight: float = 0.7,
        bm25_weight: float = 0.3,
        year_filter: Optional[str] = None,
        month_filter: Optional[str] = None,
        company_filter: Optional[str] = None
    ) -> List[SearchResult]:
        """
        Hybrid search combining semantic and BM25 scores.
        
        Args:
            query: Search query
            top_k: Number of results to return
            semantic_weight: Weight for semantic similarity (0-1)
            bm25_weight: Weight for BM25 score (0-1)
            year_filter: Filter by year (e.g., "2020")
            month_filter: Filter by month (e.g., "03" or "march")
            company_filter: Filter by company name
            
        Returns:
            List of SearchResult objects
        """
        
        # Ensure BM25 index is built
        await self.build_bm25_index()
        
        logger.info(
            "hybrid_search_started",
            query=query,
            semantic_weight=semantic_weight,
            bm25_weight=bm25_weight,
            year_filter=year_filter,
            month_filter=month_filter,
            company_filter=company_filter
        )
        
        # 1. Apply filters first
        filtered_chunks = self._apply_filters(
            self.chunks_cache, 
            year_filter=year_filter,
            month_filter=month_filter,
            company_filter=company_filter
        )
        
        if not filtered_chunks:
            logger.warning("no_chunks_after_filtering")
            return []
        
        # 2. Get semantic similarities
        semantic_scores = await self._get_semantic_scores(query, filtered_chunks)
        
        # 3. Get BM25 scores
        bm25_scores = self._get_bm25_scores(query, filtered_chunks)
        
        # 4. Combine scores using weighted fusion
        hybrid_results = self._combine_scores(
            filtered_chunks,
            semantic_scores,
            bm25_scores,
            semantic_weight,
            bm25_weight
        )
        
        # 5. Sort by hybrid score and return top-k
        hybrid_results.sort(key=lambda x: x.hybrid_score, reverse=True)
        top_results = hybrid_results[:top_k]
        
        # Add ranks
        for i, result in enumerate(top_results):
            result.rank = i + 1
        
        logger.info(
            "hybrid_search_completed",
            total_candidates=len(filtered_chunks),
            returned_results=len(top_results),
            top_score=top_results[0].hybrid_score if top_results else 0
        )
        
        return top_results
    
    def _apply_filters(
        self,
        chunks: List[Chunk],
        year_filter: Optional[str] = None,
        month_filter: Optional[str] = None,
        company_filter: Optional[str] = None
    ) -> List[Chunk]:
        """Apply metadata-based and text-based filters to chunks."""
        
        filtered = chunks
        
        # Month name mapping for flexible matching
        month_mapping = {
            "january": "01", "jan": "01",
            "february": "02", "feb": "02",
            "march": "03", "mar": "03",
            "april": "04", "apr": "04",
            "may": "05",
            "june": "06", "jun": "06",
            "july": "07", "jul": "07",
            "august": "08", "aug": "08",
            "september": "09", "sep": "09", "sept": "09",
            "october": "10", "oct": "10",
            "november": "11", "nov": "11",
            "december": "12", "dec": "12"
        }
        
        if year_filter:
            # Try metadata first, fall back to text search
            filtered_by_metadata = [
                chunk for chunk in filtered
                if chunk.chunk_metadata and year_filter in chunk.chunk_metadata.get("years", [])
            ]
            
            if filtered_by_metadata:
                filtered = filtered_by_metadata
                logger.debug("applied_year_filter_metadata", year=year_filter, remaining=len(filtered))
            else:
                # Fall back to text search
                filtered = [
                    chunk for chunk in filtered 
                    if year_filter.lower() in chunk.text.lower()
                ]
                logger.debug("applied_year_filter_text", year=year_filter, remaining=len(filtered))
        
        if month_filter:
            # Normalize month filter
            month_normalized = month_filter.lower()
            if month_normalized in month_mapping:
                month_num = month_mapping[month_normalized]
            elif month_filter.isdigit() and 1 <= int(month_filter) <= 12:
                month_num = f"{int(month_filter):02d}"
            else:
                month_num = month_filter
            
            # Try metadata first
            filtered_by_metadata = [
                chunk for chunk in filtered
                if chunk.chunk_metadata and month_num in chunk.chunk_metadata.get("months", [])
            ]
            
            if filtered_by_metadata:
                filtered = filtered_by_metadata
                logger.debug("applied_month_filter_metadata", month=month_filter, remaining=len(filtered))
            else:
                # Fall back to text search
                filtered = [
                    chunk for chunk in filtered 
                    if month_filter.lower() in chunk.text.lower()
                ]
                logger.debug("applied_month_filter_text", month=month_filter, remaining=len(filtered))
        
        if company_filter:
            # Try metadata first
            filtered_by_metadata = [
                chunk for chunk in filtered
                if chunk.chunk_metadata and any(
                    company_filter.lower() in company.lower()
                    for company in chunk.chunk_metadata.get("companies", [])
                )
            ]
            
            if filtered_by_metadata:
                filtered = filtered_by_metadata
                logger.debug("applied_company_filter_metadata", company=company_filter, remaining=len(filtered))
            else:
                # Fall back to text search
                filtered = [
                    chunk for chunk in filtered 
                    if company_filter.lower() in chunk.text.lower()
                ]
                logger.debug("applied_company_filter_text", company=company_filter, remaining=len(filtered))
        
        return filtered
    
    async def _get_semantic_scores(self, query: str, chunks: List[Chunk]) -> List[float]:
        """Get semantic similarity scores for chunks using FAISS vector store."""
        from .vector_store import VectorStore
        import numpy as np
        
        # Generate query embedding
        query_embedding = self.embedding_service.embed_query(query)
        query_array = np.array(query_embedding, dtype=np.float32)
        
        # Normalize query vector for cosine similarity
        query_norm = query_array / np.linalg.norm(query_array)
        
        # Get vector store to access metadata
        vector_store = VectorStore()
        
        # Build mapping of chunk_id to embedding_id from metadata
        chunk_id_to_idx = {}
        for idx, meta in enumerate(vector_store.metadata):
            chunk_id = meta.get("chunk_id")
            if chunk_id:
                chunk_id_to_idx[chunk_id] = idx
        
        # Compute similarities for filtered chunks
        similarities = []
        for chunk in chunks:
            chunk_id = chunk.chunk_id
            
            # Find the index in FAISS
            if chunk_id in chunk_id_to_idx:
                faiss_idx = chunk_id_to_idx[chunk_id]
                
                # Reconstruct the vector from FAISS
                chunk_vector = vector_store.index.reconstruct(int(faiss_idx))
                
                # Compute cosine similarity (vectors are already normalized in FAISS)
                similarity = float(np.dot(query_norm, chunk_vector))
                similarities.append(similarity)
            else:
                # Chunk not found in FAISS, assign 0 similarity
                similarities.append(0.0)
                logger.warning("chunk_not_in_faiss", chunk_id=chunk_id)
        
        return similarities
    
    def _get_bm25_scores(self, query: str, chunks: List[Chunk]) -> List[float]:
        """Get BM25 scores for chunks."""
        
        # Tokenize query
        query_tokens = self._tokenize_text(query)
        
        # Get BM25 scores for all chunks
        all_scores = self.bm25_index.get_scores(query_tokens)
        
        # Map to filtered chunks
        chunk_indices = []
        for chunk in chunks:
            # Find index in original cache
            try:
                idx = next(i for i, cached_chunk in enumerate(self.chunks_cache) 
                          if cached_chunk.chunk_id == chunk.chunk_id)
                chunk_indices.append(idx)
            except StopIteration:
                chunk_indices.append(-1)  # Not found
        
        # Get scores for filtered chunks
        filtered_scores = []
        for idx in chunk_indices:
            if idx >= 0:
                filtered_scores.append(float(all_scores[idx]))
            else:
                filtered_scores.append(0.0)
        
        return filtered_scores
    
    def _combine_scores(
        self,
        chunks: List[Chunk],
        semantic_scores: List[float],
        bm25_scores: List[float],
        semantic_weight: float,
        bm25_weight: float
    ) -> List[SearchResult]:
        """Combine semantic and BM25 scores."""
        
        # Normalize scores to [0, 1]
        semantic_normalized = self._normalize_scores(semantic_scores)
        bm25_normalized = self._normalize_scores(bm25_scores)
        
        # Combine scores
        results = []
        for i, chunk in enumerate(chunks):
            hybrid_score = (
                semantic_weight * semantic_normalized[i] +
                bm25_weight * bm25_normalized[i]
            )
            
            result = SearchResult(
                chunk=chunk,
                semantic_score=semantic_scores[i],
                bm25_score=bm25_scores[i],
                hybrid_score=hybrid_score,
                rank=0  # Will be set later
            )
            results.append(result)
        
        return results
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """Normalize scores to [0, 1] range."""
        if not scores:
            return []
        
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            return [1.0] * len(scores)  # All scores are the same
        
        normalized = [
            (score - min_score) / (max_score - min_score)
            for score in scores
        ]
        
        return normalized
    
    async def search_with_query_expansion(
        self,
        query: str,
        top_k: int = 10,
        **kwargs
    ) -> List[SearchResult]:
        """
        Search with automatic query expansion for better recall.
        Useful for agentic RAG where agents generate varied queries.
        """
        
        # Generate expanded queries
        expanded_queries = self._expand_query(query)
        
        # Search with each query
        all_results = {}  # chunk_id -> best_result
        
        for expanded_query in expanded_queries:
            results = await self.search(expanded_query, top_k=top_k*2, **kwargs)
            
            for result in results:
                chunk_id = result.chunk.chunk_id
                if chunk_id not in all_results or result.hybrid_score > all_results[chunk_id].hybrid_score:
                    all_results[chunk_id] = result
        
        # Sort and return top-k
        final_results = list(all_results.values())
        final_results.sort(key=lambda x: x.hybrid_score, reverse=True)
        
        return final_results[:top_k]
    
    def _expand_query(self, query: str) -> List[str]:
        """Expand query with synonyms and variations."""
        
        expanded = [query]  # Original query
        
        # Add variations for common financial terms
        expansions = {
            'lcv': ['light commercial vehicles', 'light commercial vehicle'],
            'scv': ['small commercial vehicles', 'small commercial vehicle'],
            'suv': ['sports utility vehicles', 'sports utility vehicle'],
            'uv': ['utility vehicles', 'utility vehicle'],
            'sales': ['units sold', 'production', 'volume'],
            '2025': ['february 2025', 'march 2025', 'january 2025'],
        }
        
        query_lower = query.lower()
        for term, synonyms in expansions.items():
            if term in query_lower:
                for synonym in synonyms:
                    expanded_query = query_lower.replace(term, synonym)
                    expanded.append(expanded_query)
        
        return expanded[:5]  # Limit to 5 variations


# Convenience functions for easy usage
async def hybrid_search(
    query: str,
    top_k: int = 10,
    year_filter: Optional[str] = None,
    **kwargs
) -> List[SearchResult]:
    """Convenience function for hybrid search."""
    
    engine = HybridSearchEngine()
    return await engine.search(
        query=query,
        top_k=top_k,
        year_filter=year_filter,
        **kwargs
    )


async def agent_search(
    query: str,
    context: Optional[Dict[str, Any]] = None,
    top_k: int = 5
) -> List[SearchResult]:
    """
    Optimized search for agentic RAG.
    Automatically extracts filters from context and query.
    """
    
    # Extract year from query or context
    year_filter = None
    for year in ['2025', '2024', '2023', '2022', '2021', '2020']:
        if year in query:
            year_filter = year
            break
    
    if context and 'year' in context:
        year_filter = str(context['year'])
    
    # Extract company from context
    company_filter = None
    if context and 'company' in context:
        company_filter = context['company']
    
    # Use query expansion for better recall
    engine = HybridSearchEngine()
    return await engine.search_with_query_expansion(
        query=query,
        top_k=top_k,
        year_filter=year_filter,
        company_filter=company_filter
    )