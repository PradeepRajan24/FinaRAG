"""
Cross-encoder reranker for improving retrieval quality.
Uses a cross-encoder model to rerank retrieved chunks based on query relevance.
"""

from typing import List, Tuple, Optional
import structlog
from sentence_transformers import CrossEncoder
import numpy as np

from ..database.models import Chunk

logger = structlog.get_logger()


class Reranker:
    """Cross-encoder based reranker for retrieval results."""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize reranker.
        
        Args:
            model_name: HuggingFace model name for cross-encoder
                       Default: ms-marco-MiniLM-L-6-v2 (fast, good quality)
                       Alternative: cross-encoder/ms-marco-MiniLM-L-12-v2 (slower, better)
        """
        self.model_name = model_name
        self.model = None
        self._load_model()
        
        logger.info(
            "reranker_initialized",
            model=model_name,
        )
    
    def _load_model(self) -> None:
        """Load cross-encoder model."""
        try:
            self.model = CrossEncoder(self.model_name, max_length=512)
            logger.info("reranker_model_loaded", model=self.model_name)
        except Exception as e:
            logger.error("reranker_load_failed", error=str(e))
            raise
    
    def rerank(
        self,
        query: str,
        chunks: List[Chunk],
        top_k: Optional[int] = None
    ) -> List[Tuple[Chunk, float]]:
        """
        Rerank chunks based on query relevance.
        
        Args:
            query: Search query
            chunks: List of chunks to rerank
            top_k: Number of top results to return (None = return all)
            
        Returns:
            List of (chunk, score) tuples sorted by relevance
        """
        if not chunks:
            return []
        
        logger.info(
            "reranking_started",
            query=query,
            num_chunks=len(chunks),
            top_k=top_k
        )
        
        # Prepare query-chunk pairs
        pairs = [[query, chunk.text] for chunk in chunks]
        
        # Get cross-encoder scores
        scores = self.model.predict(pairs)
        
        # Combine chunks with scores
        ranked_results = list(zip(chunks, scores))
        
        # Sort by score (descending)
        ranked_results.sort(key=lambda x: x[1], reverse=True)
        
        # Apply top_k if specified
        if top_k:
            ranked_results = ranked_results[:top_k]
        
        logger.info(
            "reranking_completed",
            num_results=len(ranked_results),
            top_score=float(ranked_results[0][1]) if ranked_results else 0,
            avg_score=float(np.mean(scores)) if len(scores) > 0 else 0
        )
        
        return ranked_results
    
    def rerank_with_metadata(
        self,
        query: str,
        chunks: List[Chunk],
        original_scores: List[float],
        top_k: Optional[int] = None,
        alpha: float = 0.7
    ) -> List[Tuple[Chunk, float, float, float]]:
        """
        Rerank with both original and reranker scores.
        
        Args:
            query: Search query
            chunks: List of chunks to rerank
            original_scores: Original retrieval scores (e.g., hybrid scores)
            top_k: Number of top results to return
            alpha: Weight for reranker score (1-alpha for original score)
            
        Returns:
            List of (chunk, combined_score, rerank_score, original_score) tuples
        """
        if not chunks:
            return []
        
        # Get reranker scores
        reranked = self.rerank(query, chunks, top_k=None)
        
        # Normalize scores to [0, 1]
        rerank_scores = [score for _, score in reranked]
        rerank_min, rerank_max = min(rerank_scores), max(rerank_scores)
        
        if rerank_max > rerank_min:
            rerank_scores_norm = [
                (score - rerank_min) / (rerank_max - rerank_min)
                for score in rerank_scores
            ]
        else:
            rerank_scores_norm = [1.0] * len(rerank_scores)
        
        # Normalize original scores
        if original_scores:
            orig_min, orig_max = min(original_scores), max(original_scores)
            if orig_max > orig_min:
                orig_scores_norm = [
                    (score - orig_min) / (orig_max - orig_min)
                    for score in original_scores
                ]
            else:
                orig_scores_norm = [1.0] * len(original_scores)
        else:
            orig_scores_norm = [0.0] * len(chunks)
        
        # Combine scores
        results = []
        for i, (chunk, rerank_score) in enumerate(reranked):
            combined_score = (
                alpha * rerank_scores_norm[i] +
                (1 - alpha) * orig_scores_norm[i]
            )
            results.append((
                chunk,
                combined_score,
                rerank_score,
                original_scores[i] if i < len(original_scores) else 0.0
            ))
        
        # Sort by combined score
        results.sort(key=lambda x: x[1], reverse=True)
        
        # Apply top_k
        if top_k:
            results = results[:top_k]
        
        logger.info(
            "reranking_with_metadata_completed",
            num_results=len(results),
            alpha=alpha,
            top_combined_score=results[0][1] if results else 0
        )
        
        return results


# Convenience function
def rerank_search_results(
    query: str,
    search_results: List,  # List of SearchResult objects
    top_k: int = 10,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
) -> List[Tuple[any, float, float, float]]:
    """
    Rerank search results from hybrid search.
    
    Args:
        query: Search query
        search_results: List of SearchResult objects from hybrid search
        top_k: Number of results to return
        model_name: Cross-encoder model name
        
    Returns:
        List of (SearchResult, combined_score, rerank_score, original_score) tuples
    """
    if not search_results:
        return []
    
    reranker = Reranker(model_name=model_name)
    
    chunks = [result.chunk for result in search_results]
    original_scores = [result.hybrid_score for result in search_results]
    
    reranked = reranker.rerank_with_metadata(
        query=query,
        chunks=chunks,
        original_scores=original_scores,
        top_k=top_k,
        alpha=0.7  # 70% reranker, 30% original
    )
    
    # Map back to SearchResult objects
    chunk_to_result = {result.chunk.chunk_id: result for result in search_results}
    
    final_results = []
    for chunk, combined_score, rerank_score, orig_score in reranked:
        original_result = chunk_to_result.get(chunk.chunk_id)
        if original_result:
            final_results.append((
                original_result,
                combined_score,
                rerank_score,
                orig_score
            ))
    
    return final_results
