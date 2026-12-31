"""
Enhanced Search Engine with Rule-based Query Processing
Combines hybrid search with intelligent query preprocessing
"""

import asyncio
from typing import List, Dict, Optional, Any
import structlog
from collections import defaultdict

from .hybrid_search import HybridSearchEngine, SearchResult
from .query_processor import process_query_for_search

logger = structlog.get_logger()


class EnhancedSearchEngine:
    """Enhanced search with rule-based query processing."""
    
    def __init__(self):
        """Initialize enhanced search engine."""
        self.hybrid_engine = HybridSearchEngine()
        logger.info("enhanced_search_initialized")
    
    async def search(
        self,
        query: str,
        top_k: int = 10,
        use_query_expansion: bool = True,
        fusion_method: str = "rrf",  # "rrf" or "weighted"
        **kwargs
    ) -> List[SearchResult]:
        """
        Enhanced search with automatic query processing.
        
        Args:
            query: Original user query
            top_k: Number of results to return
            use_query_expansion: Whether to use multiple query variations
            fusion_method: How to combine results from multiple queries
            **kwargs: Additional arguments for hybrid search
            
        Returns:
            List of SearchResult objects
        """
        
        logger.info("enhanced_search_started", query=query, use_expansion=use_query_expansion)
        
        # Process query
        processed = process_query_for_search(query)
        
        # Extract filters from query
        auto_filters = processed['filters']
        
        # Merge with provided filters (provided filters take precedence)
        final_filters = {**auto_filters, **kwargs}
        
        if not use_query_expansion:
            # Simple search with just the top processed query
            top_query = processed['top_query']
            results = await self.hybrid_engine.search(
                query=top_query,
                top_k=top_k,
                **final_filters
            )
            
            logger.info("simple_search_completed", results_count=len(results))
            return results
        
        # Multi-query search with fusion
        query_variations = processed['query_variations'][:5]  # Limit to top 5
        
        logger.info("multi_query_search", variations_count=len(query_variations))
        
        # Search with each query variation
        all_results = {}  # chunk_id -> best_result
        query_results = []  # For RRF fusion
        
        for i, variation in enumerate(query_variations):
            try:
                results = await self.hybrid_engine.search(
                    query=variation,
                    top_k=top_k * 2,  # Get more results for fusion
                    **final_filters
                )
                
                query_results.append(results)
                
                # Track best result for each chunk
                for result in results:
                    chunk_id = result.chunk.chunk_id
                    if chunk_id not in all_results or result.hybrid_score > all_results[chunk_id].hybrid_score:
                        all_results[chunk_id] = result
                
                logger.debug("query_variation_completed", variation=variation, results_count=len(results))
                
            except Exception as e:
                logger.warning("query_variation_failed", variation=variation, error=str(e))
                continue
        
        # Fuse results
        if fusion_method == "rrf":
            final_results = self._reciprocal_rank_fusion(query_results, top_k)
        else:
            # Weighted fusion (simple max score)
            final_results = list(all_results.values())
            final_results.sort(key=lambda x: x.hybrid_score, reverse=True)
            final_results = final_results[:top_k]
        
        # Update ranks
        for i, result in enumerate(final_results):
            result.rank = i + 1
        
        logger.info(
            "enhanced_search_completed",
            total_unique_chunks=len(all_results),
            returned_results=len(final_results),
            top_score=final_results[0].hybrid_score if final_results else 0
        )
        
        return final_results
    
    def _reciprocal_rank_fusion(self, query_results: List[List[SearchResult]], top_k: int) -> List[SearchResult]:
        """
        Combine results using Reciprocal Rank Fusion (RRF).
        RRF is effective for combining results from different queries.
        """
        
        chunk_scores = defaultdict(float)
        chunk_objects = {}
        
        k = 60  # RRF parameter (commonly used value)
        
        for results in query_results:
            for rank, result in enumerate(results, 1):
                chunk_id = result.chunk.chunk_id
                
                # RRF score: 1 / (k + rank)
                rrf_score = 1.0 / (k + rank)
                chunk_scores[chunk_id] += rrf_score
                
                # Keep the result object (use the one with highest hybrid score)
                if chunk_id not in chunk_objects or result.hybrid_score > chunk_objects[chunk_id].hybrid_score:
                    chunk_objects[chunk_id] = result
        
        # Sort by RRF score
        sorted_chunks = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Create final results
        final_results = []
        for chunk_id, rrf_score in sorted_chunks[:top_k]:
            result = chunk_objects[chunk_id]
            # Update hybrid score to RRF score for consistency
            result.hybrid_score = rrf_score
            final_results.append(result)
        
        logger.debug("rrf_fusion_completed", total_chunks=len(chunk_scores), returned=len(final_results))
        
        return final_results
    
    async def debug_search(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Debug search to show query processing and results.
        Useful for understanding how queries are processed.
        """
        
        # Process query
        processed = process_query_for_search(query)
        
        # Search with top query
        results = await self.search(query, top_k=top_k, use_query_expansion=False)
        
        # Search with expansion
        expanded_results = await self.search(query, top_k=top_k, use_query_expansion=True)
        
        return {
            'original_query': query,
            'processed_info': processed,
            'simple_results': results,
            'expanded_results': expanded_results,
            'improvement': len(expanded_results) > 0 and len(results) > 0 and 
                          expanded_results[0].hybrid_score > results[0].hybrid_score
        }


# Convenience functions
async def enhanced_search(query: str, top_k: int = 10, **kwargs) -> List[SearchResult]:
    """Convenience function for enhanced search."""
    engine = EnhancedSearchEngine()
    return await engine.search(query=query, top_k=top_k, **kwargs)


async def debug_query_processing(query: str) -> Dict[str, Any]:
    """Debug query processing without search."""
    return process_query_for_search(query)