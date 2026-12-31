"""
Optimized Search for Agentic RAG
Uses rule-based query processing with single best query (no fusion)
"""

import asyncio
from typing import List, Dict, Optional, Any
import structlog

from .hybrid_search import HybridSearchEngine, SearchResult
from .query_processor import process_query_for_search

logger = structlog.get_logger()


class OptimizedSearchEngine:
    """Optimized search engine for agentic RAG."""
    
    def __init__(self):
        """Initialize optimized search engine."""
        self.hybrid_engine = HybridSearchEngine()
        logger.info("optimized_search_initialized")
    
    async def search(
        self,
        query: str,
        top_k: int = 10,
        **kwargs
    ) -> List[SearchResult]:
        """
        Optimized search using single best processed query.
        
        Args:
            query: Original user query
            top_k: Number of results to return
            **kwargs: Additional arguments for hybrid search
            
        Returns:
            List of SearchResult objects
        """
        
        logger.info("optimized_search_started", query=query)
        
        # Process query to get the best version
        processed = process_query_for_search(query)
        
        # Use the top processed query (highest scoring variation)
        best_query = processed['top_query']
        
        # Extract and merge filters
        auto_filters = processed['filters']
        final_filters = {**auto_filters, **kwargs}
        
        logger.info(
            "using_processed_query",
            original=query,
            processed=best_query,
            filters=final_filters
        )
        
        # Single search with best query
        results = await self.hybrid_engine.search(
            query=best_query,
            top_k=top_k,
            **final_filters
        )
        
        logger.info(
            "optimized_search_completed",
            results_count=len(results),
            top_score=results[0].hybrid_score if results else 0
        )
        
        return results
    
    async def debug_search(self, query: str, top_k: int = 10) -> Dict[str, Any]:
        """
        Debug search showing query processing details.
        """
        
        # Process query
        processed = process_query_for_search(query)
        
        # Search with processed query
        results = await self.search(query, top_k=top_k)
        
        return {
            'original_query': query,
            'processed_query': processed['top_query'],
            'entities': processed['entities'],
            'all_variations': processed['query_variations'],
            'auto_filters': processed['filters'],
            'results': results,
            'target_found': any('table_128' in r.chunk.chunk_id for r in results)
        }


# Convenience function for agentic RAG
async def agentic_search(query: str, top_k: int = 10, **kwargs) -> List[SearchResult]:
    """
    Main search function for agentic RAG.
    Automatically processes queries and applies filters.
    """
    engine = OptimizedSearchEngine()
    return await engine.search(query=query, top_k=top_k, **kwargs)


# Test function
async def test_optimized_search():
    """Test the optimized search."""
    
    print(f"🚀 TESTING OPTIMIZED SEARCH FOR AGENTIC RAG")
    print(f"{'='*60}")
    
    test_queries = [
        "LCV sales February 2025",
        "Force Motors performance 2025",
        "commercial vehicle sales March 2025",
        "3600 units February 2025"
    ]
    
    engine = OptimizedSearchEngine()
    target_chunk_id = "force_motors_sales_data_2015_2025_table_128"
    
    for query in test_queries:
        print(f"\n🔍 Query: '{query}'")
        
        debug_info = await engine.debug_search(query, top_k=5)
        
        print(f"   Processed: '{debug_info['processed_query']}'")
        print(f"   Filters: {debug_info['auto_filters']}")
        
        results = debug_info['results']
        target_rank = None
        
        for i, result in enumerate(results, 1):
            is_target = result.chunk.chunk_id == target_chunk_id
            has_2025 = "2025" in result.chunk.text.lower()
            
            if is_target:
                target_rank = i
                print(f"   🎯 TARGET FOUND at rank {i}!")
                break
        
        if not target_rank:
            print(f"   ❌ Target not found in top 5")
        
        print(f"   Top result: {results[0].chunk.chunk_id if results else 'None'}")


if __name__ == "__main__":
    asyncio.run(test_optimized_search())