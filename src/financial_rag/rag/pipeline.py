"""
Complete RAG Pipeline: Retrieval + LLM Generation
Integrates hybrid search with Granite LLM for question answering.
"""

from typing import List, Dict, Optional, Any
import time
import structlog

from ..retrieval.hybrid_search import HybridSearchEngine
from ..retrieval.reranker import Reranker
from ..llm.granite_service import get_granite_service

logger = structlog.get_logger()


class RAGPipeline:
    """End-to-end RAG pipeline for financial document Q&A."""
    
    def __init__(
        self,
        model_name: str = "ibm-granite/granite-3.0-8b-instruct",
        load_in_4bit: bool = True,
        use_reranker: bool = True
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            model_name: Granite model to use
            load_in_4bit: Use 4-bit quantization
            use_reranker: Enable cross-encoder reranking
        """
        self.use_reranker = use_reranker
        
        logger.info(
            "rag_pipeline_initializing",
            model=model_name,
            reranker=use_reranker
        )
        
        # Initialize components
        self.search_engine = HybridSearchEngine()
        
        if use_reranker:
            self.reranker = Reranker()
        else:
            self.reranker = None
        
        self.llm_service = get_granite_service(
            model_name=model_name,
            load_in_4bit=load_in_4bit
        )
        
        logger.info("rag_pipeline_initialized")
    
    async def query(
        self,
        question: str,
        top_k: int = 5,
        year_filter: Optional[str] = None,
        month_filter: Optional[str] = None,
        company_filter: Optional[str] = None,
        use_reranking: Optional[bool] = None,
        **generation_kwargs
    ) -> Dict[str, Any]:
        """
        Process a query through the complete RAG pipeline.
        
        Args:
            question: User question
            top_k: Number of chunks to retrieve
            year_filter: Filter by year
            month_filter: Filter by month
            company_filter: Filter by company
            use_reranking: Override reranking setting
            **generation_kwargs: Additional LLM generation parameters
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        start_time = time.time()
        
        logger.info(
            "rag_query_started",
            question=question,
            top_k=top_k,
            filters={
                "year": year_filter,
                "month": month_filter,
                "company": company_filter
            }
        )
        
        # Step 1: Build BM25 index if needed
        await self.search_engine.build_bm25_index()
        
        # Step 2: Retrieve relevant chunks
        retrieval_start = time.time()
        
        search_results = await self.search_engine.search(
            query=question,
            top_k=top_k * 2 if use_reranking else top_k,  # Get more for reranking
            semantic_weight=0.7,
            bm25_weight=0.3,
            year_filter=year_filter,
            month_filter=month_filter,
            company_filter=company_filter
        )
        
        retrieval_time = time.time() - retrieval_start
        
        logger.info(
            "retrieval_complete",
            num_results=len(search_results),
            time_seconds=retrieval_time
        )
        
        if not search_results:
            return {
                "query": question,
                "answer": "I couldn't find any relevant information to answer your question.",
                "sources": [],
                "num_sources": 0,
                "retrieval_time": retrieval_time,
                "generation_time": 0,
                "total_time": time.time() - start_time,
                "model": self.llm_service.model_name
            }
        
        # Step 3: Rerank if enabled
        if (use_reranking if use_reranking is not None else self.use_reranker) and self.reranker:
            rerank_start = time.time()
            
            chunks = [result.chunk for result in search_results]
            original_scores = [result.hybrid_score for result in search_results]
            
            reranked = self.reranker.rerank_with_metadata(
                query=question,
                chunks=chunks,
                original_scores=original_scores,
                top_k=top_k,
                alpha=0.7  # 70% reranker, 30% original
            )
            
            rerank_time = time.time() - rerank_start
            
            # Convert reranked results to context chunks
            context_chunks = []
            for chunk, combined_score, rerank_score, orig_score in reranked:
                context_chunks.append({
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "type": chunk.type.value,
                    "page": chunk.page,
                    "table_json": chunk.table_json,
                    "score": combined_score,
                    "rerank_score": rerank_score,
                    "original_score": orig_score
                })
            
            logger.info(
                "reranking_complete",
                time_seconds=rerank_time,
                top_score=reranked[0][1] if reranked else 0
            )
        else:
            rerank_time = 0
            # Convert search results to context chunks
            context_chunks = []
            for result in search_results[:top_k]:
                context_chunks.append({
                    "chunk_id": result.chunk.chunk_id,
                    "text": result.chunk.text,
                    "type": result.chunk.type.value,
                    "page": result.chunk.page,
                    "table_json": result.chunk.table_json,
                    "score": result.hybrid_score,
                    "semantic_score": result.semantic_score,
                    "bm25_score": result.bm25_score
                })
        
        # Step 4: Generate answer with LLM
        generation_start = time.time()
        
        result = self.llm_service.generate_answer(
            query=question,
            context_chunks=context_chunks,
            **generation_kwargs
        )
        
        generation_time = time.time() - generation_start
        
        # Add timing information
        result.update({
            "retrieval_time": retrieval_time,
            "rerank_time": rerank_time,
            "generation_time": generation_time,
            "total_time": time.time() - start_time,
            "reranking_used": rerank_time > 0
        })
        
        logger.info(
            "rag_query_complete",
            total_time=result["total_time"],
            retrieval_time=retrieval_time,
            generation_time=generation_time
        )
        
        return result
    
    async def batch_query(
        self,
        questions: List[str],
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Process multiple queries.
        
        Args:
            questions: List of questions
            **kwargs: Arguments passed to query()
            
        Returns:
            List of results
        """
        logger.info("batch_query_started", num_questions=len(questions))
        
        results = []
        for i, question in enumerate(questions, 1):
            logger.info(f"processing_question_{i}/{len(questions)}")
            result = await self.query(question, **kwargs)
            results.append(result)
        
        logger.info("batch_query_complete", num_questions=len(questions))
        
        return results
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get pipeline configuration and status."""
        return {
            "llm_model": self.llm_service.model_name,
            "llm_info": self.llm_service.get_model_info(),
            "reranker_enabled": self.use_reranker,
            "reranker_model": self.reranker.model_name if self.reranker else None,
            "search_engine": "HybridSearch (Semantic + BM25)"
        }


# Convenience function
async def ask_question(
    question: str,
    top_k: int = 5,
    **kwargs
) -> Dict[str, Any]:
    """
    Convenience function for quick queries.
    
    Args:
        question: User question
        top_k: Number of sources to retrieve
        **kwargs: Additional parameters
        
    Returns:
        Answer dictionary
    """
    pipeline = RAGPipeline()
    return await pipeline.query(question, top_k=top_k, **kwargs)
