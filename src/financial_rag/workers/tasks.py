"""Celery tasks for document processing."""

import asyncio
from typing import Dict, Any
from celery import Task
from celery.exceptions import SoftTimeLimitExceeded
import structlog

from .celery_app import celery_app
from ..preprocessing import DocumentProcessor
from ..database import get_db
from ..database.models import Document, ReportStatus

logger = structlog.get_logger()


class CallbackTask(Task):
    """Base task with callbacks."""

    def on_success(self, retval, task_id, args, kwargs):
        """Called when task succeeds."""
        logger.info("task_success", task_id=task_id, result=retval)

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        """Called when task fails."""
        logger.error("task_failure", task_id=task_id, error=str(exc), traceback=str(einfo))

    def on_retry(self, exc, task_id, args, kwargs, einfo):
        """Called when task is retried."""
        logger.warning("task_retry", task_id=task_id, error=str(exc))


@celery_app.task(
    bind=True,
    base=CallbackTask,
    name="financial_rag.workers.tasks.process_document_task",
    max_retries=3,
    default_retry_delay=60,
)
def process_document_task(
    self,
    doc_id: str,
    file_path: str,
    company: str = None,
    fiscal_quarter: str = None,
) -> Dict[str, Any]:
    """
    Process uploaded document asynchronously.
    
    Args:
        doc_id: Document ID
        file_path: Path to document file
        company: Company name
        fiscal_quarter: Fiscal quarter
        
    Returns:
        Processing result
    """
    logger.info(
        "processing_document",
        task_id=self.request.id,
        doc_id=doc_id,
        file_path=file_path,
    )

    try:
        # Run async processing in event loop
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        result = loop.run_until_complete(
            _process_document_async(doc_id, file_path, company, fiscal_quarter)
        )

        logger.info("document_processed", doc_id=doc_id, result=result)
        return result

    except SoftTimeLimitExceeded:
        logger.error("task_timeout", doc_id=doc_id)
        raise

    except Exception as exc:
        logger.error("processing_failed", doc_id=doc_id, error=str(exc))
        # Retry with exponential backoff
        raise self.retry(exc=exc, countdown=60 * (2 ** self.request.retries))


async def _process_document_async(
    doc_id: str,
    file_path: str,
    company: str = None,
    fiscal_quarter: str = None,
) -> Dict[str, Any]:
    """Async document processing logic."""
    from ..preprocessing.processor import DocumentProcessor
    
    processor = DocumentProcessor()
    
    # Process document
    result = await processor.process_document(
        doc_id=doc_id,
        file_path=file_path,
        company=company,
        fiscal_quarter=fiscal_quarter,
    )
    
    # Queue embedding generation
    if result["success"]:
        generate_embeddings_task.delay(doc_id)
    
    return result


@celery_app.task(
    bind=True,
    base=CallbackTask,
    name="financial_rag.workers.tasks.generate_embeddings_task",
    max_retries=3,
    default_retry_delay=60,
)
def generate_embeddings_task(self, doc_id: str) -> Dict[str, Any]:
    """
    Generate embeddings for document chunks.
    
    Args:
        doc_id: Document ID
        
    Returns:
        Embedding generation result
    """
    logger.info("generating_embeddings", task_id=self.request.id, doc_id=doc_id)

    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        result = loop.run_until_complete(_generate_embeddings_async(doc_id))

        logger.info("embeddings_generated", doc_id=doc_id, result=result)
        return result

    except SoftTimeLimitExceeded:
        logger.error("embedding_timeout", doc_id=doc_id)
        raise

    except Exception as exc:
        logger.error("embedding_failed", doc_id=doc_id, error=str(exc))
        raise self.retry(exc=exc, countdown=60 * (2 ** self.request.retries))


async def _generate_embeddings_async(doc_id: str) -> Dict[str, Any]:
    """Async embedding generation logic."""
    from ..retrieval.embeddings import EmbeddingService
    from ..retrieval.vector_store import VectorStore
    from sqlalchemy import select
    from ..database.models import Chunk
    from ..database.session import AsyncSessionLocal
    
    embedding_service = EmbeddingService()
    vector_store = VectorStore()
    
    # Get chunks from database
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(Chunk).where(Chunk.doc_id == doc_id)
        )
        chunks = result.scalars().all()
    
    if not chunks:
        return {"success": False, "error": "No chunks found"}
    
    # Generate embeddings in batches
    texts = [chunk.text for chunk in chunks]
    embeddings = await embedding_service.embed_batch(texts)
    
    # Store in vector store
    metadata = [
        {
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "page": chunk.page,
            "type": chunk.type.value,
        }
        for chunk in chunks
    ]
    
    await vector_store.upsert_embeddings(embeddings, metadata)
    
    # Update chunks with embedding IDs
    async with AsyncSessionLocal() as session:
        for chunk, embedding_id in zip(chunks, range(len(embeddings))):
            chunk.embedding_id = f"emb_{doc_id}_{embedding_id}"
        await session.commit()
    
    return {
        "success": True,
        "doc_id": doc_id,
        "chunks_embedded": len(chunks),
    }


@celery_app.task(name="financial_rag.workers.tasks.health_check")
def health_check() -> Dict[str, str]:
    """Health check task for monitoring."""
    return {"status": "healthy", "worker": "online"}
