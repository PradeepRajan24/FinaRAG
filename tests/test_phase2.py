"""Phase 2 integration tests."""

import pytest
from pathlib import Path


@pytest.mark.asyncio
async def test_storage_manager():
    """Test storage manager initialization."""
    from financial_rag.storage import get_storage_manager
    
    storage = get_storage_manager()
    assert storage is not None
    assert storage.local_storage_path.exists()


@pytest.mark.asyncio
async def test_embedding_service():
    """Test embedding generation."""
    from financial_rag.retrieval import EmbeddingService
    
    service = EmbeddingService()
    
    # Test single embedding
    embedding = await service.embed_text("Test financial document")
    assert len(embedding) == 3072  # text-embedding-3-large dimension
    assert all(isinstance(x, float) for x in embedding)


@pytest.mark.asyncio
async def test_vector_store():
    """Test FAISS vector store."""
    from financial_rag.retrieval import VectorStore
    import numpy as np
    
    store = VectorStore()
    
    # Get stats
    stats = store.get_stats()
    assert "total_vectors" in stats
    assert stats["dimension"] == 3072


@pytest.mark.asyncio
async def test_text_chunker():
    """Test hierarchical text chunker."""
    from financial_rag.preprocessing import TextChunker
    
    chunker = TextChunker()
    
    text = """
    PART I
    ITEM 1A - Risk Factors
    Market Risk
    Our revenue depends on market conditions. We face significant exposure to market volatility.
    This could adversely affect our financial results.
    """
    
    chunks = await chunker.chunk_text(
        text=text,
        doc_id="test_doc",
        page=1,
        section="Risk Factors",
    )
    
    assert len(chunks) > 0
    assert all(chunk.token_count > 0 for chunk in chunks)
    assert all(chunk.section == "Risk Factors" for chunk in chunks)


@pytest.mark.asyncio
async def test_pdf_extractor():
    """Test PDF extractor (if test PDF exists)."""
    from financial_rag.preprocessing import PDFExtractor
    
    extractor = PDFExtractor()
    
    # Test with a sample PDF if available
    test_pdf = Path("tests/fixtures/sample.pdf")
    if test_pdf.exists():
        pages = await extractor.extract_from_file(str(test_pdf))
        assert len(pages) > 0
        assert all(page.page_number > 0 for page in pages)


def test_celery_app():
    """Test Celery app configuration."""
    from financial_rag.workers import celery_app
    
    assert celery_app is not None
    assert celery_app.conf.task_serializer == "json"
    assert "preprocessing" in [q.name for q in celery_app.conf.task_queues]


@pytest.mark.asyncio
async def test_hybrid_retriever_init():
    """Test hybrid retriever initialization."""
    from financial_rag.retrieval import HybridRetriever
    
    retriever = HybridRetriever()
    assert retriever.vector_weight == 0.7
    assert retriever.keyword_weight == 0.2
    assert retriever.recency_weight == 0.1


@pytest.mark.asyncio
async def test_document_processor_init():
    """Test document processor initialization."""
    from financial_rag.preprocessing import DocumentProcessor
    
    processor = DocumentProcessor()
    assert processor.pdf_extractor is not None
    assert processor.table_extractor is not None
    assert processor.chunker is not None
