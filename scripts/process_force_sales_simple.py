#!/usr/bin/env python3
"""Process Force Motors sales data PDF - SIMPLE VERSION (document-level only)."""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.financial_rag.preprocessing.docling_extractor import DoclingExtractor, ExtractedChunk
from src.financial_rag.database.models import Document, Chunk, ChunkType
from src.financial_rag.database.session import AsyncSessionLocal
from datetime import datetime
import uuid
import structlog

logger = structlog.get_logger()


async def main():
    """Process Force Motors sales data PDF - simple version."""
    
    pdf_path = "data/Force_all_years/Sales-Data_merged.pdf"
    doc_id = str(uuid.uuid4())
    
    if not Path(pdf_path).exists():
        logger.error("pdf_not_found", path=pdf_path)
        print(f"❌ PDF not found: {pdf_path}")
        return
    
    print(f"🚀 Processing Force Motors sales data: {pdf_path}")
    print("📄 Simple mode: Document-level chunk only (no row-level)")
    print()
    
    # 1. Extract with Docling
    print("⏳ Extracting document with Docling...")
    extractor = DoclingExtractor(use_ocr=True)
    result = extractor.converter.convert(pdf_path)
    
    # Get markdown
    markdown_text = result.document.export_to_markdown()
    print(f"✅ Extracted {len(markdown_text)} characters")
    
    # Create single chunk
    chunk = ExtractedChunk(
        chunk_id=f"{doc_id}_doc_full",
        doc_id=doc_id,
        type="text",
        page=1,
        text=markdown_text,
        table_data=None,
        extraction_quality=0.9,
        metadata={
            "num_pages": len(result.document.pages) if hasattr(result.document, 'pages') else 1,
            "extraction_method": "docling_markdown",
            "chunk_strategy": "document_level",
        }
    )
    
    # 2. Store in database
    print("⏳ Storing in database...")
    async with AsyncSessionLocal() as session:
        # Store document
        document = Document(
            id=doc_id,
            filename=Path(pdf_path).name,
            local_path=str(Path(pdf_path).absolute()),
            mime_type="application/pdf",
            company="FORCE_MOTORS",
            fiscal_quarter=None,
            document_type="sales_data",
            upload_date=datetime.utcnow(),
            processed_date=datetime.utcnow(),
            doc_metadata={
                "file_size": Path(pdf_path).stat().st_size,
                "original_path": pdf_path,
            },
        )
        session.add(document)
        
        # Store chunk
        db_chunk = Chunk(
            doc_id=chunk.doc_id,
            chunk_id=chunk.chunk_id,
            type=ChunkType.TEXT,
            page=chunk.page,
            text=chunk.text,
            table_json=chunk.table_data,
            extraction_quality_docling=chunk.extraction_quality,
            token_count=len(chunk.text.split()) if chunk.text else 0,
            created_at=datetime.utcnow(),
            chunk_metadata=chunk.metadata,
        )
        session.add(db_chunk)
        
        await session.commit()
    
    print(f"✅ Stored document and chunk")
    print()
    print("="*60)
    print("PROCESSING COMPLETE")
    print("="*60)
    print(f"📄 Document ID: {doc_id}")
    print(f"📊 Chunks: 1 (document-level)")
    print(f"📝 Text length: {len(markdown_text)} characters")
    print(f"🔢 Token count: {len(markdown_text.split())} tokens")
    print("="*60)


if __name__ == "__main__":
    asyncio.run(main())
