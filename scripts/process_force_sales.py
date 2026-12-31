#!/usr/bin/env python3
"""Process Force Motors sales data PDF with dual chunking strategy."""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.financial_rag.preprocessing.document_service import DocumentProcessingService
import structlog

logger = structlog.get_logger()


async def main():
    """Process Force Motors sales data PDF."""
    
    # Initialize service with embeddings enabled
    service = DocumentProcessingService(use_embeddings=True)
    
    # Process the Force sales data PDF
    pdf_path = "data/Force_all_years/Sales-Data_merged.pdf"
    
    if not Path(pdf_path).exists():
        logger.error("pdf_not_found", path=pdf_path)
        print(f"❌ PDF not found: {pdf_path}")
        return
    
    logger.info("processing_force_sales_data", path=pdf_path)
    print(f"🚀 Processing Force Motors sales data: {pdf_path}")
    print("📊 Using 3-tier chunking strategy:")
    print("   1. Page-level: Each page as a chunk (primary for retrieval)")
    print("   2. Table-level: Complete tables (secondary for context)")
    print("   3. Row-level: Individual table rows (tertiary for precision)")
    print()
    
    # Process the PDF
    result = await service.process_pdf(
        file_path=pdf_path,
        company="FORCE_MOTORS",
        document_type="sales_data",
    )
    
    # Print results
    print("\n" + "="*60)
    print("PROCESSING RESULTS")
    print("="*60)
    
    if result["success"]:
        print(f"✅ Success!")
        print(f"📄 Document ID: {result['doc_id']}")
        print(f"🏢 Company: {result['company']}")
        print(f"📊 Total Chunks: {result['total_chunks']}")
        print(f"   - Text chunks: {result['text_chunks']}")
        print(f"   - Table chunks: {result['table_chunks']}")
        print(f"🔢 Embeddings generated: {result['embeddings_generated']}")
        print(f"⭐ Avg extraction quality: {result['avg_docling_quality']:.2f}")
        print(f"⏱️  Processing time: {result['processing_time_seconds']}s")
    else:
        print(f"❌ Failed: {result.get('error', 'Unknown error')}")
    
    print("="*60)
    
    logger.info("force_sales_processing_complete", **{k: v for k, v in result.items() if k != "error"})


if __name__ == "__main__":
    asyncio.run(main())
