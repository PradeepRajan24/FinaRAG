#!/usr/bin/env python3
"""Process all scraped PDF documents."""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.financial_rag.preprocessing.document_service import DocumentProcessingService
import structlog

logger = structlog.get_logger()


async def main():
    """Process all documents in data/screener_full/."""
    
    # Initialize service (ColPali disabled for faster processing in MVP)
    service = DocumentProcessingService(use_colpali=False)
    
    # Process all PDFs in screener_full directory
    data_dir = Path("data/screener_full")
    
    if not data_dir.exists():
        logger.error("data_directory_not_found", path=str(data_dir))
        return
    
    logger.info("starting_document_processing", directory=str(data_dir))
    
    # Process directory
    summary = await service.process_directory(str(data_dir))
    
    # Print summary
    print("\n" + "="*60)
    print("DOCUMENT PROCESSING SUMMARY")
    print("="*60)
    print(f"Total PDFs: {summary['total_pdfs']}")
    print(f"Successful: {summary['successful']}")
    print(f"Failed: {summary['failed']}")
    print(f"Total Chunks: {summary['total_chunks']}")
    print("="*60)
    
    # Print failed documents
    if summary['failed'] > 0:
        print("\nFailed Documents:")
        for result in summary['results']:
            if not result['success']:
                print(f"  - {result['file_path']}: {result.get('error', 'Unknown error')}")
    
    logger.info("document_processing_complete", **{k: v for k, v in summary.items() if k != "results"})


if __name__ == "__main__":
    asyncio.run(main())
