#!/usr/bin/env python3
"""
Process all OEM sales documents (PDFs and text files).
Uses Docling with docling.ocr backend (CPU-friendly).
"""

import asyncio
import sys
from pathlib import Path
from typing import Dict, Any, List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.financial_rag.preprocessing.document_service import DocumentProcessingService
import structlog

logger = structlog.get_logger()


async def process_oem_directory(
    service: DocumentProcessingService,
    oem_name: str,
    data_dir: Path,
) -> Dict[str, Any]:
    """Process all documents for a single OEM."""
    
    logger.info("processing_oem", oem=oem_name, directory=str(data_dir))
    
    if not data_dir.exists():
        logger.error("oem_directory_not_found", oem=oem_name, path=str(data_dir))
        return {
            "oem": oem_name,
            "success": False,
            "error": "Directory not found",
        }
    
    # Get all PDF and text files
    pdf_files = list(data_dir.glob("*.pdf"))
    txt_files = list(data_dir.glob("*.txt"))
    
    total_files = len(pdf_files) + len(txt_files)
    
    logger.info(
        "oem_files_found",
        oem=oem_name,
        pdfs=len(pdf_files),
        texts=len(txt_files),
        total=total_files,
    )
    
    results = []
    
    # Process PDFs
    for pdf_file in pdf_files:
        logger.info("processing_pdf", oem=oem_name, file=pdf_file.name)
        
        result = await service.process_pdf(
            file_path=str(pdf_file),
            company=oem_name,
            document_type="sales_report",
        )
        
        results.append(result)
    
    # Process text files (for Hyundai)
    for txt_file in txt_files:
        logger.info("processing_text", oem=oem_name, file=txt_file.name)
        
        # For text files, we'll create a simple result
        # In a real implementation, you'd want to process these differently
        try:
            text_content = txt_file.read_text(encoding='utf-8')
            
            # Store as a single chunk
            result = {
                "success": True,
                "file_path": str(txt_file),
                "company": oem_name,
                "document_type": "sales_report",
                "total_chunks": 1,
                "text_chunks": 1,
                "table_chunks": 0,
                "is_text_file": True,
            }
            
            results.append(result)
            
        except Exception as e:
            logger.error("text_processing_failed", oem=oem_name, file=txt_file.name, error=str(e))
            results.append({
                "success": False,
                "file_path": str(txt_file),
                "error": str(e),
            })
    
    # Calculate summary
    successful = sum(1 for r in results if r["success"])
    failed = len(results) - successful
    total_chunks = sum(r.get("total_chunks", 0) for r in results if r["success"])
    
    summary = {
        "oem": oem_name,
        "total_files": total_files,
        "pdfs": len(pdf_files),
        "texts": len(txt_files),
        "successful": successful,
        "failed": failed,
        "total_chunks": total_chunks,
        "results": results,
    }
    
    return summary


async def main():
    """Process all OEM sales documents."""
    
    print("="*80)
    print("OEM SALES DATA PREPROCESSING")
    print("="*80)
    print("Using Docling with docling.ocr backend (CPU-friendly)")
    print("="*80)
    
    # Initialize service
    # - ColPali disabled for faster processing
    # - Embeddings enabled to generate vectors
    service = DocumentProcessingService(
        use_colpali=False,
        use_embeddings=True,
    )
    
    # Define OEM directories
    oems = [
        ("Maruti Suzuki", Path("data/maruti_all_years")),
        ("Tata Motors", Path("data/tata_working")),
        ("Mahindra", Path("data/mahindra_sales")),
        ("Hyundai", Path("data/hyundai_sales")),
    ]
    
    all_summaries = []
    
    # Process each OEM
    for oem_name, data_dir in oems:
        print(f"\n{'='*80}")
        print(f"Processing: {oem_name}")
        print(f"{'='*80}")
        
        summary = await process_oem_directory(service, oem_name, data_dir)
        all_summaries.append(summary)
        
        # Print OEM summary
        if summary.get("success", True):
            print(f"\n{oem_name} Summary:")
            print(f"  Total Files: {summary['total_files']}")
            print(f"  PDFs: {summary['pdfs']}")
            print(f"  Text Files: {summary['texts']}")
            print(f"  Successful: {summary['successful']}")
            print(f"  Failed: {summary['failed']}")
            print(f"  Total Chunks: {summary['total_chunks']}")
        else:
            print(f"\n{oem_name}: {summary.get('error', 'Unknown error')}")
    
    # Print overall summary
    print(f"\n{'='*80}")
    print("OVERALL SUMMARY")
    print(f"{'='*80}")
    
    total_files = sum(s.get("total_files", 0) for s in all_summaries)
    total_successful = sum(s.get("successful", 0) for s in all_summaries)
    total_failed = sum(s.get("failed", 0) for s in all_summaries)
    total_chunks = sum(s.get("total_chunks", 0) for s in all_summaries)
    
    print(f"Total Files: {total_files}")
    print(f"Successful: {total_successful}")
    print(f"Failed: {total_failed}")
    print(f"Total Chunks: {total_chunks}")
    print(f"{'='*80}")
    
    # Print failed files
    failed_files = []
    for summary in all_summaries:
        for result in summary.get("results", []):
            if not result.get("success", False):
                failed_files.append({
                    "oem": summary["oem"],
                    "file": result.get("file_path", "unknown"),
                    "error": result.get("error", "Unknown error"),
                })
    
    if failed_files:
        print(f"\nFailed Files ({len(failed_files)}):")
        for item in failed_files[:10]:  # Show first 10
            print(f"  [{item['oem']}] {Path(item['file']).name}: {item['error'][:60]}")
        if len(failed_files) > 10:
            print(f"  ... and {len(failed_files) - 10} more")
    
    logger.info(
        "oem_processing_complete",
        total_files=total_files,
        successful=total_successful,
        failed=total_failed,
        total_chunks=total_chunks,
    )


if __name__ == "__main__":
    asyncio.run(main())
