"""Document extraction using Docling."""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from pathlib import Path
import structlog

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.backend.docling_parse_backend import DoclingParseDocumentBackend

logger = structlog.get_logger()


@dataclass
class ExtractedChunk:
    """A chunk extracted from a document."""
    
    chunk_id: str
    doc_id: str
    type: str  # 'text', 'table', 'figure'
    page: int
    text: Optional[str]
    table_data: Optional[Dict[str, Any]]
    extraction_quality: float
    metadata: Dict[str, Any]


class DoclingExtractor:
    """Extract content from PDFs using Docling."""
    
    def __init__(self, use_ocr: bool = True):
        """
        Initialize Docling extractor.
        
        Args:
            use_ocr: Whether to use OCR for scanned PDFs (CPU friendly)
        """
        # Simple configuration - let Docling use defaults
        # This will use docling-parse backend which is CPU-friendly
        pipeline_options = PdfPipelineOptions(
            do_ocr=use_ocr,
            do_table_structure=True,  # Extract table structure
        )
        
        # Create converter with PDF format options
        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                    backend=DoclingParseDocumentBackend,  # Use docling-parse backend
                )
            }
        )
        
        logger.info(
            "docling_extractor_initialized",
            use_ocr=use_ocr,
            backend="docling-parse"
        )
    
    async def extract_document(
        self,
        file_path: str,
        doc_id: str,
    ) -> List[ExtractedChunk]:
        """
        Extract all content from a PDF document with 3-tier chunking strategy:
        1. Page-level chunks: Each page as a separate chunk (primary for retrieval)
        2. Table-level chunks: Complete tables with all rows (secondary for context)
        3. Row-level chunks: Individual table rows (tertiary for precision)
        
        Args:
            file_path: Path to PDF file
            doc_id: Document ID
            
        Returns:
            List of extracted chunks
        """
        logger.info("extracting_document", file_path=file_path, doc_id=doc_id)
        
        try:
            # Convert document
            result = self.converter.convert(file_path)
            
            chunks = []
            chunk_counter = 0
            
            # STRATEGY 1: Page-level chunks (primary for retrieval)
            # Get number of pages
            num_pages = len(result.document.pages) if hasattr(result.document, 'pages') else 1
            
            # Export full document markdown first
            full_markdown = result.document.export_to_markdown()
            
            # Split by page markers or use simple chunking
            # Since Docling doesn't provide per-page export, we'll chunk the markdown
            # by a reasonable size (~2000 chars per chunk to keep under 500 tokens)
            if full_markdown:
                chunk_size = 2000
                overlap = 200
                
                for i in range(0, len(full_markdown), chunk_size - overlap):
                    chunk_text = full_markdown[i:i + chunk_size]
                    
                    if chunk_text and len(chunk_text.strip()) > 0:
                        # Estimate page number based on position
                        page_num = min(int((i / len(full_markdown)) * num_pages) + 1, num_pages)
                        
                        page_chunk = ExtractedChunk(
                            chunk_id=f"{doc_id}_page_{i // (chunk_size - overlap)}",
                            doc_id=doc_id,
                            type="text",
                            page=page_num,
                            text=chunk_text,
                            table_data=None,
                            extraction_quality=0.9,
                            metadata={
                                "chunk_strategy": "page_level",
                                "chunk_index": i // (chunk_size - overlap),
                                "extraction_method": "docling_chunked_markdown",
                            }
                        )
                        chunks.append(page_chunk)
            
            # STRATEGY 2: Table-level chunks (secondary for context)
            # STRATEGY 3: Row-level chunks (tertiary for precision)
            if hasattr(result.document, 'tables') and result.document.tables:
                for table_idx, table in enumerate(result.document.tables):
                    # Get page number for table
                    page = 1
                    if hasattr(table, 'prov') and table.prov:
                        try:
                            # Docling's ProvenanceItem calls it page_no; reading .page left every table on page 1
                            page = getattr(table.prov[0], 'page_no', None) or getattr(table.prov[0], 'page', 1)
                        except (IndexError, AttributeError):
                            pass
                    
                    # Table-level chunk (full table)
                    table_text = table.export_to_markdown()
                    if table_text and len(table_text.strip()) > 0:
                        table_chunk = ExtractedChunk(
                            chunk_id=f"{doc_id}_table_{table_idx}",
                            doc_id=doc_id,
                            type="table",
                            page=page,
                            text=table_text,
                            table_data={"table_index": table_idx},
                            extraction_quality=0.85,
                            metadata={
                                "chunk_strategy": "table_level",
                                "table_index": table_idx,
                            }
                        )
                        chunks.append(table_chunk)
                    
                    # Row-level chunks (granular)
                    row_chunks = self._extract_table_row_chunks(
                        table=table,
                        doc_id=doc_id,
                        table_idx=table_idx,
                        chunk_counter=chunk_counter
                    )
                    chunks.extend(row_chunks)
                    chunk_counter += len(row_chunks)
            
            logger.info(
                "document_extracted",
                doc_id=doc_id,
                total_chunks=len(chunks),
                page_chunks=sum(1 for c in chunks if c.type == "text"),
                table_chunks=sum(1 for c in chunks if c.type == "table"),
                table_row_chunks=sum(1 for c in chunks if c.type == "table_row"),
            )
            
            return chunks
            
        except Exception as e:
            logger.error("extraction_failed", file_path=file_path, error=str(e))
            raise
    
    def _extract_table_row_chunks(
        self,
        table: Any,
        doc_id: str,
        table_idx: int,
        chunk_counter: int,
    ) -> List[ExtractedChunk]:
        """
        Extract row-level chunks from a table for granular retrieval.
        Each row becomes a searchable chunk with context from headers.
        
        Args:
            table: Docling table object
            doc_id: Document ID
            table_idx: Index of table in document
            chunk_counter: Current chunk counter
            
        Returns:
            List of row-level chunks
        """
        chunks = []
        
        try:
            # Export table to markdown and parse it
            table_text = table.export_to_markdown()
            
            if not table_text or len(table_text.strip()) == 0:
                logger.warning("empty_table_text", table_idx=table_idx)
                return chunks
            
            # Parse markdown table
            lines = [line.strip() for line in table_text.strip().split('\n') if line.strip()]
            
            if len(lines) < 2:
                logger.warning("insufficient_table_rows", table_idx=table_idx, lines=len(lines))
                return chunks
            
            # First line is headers
            header_line = lines[0]
            headers = [h.strip() for h in header_line.split('|') if h.strip()]
            
            # Skip separator line (usually line 1 with dashes)
            data_lines = [l for l in lines[1:] if not all(c in '-|: ' for c in l)]
            
            # Get page number if available - handle ProvenanceItem properly
            page = 1
            if hasattr(table, 'prov') and table.prov:
                try:
                    page = getattr(table.prov[0], 'page_no', None) or getattr(table.prov[0], 'page', 1)
                except (IndexError, AttributeError):
                    pass
            
            # Create a chunk for each data row
            for row_idx, row_line in enumerate(data_lines):
                row_values = [v.strip() for v in row_line.split('|') if v.strip()]
                
                if not row_values:
                    continue
                
                # Create searchable text: combine headers with values
                row_text_parts = []
                row_dict = {}
                
                for col_idx, (header, value) in enumerate(zip(headers, row_values)):
                    if header and value:
                        row_text_parts.append(f"{header}: {value}")
                        row_dict[header] = value
                
                if not row_text_parts:
                    continue
                
                row_text = " | ".join(row_text_parts)
                
                # Create chunk
                chunk = ExtractedChunk(
                    chunk_id=f"{doc_id}_table{table_idx}_row{row_idx}",
                    doc_id=doc_id,
                    type="table_row",
                    page=page,
                    text=row_text,
                    table_data={
                        "table_index": table_idx,
                        "row_index": row_idx,
                        "headers": headers,
                        "row_values": row_values,
                        "row_dict": row_dict,
                    },
                    extraction_quality=0.85,
                    metadata={
                        "chunk_strategy": "row_level",
                        "table_index": table_idx,
                        "row_index": row_idx,
                        "num_columns": len(headers),
                    }
                )
                chunks.append(chunk)
            
            logger.info(
                "table_rows_extracted",
                table_idx=table_idx,
                num_rows=len(chunks),
                num_columns=len(headers),
            )
            
        except Exception as e:
            logger.error("table_row_extraction_failed", table_idx=table_idx, error=str(e))
        
        return chunks
    
    def _table_to_text(self, table: Any) -> str:
        """Convert table to searchable text."""
        if not hasattr(table, 'data') or not table.data:
            return ""
        
        lines = []
        for row in table.data:
            lines.append(" | ".join(str(cell) for cell in row))
        
        return "\n".join(lines)
    
    def _table_to_dict(self, table: Any) -> Dict[str, Any]:
        """Convert table to structured JSON."""
        if not hasattr(table, 'data') or not table.data:
            return {"headers": [], "rows": []}
        
        data = table.data
        if len(data) == 0:
            return {"headers": [], "rows": []}
        
        # First row as headers
        headers = [str(cell) for cell in data[0]]
        rows = [[str(cell) for cell in row] for row in data[1:]]
        
        return {
            "headers": headers,
            "rows": rows,
        }
