"""Document processing service - orchestrates Docling + ColPali + Database + Embeddings."""

import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional
from pathlib import Path
import structlog


from .docling_extractor import DoclingExtractor, ExtractedChunk
from ..database.models import Document, Chunk, ChunkType
from ..database.session import AsyncSessionLocal
from ..retrieval.embeddings import EmbeddingService
from ..retrieval.vector_store import VectorStore

logger = structlog.get_logger()


class DocumentProcessingService:
    """Orchestrates document processing pipeline."""
    
    def __init__(self, use_embeddings: bool = True):
        """
        Initialize document processing service.
        
        Args:
            use_embeddings: Whether to generate embeddings immediately
        """
        self.docling = DoclingExtractor()
        
        self.use_embeddings = use_embeddings
        if use_embeddings:
            self.embedding_service = EmbeddingService()
            self.vector_store = VectorStore()
        
        logger.info(
            "document_service_initialized",
            use_embeddings=use_embeddings,
        )
    
    async def process_pdf(
        self,
        file_path: str,
        company: Optional[str] = None,
        fiscal_quarter: Optional[str] = None,
        document_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Process a PDF document through the complete pipeline.
        
        Args:
            file_path: Path to PDF file
            company: Company name (e.g., "MARUTI")
            fiscal_quarter: Fiscal quarter (e.g., "Q2_FY24")
            document_type: Document type (e.g., "announcement", "annual_report")
            
        Returns:
            Processing result with statistics
        """
        start_time = datetime.utcnow()
        doc_id = str(uuid.uuid4())
        
        logger.info(
            "processing_pdf",
            doc_id=doc_id,
            file_path=file_path,
            company=company,
            fiscal_quarter=fiscal_quarter,
        )
        
        try:
            # 1. Extract content using Docling
            chunks = await self.docling.extract_document(file_path, doc_id)
            
            # 2. Store document metadata in database
            await self._store_document(
                doc_id=doc_id,
                file_path=file_path,
                company=company,
                fiscal_quarter=fiscal_quarter,
                document_type=document_type,
            )
            
            # 3. Store chunks in database
            await self._store_chunks(chunks)
            
            # 4. Generate embeddings and store in FAISS (if enabled)
            embeddings_generated = 0
            if self.use_embeddings:
                embeddings_generated = await self._generate_and_store_embeddings(doc_id, chunks)
            
            # Calculate statistics
            duration = (datetime.utcnow() - start_time).total_seconds()
            
            result = {
                "success": True,
                "doc_id": doc_id,
                "file_path": file_path,
                "company": company,
                "fiscal_quarter": fiscal_quarter,
                "total_chunks": len(chunks),
                "text_chunks": sum(1 for c in chunks if c.type == "text"),
                "table_chunks": sum(1 for c in chunks if c.type == "table"),
                "embeddings_generated": embeddings_generated,
                "avg_docling_quality": sum(c.extraction_quality for c in chunks) / len(chunks) if chunks else 0,
                "processing_time_seconds": round(duration, 2),
            }
            
            logger.info("pdf_processed_successfully", **result)
            return result
            
        except Exception as e:
            logger.error("pdf_processing_failed", doc_id=doc_id, file_path=file_path, error=str(e))
            return {
                "success": False,
                "doc_id": doc_id,
                "file_path": file_path,
                "error": str(e),
            }
    

    
    async def _store_document(
        self,
        doc_id: str,
        file_path: str,
        company: Optional[str],
        fiscal_quarter: Optional[str],
        document_type: Optional[str],
    ) -> None:
        """Store document metadata in database."""
        path = Path(file_path)
        
        async with AsyncSessionLocal() as session:
            document = Document(
                id=doc_id,
                filename=path.name,
                local_path=str(path.absolute()),
                mime_type="application/pdf",
                company=company,
                fiscal_quarter=fiscal_quarter,
                document_type=document_type,
                upload_date=datetime.utcnow(),
                processed_date=datetime.utcnow(),
                doc_metadata={
                    "file_size": path.stat().st_size,
                    "original_path": file_path,
                },
            )
            
            session.add(document)
            await session.commit()
            
            logger.info("document_stored", doc_id=doc_id, filename=path.name)
    
    async def _store_chunks(self, chunks: List[ExtractedChunk]) -> None:
        """Store chunks in database."""
        async with AsyncSessionLocal() as session:
            for chunk in chunks:
                # Map chunk type to enum
                chunk_type = ChunkType.TEXT
                if chunk.type == "table":
                    chunk_type = ChunkType.TABLE
                elif chunk.type == "table_row":
                    chunk_type = ChunkType.TABLE_ROW
                elif chunk.type == "figure":
                    chunk_type = ChunkType.FIGURE
                
                db_chunk = Chunk(
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    type=chunk_type,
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
            
            logger.info("chunks_stored", total_chunks=len(chunks))
    
    async def _generate_and_store_embeddings(
        self,
        doc_id: str,
        chunks: List[ExtractedChunk],
    ) -> int:
        """Generate embeddings for chunks and store in FAISS."""
        logger.info("generating_embeddings", doc_id=doc_id, num_chunks=len(chunks))
        
        # Collect texts to embed
        texts = []
        chunk_metadata = []
        
        for chunk in chunks:
            if chunk.text:
                texts.append(chunk.text)
                chunk_metadata.append({
                    "doc_id": doc_id,
                    "chunk_id": chunk.chunk_id,
                    "type": chunk.type,
                    "page": chunk.page,
                })
        
        if not texts:
            logger.warning("no_text_to_embed", doc_id=doc_id)
            return 0
        
        # Generate embeddings
        embeddings = await self.embedding_service.embed_batch(texts)
        
        # Store in FAISS
        await self.vector_store.upsert_embeddings(embeddings, chunk_metadata)
        
        # Update chunks with embedding IDs in database
        # Note: We query by chunk_id (unique string), not id (auto-increment integer)
        async with AsyncSessionLocal() as session:
            from sqlalchemy import select
            for i, chunk in enumerate(chunks):
                if chunk.text:
                    # Find the chunk in database by chunk_id (not id)
                    stmt = select(Chunk).where(Chunk.chunk_id == chunk.chunk_id)
                    result = await session.execute(stmt)
                    db_chunk = result.scalar_one_or_none()
                    if db_chunk:
                        # Store FAISS index as embedding_id
                        db_chunk.embedding_id = f"faiss_{self.vector_store.index.ntotal - len(texts) + texts.index(chunk.text)}"
            
            await session.commit()
        
        logger.info("embeddings_generated", doc_id=doc_id, count=len(embeddings))
        
        return len(embeddings)
    
    async def process_directory(
        self,
        directory: str,
        company: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Process all PDFs in a directory.
        
        Args:
            directory: Directory path containing PDFs
            company: Company name (optional, will try to infer from path)
            
        Returns:
            Processing summary
        """
        dir_path = Path(directory)
        pdf_files = list(dir_path.rglob("*.pdf"))
        
        logger.info("processing_directory", directory=directory, total_pdfs=len(pdf_files))
        
        results = []
        for pdf_file in pdf_files:
            # Try to infer metadata from path
            # Expected structure: data/screener_full/COMPANY/type/file.pdf
            parts = pdf_file.parts
            
            inferred_company = company
            document_type = None
            
            if "screener_full" in parts:
                idx = parts.index("screener_full")
                if idx + 1 < len(parts):
                    inferred_company = parts[idx + 1]
                if idx + 2 < len(parts):
                    document_type = parts[idx + 2]
            
            result = await self.process_pdf(
                file_path=str(pdf_file),
                company=inferred_company,
                document_type=document_type,
            )
            
            results.append(result)
        
        # Calculate summary
        successful = sum(1 for r in results if r["success"])
        failed = len(results) - successful
        total_chunks = sum(r.get("total_chunks", 0) for r in results if r["success"])
        
        summary = {
            "total_pdfs": len(pdf_files),
            "successful": successful,
            "failed": failed,
            "total_chunks": total_chunks,
            "results": results,
        }
        
        logger.info("directory_processed", **{k: v for k, v in summary.items() if k != "results"})
        
        return summary
