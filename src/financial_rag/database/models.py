"""SQLAlchemy database models."""

from datetime import datetime
from typing import Optional
from sqlalchemy import (
    Column,
    String,
    Integer,
    Float,
    Text,
    DateTime,
    JSON,
    Enum,
    ForeignKey,
    Index,
    LargeBinary,
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
import enum

Base = declarative_base()


class ChunkType(str, enum.Enum):
    """Chunk content type."""

    TEXT = "text"
    TABLE = "table"
    TABLE_ROW = "table_row"
    FIGURE = "figure"


# ReportStatus and VerificationStatus enums will be added later for agentic RAG (Phase 3)


class Document(Base):
    """Financial document (PDF)."""

    __tablename__ = "documents"

    id = Column(String(36), primary_key=True)
    filename = Column(String(255), nullable=False)
    local_path = Column(String(512), nullable=False, unique=True)
    mime_type = Column(String(100), nullable=False)
    company = Column(String(255), nullable=True, index=True)
    fiscal_quarter = Column(String(20), nullable=True, index=True)
    document_type = Column(String(50), nullable=True)  # announcement, annual_report, concall
    upload_date = Column(DateTime, nullable=False, default=datetime.utcnow)
    processed_date = Column(DateTime, nullable=True)
    doc_metadata = Column(JSON, nullable=True)

    # Relationships
    chunks = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")

    __table_args__ = (Index("idx_company_quarter", "company", "fiscal_quarter"),)


class Chunk(Base):
    """Document chunk with embeddings."""

    __tablename__ = "chunks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    chunk_id = Column(String(100), nullable=False, unique=True, index=True)
    type = Column(Enum(ChunkType), nullable=False, default=ChunkType.TEXT)
    page = Column(Integer, nullable=True)
    text = Column(Text, nullable=True)
    table_json = Column(JSON, nullable=True)
    extraction_quality_docling = Column(Float, nullable=True)
    embedding_id = Column(String(100), nullable=True, index=True)  # Reference to vector DB
    embedding_vector = Column(LargeBinary, nullable=True)  # Actual embedding vector (768 floats as bytes)
    token_count = Column(Integer, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    chunk_metadata = Column(JSON, nullable=True)

    # Relationships
    document = relationship("Document", back_populates="chunks")

    __table_args__ = (
        Index("idx_doc_page", "doc_id", "page"),
        Index("idx_chunk_type", "type"),
    )


# Report, AuditLog, and CacheEntry tables will be added later for agentic RAG (Phase 3)
