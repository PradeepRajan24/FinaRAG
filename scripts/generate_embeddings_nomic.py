#!/usr/bin/env python3
"""Generate embeddings for existing chunks using Nomic."""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.financial_rag.database.session import AsyncSessionLocal
from src.financial_rag.database.models import Chunk
from src.financial_rag.retrieval.embeddings import EmbeddingService
from src.financial_rag.retrieval.vector_store import VectorStore
from sqlalchemy import select
import structlog

logger = structlog.get_logger()


async def main():
    """Generate embeddings for all chunks without embeddings."""
    
    print("🚀 Starting Nomic embedding generation...")
    
    # Initialize services
    embedding_service = EmbeddingService()
    vector_store = VectorStore()
    
    # Get all chunks without embeddings
    async with AsyncSessionLocal() as session:
        stmt = select(Chunk).where(Chunk.embedding_id == None)
        result = await session.execute(stmt)
        chunks = result.scalars().all()
        
        print(f"📊 Found {len(chunks)} chunks without embeddings")
        
        if not chunks:
            print("✅ All chunks already have embeddings!")
            return
        
        # Collect texts and metadata (skip very large chunks to avoid OOM)
        texts = []
        chunk_metadata = []
        skipped = 0
        
        for chunk in chunks:
            if chunk.text:
                # Skip chunks larger than 10k tokens to avoid OOM
                if chunk.token_count and chunk.token_count > 10000:
                    print(f"⚠️  Skipping large chunk {chunk.chunk_id} ({chunk.token_count} tokens)")
                    skipped += 1
                    continue
                    
                texts.append(chunk.text)
                chunk_metadata.append({
                    "doc_id": chunk.doc_id,
                    "chunk_id": chunk.chunk_id,
                    "type": chunk.type.value,
                    "page": chunk.page,
                })
        
        print(f"📝 Generating Nomic embeddings for {len(texts)} text chunks (skipped {skipped} large chunks)...")
        
        # Generate embeddings in smaller batches to avoid OOM
        batch_size = 16
        total_embedded = 0
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_metadata = chunk_metadata[i:i+batch_size]
            
            print(f"⏳ Processing batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}...")
            
            # Generate embeddings
            embeddings = await embedding_service.embed_batch(batch_texts)
            
            # Store in FAISS
            start_idx = vector_store.index.ntotal
            await vector_store.upsert_embeddings(embeddings, batch_metadata)
            
            # Update chunks with embedding IDs
            for j, chunk_meta in enumerate(batch_metadata):
                stmt = select(Chunk).where(Chunk.chunk_id == chunk_meta["chunk_id"])
                result = await session.execute(stmt)
                db_chunk = result.scalar_one_or_none()
                if db_chunk:
                    db_chunk.embedding_id = f"faiss_{start_idx + j}"
            
            await session.commit()
            total_embedded += len(batch_texts)
            print(f"✅ Embedded {total_embedded}/{len(texts)} chunks")
        
        print()
        print("="*60)
        print("NOMIC EMBEDDING GENERATION COMPLETE")
        print("="*60)
        print(f"✅ Total embeddings generated: {total_embedded}")
        print(f"📦 FAISS index size: {vector_store.index.ntotal} vectors")
        print(f"🔢 Embedding dimension: 768 (Nomic Embed v1.5)")
        print("="*60)


if __name__ == "__main__":
    asyncio.run(main())
