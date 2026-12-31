#!/usr/bin/env python3
"""Add metadata to existing chunks in database."""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.financial_rag.database.session import AsyncSessionLocal
from src.financial_rag.database.models import Chunk
from src.financial_rag.preprocessing.metadata_extractor import MetadataExtractor
from sqlalchemy import select, update
import structlog

logger = structlog.get_logger()


async def add_metadata_to_chunks():
    """Add metadata to all existing chunks."""
    
    print("="*70)
    print("ADDING METADATA TO EXISTING CHUNKS")
    print("="*70)
    print()
    
    extractor = MetadataExtractor()
    
    async with AsyncSessionLocal() as session:
        # Get all chunks
        result = await session.execute(select(Chunk))
        chunks = result.scalars().all()
        
        print(f"📊 Found {len(chunks)} chunks to process")
        print()
        
        updated_count = 0
        chunks_with_metadata = 0
        
        for i, chunk in enumerate(chunks, 1):
            if i % 100 == 0:
                print(f"Processing chunk {i}/{len(chunks)}...")
            
            # Extract metadata from text
            metadata = extractor.extract_metadata(chunk.text, page=chunk.page)
            
            if metadata:
                # Update chunk metadata
                chunk.chunk_metadata = metadata
                chunks_with_metadata += 1
                updated_count += 1
        
        # Commit all updates
        await session.commit()
        
        print()
        print("="*70)
        print("METADATA ADDITION COMPLETE")
        print("="*70)
        print(f"✅ Total chunks processed: {len(chunks)}")
        print(f"✅ Chunks with metadata: {chunks_with_metadata}")
        print(f"✅ Chunks updated: {updated_count}")
        print()
        
        # Show sample metadata
        print("Sample Metadata (first 5 chunks with metadata):")
        print("-" * 70)
        
        sample_count = 0
        for chunk in chunks:
            if chunk.chunk_metadata and sample_count < 5:
                print(f"\nChunk ID: {chunk.chunk_id}")
                print(f"Type: {chunk.type.value}")
                print(f"Page: {chunk.page}")
                print(f"Text: {chunk.text[:100]}...")
                print(f"Metadata: {chunk.chunk_metadata}")
                sample_count += 1
        
        print()
        print("="*70)


if __name__ == "__main__":
    asyncio.run(add_metadata_to_chunks())
