"""FAISS vector store for local embeddings."""

import os
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import faiss
import structlog

from ..config import settings

logger = structlog.get_logger()


class VectorStore:
    """FAISS-based vector store for document embeddings."""

    def __init__(self) -> None:
        """Initialize FAISS vector store."""
        self.index_path = Path(settings.faiss_index_path)
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        self.dimension = settings.faiss_dimension
        self.index_file = self.index_path / "index.faiss"
        self.metadata_file = self.index_path / "metadata.pkl"
        
        # Initialize or load index
        self.index = self._load_or_create_index()
        self.metadata = self._load_metadata()
        
        logger.info(
            "vector_store_initialized",
            dimension=self.dimension,
            vectors=self.index.ntotal,
            index_path=str(self.index_path),
        )

    def _load_or_create_index(self) -> faiss.Index:
        """Load existing index or create new one."""
        if self.index_file.exists():
            try:
                index = faiss.read_index(str(self.index_file))
                logger.info("faiss_index_loaded", vectors=index.ntotal)
                return index
            except Exception as e:
                logger.warning("faiss_load_failed", error=str(e))
        
        # Create new index with inner product (cosine similarity)
        index = faiss.IndexFlatIP(self.dimension)
        logger.info("faiss_index_created", dimension=self.dimension)
        return index

    def _load_metadata(self) -> List[Dict[str, Any]]:
        """Load metadata for indexed vectors."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "rb") as f:
                    metadata = pickle.load(f)
                logger.info("metadata_loaded", count=len(metadata))
                return metadata
            except Exception as e:
                logger.warning("metadata_load_failed", error=str(e))
        
        return []

    def _save_index(self) -> None:
        """Save index to disk."""
        try:
            faiss.write_index(self.index, str(self.index_file))
            logger.debug("faiss_index_saved", vectors=self.index.ntotal)
        except Exception as e:
            logger.error("faiss_save_failed", error=str(e))
            raise

    def _save_metadata(self) -> None:
        """Save metadata to disk."""
        try:
            with open(self.metadata_file, "wb") as f:
                pickle.dump(self.metadata, f)
            logger.debug("metadata_saved", count=len(self.metadata))
        except Exception as e:
            logger.error("metadata_save_failed", error=str(e))
            raise

    async def upsert_embeddings(
        self,
        embeddings: List[List[float]],
        metadata: List[Dict[str, Any]],
    ) -> bool:
        """
        Add or update embeddings in the index.
        
        Args:
            embeddings: List of embedding vectors
            metadata: List of metadata dicts (one per embedding)
            
        Returns:
            True if successful
        """
        if len(embeddings) != len(metadata):
            raise ValueError("Embeddings and metadata must have same length")
        
        logger.info("upserting_embeddings", count=len(embeddings))
        
        try:
            # Convert to numpy array and normalize for cosine similarity
            vectors = np.array(embeddings, dtype=np.float32)
            faiss.normalize_L2(vectors)
            
            # Add to index
            self.index.add(vectors)
            
            # Add metadata
            self.metadata.extend(metadata)
            
            # Save to disk
            self._save_index()
            self._save_metadata()
            
            logger.info(
                "embeddings_upserted",
                count=len(embeddings),
                total_vectors=self.index.ntotal,
            )
            
            return True
            
        except Exception as e:
            logger.error("upsert_failed", error=str(e))
            raise

    async def search(
        self,
        query_embedding: List[float],
        k: int = 8,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors.
        
        Args:
            query_embedding: Query vector
            k: Number of results to return
            filters: Optional metadata filters
            
        Returns:
            List of search results with metadata and scores
        """
        if self.index.ntotal == 0:
            logger.warning("search_on_empty_index")
            return []
        
        try:
            # Normalize query vector
            query_vector = np.array([query_embedding], dtype=np.float32)
            faiss.normalize_L2(query_vector)
            
            # Search (get more results for filtering)
            search_k = k * 3 if filters else k
            distances, indices = self.index.search(query_vector, search_k)
            
            # Build results
            results = []
            for distance, idx in zip(distances[0], indices[0]):
                if idx == -1:  # FAISS returns -1 for missing results
                    continue
                
                if idx >= len(self.metadata):
                    logger.warning("metadata_index_out_of_range", idx=idx)
                    continue
                
                result = {
                    **self.metadata[idx],
                    "score": float(distance),
                    "index": int(idx),
                }
                
                # Apply filters
                if filters:
                    if not self._matches_filters(result, filters):
                        continue
                
                results.append(result)
                
                if len(results) >= k:
                    break
            
            logger.info(
                "search_complete",
                k=k,
                results=len(results),
                filtered=bool(filters),
            )
            
            return results
            
        except Exception as e:
            logger.error("search_failed", error=str(e))
            raise

    def _matches_filters(
        self, result: Dict[str, Any], filters: Dict[str, Any]
    ) -> bool:
        """Check if result matches filters."""
        for key, value in filters.items():
            if key not in result:
                return False
            if result[key] != value:
                return False
        return True

    async def delete_by_doc_id(self, doc_id: str) -> int:
        """
        Delete all vectors for a document.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Number of vectors deleted
        """
        logger.info("deleting_vectors", doc_id=doc_id)
        
        # Find indices to delete
        indices_to_delete = [
            i for i, meta in enumerate(self.metadata)
            if meta.get("doc_id") == doc_id
        ]
        
        if not indices_to_delete:
            logger.warning("no_vectors_found", doc_id=doc_id)
            return 0
        
        # FAISS doesn't support deletion, so we rebuild the index
        # Keep all vectors except the ones to delete
        keep_indices = [
            i for i in range(self.index.ntotal)
            if i not in indices_to_delete
        ]
        
        if not keep_indices:
            # All vectors deleted, create new empty index
            self.index = faiss.IndexFlatIP(self.dimension)
            self.metadata = []
        else:
            # Rebuild index with remaining vectors
            vectors = np.array([
                self.index.reconstruct(int(i)) for i in keep_indices
            ], dtype=np.float32)
            
            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(vectors)
            
            self.metadata = [self.metadata[i] for i in keep_indices]
        
        # Save updated index
        self._save_index()
        self._save_metadata()
        
        logger.info(
            "vectors_deleted",
            doc_id=doc_id,
            count=len(indices_to_delete),
            remaining=self.index.ntotal,
        )
        
        return len(indices_to_delete)

    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        return {
            "total_vectors": self.index.ntotal,
            "dimension": self.dimension,
            "index_path": str(self.index_path),
            "metadata_count": len(self.metadata),
        }
