"""Storage backend abstraction for scraper."""

import re
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import structlog

logger = structlog.get_logger()


class StorageBackend(ABC):
    """Abstract base class for storage backends."""
    
    @abstractmethod
    def save_file(self, content: bytes, path: str) -> bool:
        """Save file to storage.
        
        Args:
            content: File content as bytes
            path: Storage path
            
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    def file_exists(self, path: str) -> bool:
        """Check if file exists in storage.
        
        Args:
            path: Storage path
            
        Returns:
            True if file exists, False otherwise
        """
        pass
    
    @abstractmethod
    def get_file_path(self, company: str, year: int, filename: str) -> str:
        """Generate storage path for a file.
        
        Args:
            company: Company name
            year: Year
            filename: Filename
            
        Returns:
            Full storage path
        """
        pass


class LocalStorage(StorageBackend):
    """Local filesystem storage backend."""
    
    def __init__(self, base_path: str):
        """Initialize local storage.
        
        Args:
            base_path: Base directory for storage
        """
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        logger.info("local_storage_initialized", base_path=str(self.base_path))
    
    def save_file(self, content: bytes, path: str) -> bool:
        """Save file to local filesystem.
        
        Args:
            content: File content as bytes
            path: Relative path from base_path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            full_path = self.base_path / path
            
            # Ensure parent directory exists
            full_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Write file
            with open(full_path, 'wb') as f:
                f.write(content)
            
            file_size = full_path.stat().st_size
            logger.info(
                "file_saved",
                path=str(full_path),
                size_bytes=file_size
            )
            
            return True
            
        except Exception as e:
            logger.error(
                "failed_to_save_file",
                path=path,
                error=str(e)
            )
            return False
    
    def file_exists(self, path: str) -> bool:
        """Check if file exists locally.
        
        Args:
            path: Relative path from base_path
            
        Returns:
            True if file exists, False otherwise
        """
        full_path = self.base_path / path
        return full_path.exists()
    
    def get_file_path(self, company: str, year: int, filename: str) -> str:
        """Generate local file path.
        
        Args:
            company: Company name
            year: Year
            filename: Filename
            
        Returns:
            Relative path from base_path
        """
        # Sanitize filename
        safe_filename = self._sanitize_filename(filename)
        
        # Check for collision and add unique identifier if needed
        relative_path = f"{company}/{year}/{safe_filename}"
        
        if self.file_exists(relative_path):
            # Add unique identifier
            name_parts = safe_filename.rsplit('.', 1)
            if len(name_parts) == 2:
                name, ext = name_parts
                unique_id = str(uuid.uuid4())[:8]
                safe_filename = f"{name}_{unique_id}.{ext}"
            else:
                unique_id = str(uuid.uuid4())[:8]
                safe_filename = f"{safe_filename}_{unique_id}"
            
            relative_path = f"{company}/{year}/{safe_filename}"
        
        return relative_path
    
    def _sanitize_filename(self, filename: str) -> str:
        """Sanitize filename to remove special characters.
        
        Args:
            filename: Original filename
            
        Returns:
            Sanitized filename
        """
        # Remove or replace special characters
        # Keep alphanumeric, dots, hyphens, underscores
        filename = re.sub(r'[^\w\s\-\.]', '_', filename)
        
        # Replace multiple spaces/underscores with single underscore
        filename = re.sub(r'[\s_]+', '_', filename)
        
        # Remove leading/trailing underscores and dots
        filename = filename.strip('_.')
        
        # Limit length
        if len(filename) > 200:
            name_parts = filename.rsplit('.', 1)
            if len(name_parts) == 2:
                name, ext = name_parts
                filename = f"{name[:190]}.{ext}"
            else:
                filename = filename[:200]
        
        return filename


class S3Storage(StorageBackend):
    """S3 storage backend (future implementation)."""
    
    def __init__(self, bucket_name: str, region: str = 'us-east-1'):
        """Initialize S3 storage.
        
        Args:
            bucket_name: S3 bucket name
            region: AWS region
        """
        self.bucket_name = bucket_name
        self.region = region
        raise NotImplementedError("S3 storage not yet implemented")
    
    def save_file(self, content: bytes, path: str) -> bool:
        """Save file to S3."""
        raise NotImplementedError("S3 storage not yet implemented")
    
    def file_exists(self, path: str) -> bool:
        """Check if file exists in S3."""
        raise NotImplementedError("S3 storage not yet implemented")
    
    def get_file_path(self, company: str, year: int, filename: str) -> str:
        """Generate S3 key."""
        raise NotImplementedError("S3 storage not yet implemented")


class StorageManager:
    """Manager for storage operations."""
    
    def __init__(self, backend: StorageBackend):
        """Initialize storage manager.
        
        Args:
            backend: Storage backend instance
        """
        self.backend = backend
    
    def save_announcement(
        self,
        company: str,
        year: int,
        announcement_title: str,
        content: bytes
    ) -> Optional[str]:
        """Save announcement PDF and return path.
        
        Args:
            company: Company name
            year: Year
            announcement_title: Announcement title (used for filename)
            content: PDF content as bytes
            
        Returns:
            Storage path if successful, None otherwise
        """
        # Generate filename from title
        filename = f"{announcement_title}.pdf"
        
        # Get storage path
        path = self.backend.get_file_path(company, year, filename)
        
        # Check if already exists
        if self.backend.file_exists(path):
            logger.info("file_already_exists", path=path)
            return path
        
        # Save file
        success = self.backend.save_file(content, path)
        
        if success:
            return path
        else:
            return None
