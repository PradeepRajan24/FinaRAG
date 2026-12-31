"""Storage manager with optional S3 support."""

import os
import aiofiles
from pathlib import Path
from typing import Optional, BinaryIO
from datetime import datetime, timedelta
import structlog

from ..config import settings

logger = structlog.get_logger()


class StorageManager:
    """Manages document storage with optional S3 backend."""

    def __init__(self) -> None:
        """Initialize storage manager."""
        self.use_s3 = settings.enable_s3_storage
        self.local_storage_path = Path("./data/documents")
        self.local_storage_path.mkdir(parents=True, exist_ok=True)

        if self.use_s3:
            self._init_s3_client()
        
        logger.info(
            "storage_initialized",
            backend="s3" if self.use_s3 else "local",
            path=str(self.local_storage_path) if not self.use_s3 else settings.s3_bucket_name,
        )

    def _init_s3_client(self) -> None:
        """Initialize S3 client if enabled."""
        try:
            import boto3
            from botocore.config import Config

            config = Config(
                region_name=settings.aws_region,
                signature_version="s3v4",
                retries={"max_attempts": 3, "mode": "adaptive"},
            )

            self.s3_client = boto3.client(
                "s3",
                aws_access_key_id=settings.aws_access_key_id,
                aws_secret_access_key=settings.aws_secret_access_key,
                endpoint_url=settings.s3_endpoint_url,
                config=config,
            )
            logger.info("s3_client_initialized", bucket=settings.s3_bucket_name)
        except Exception as e:
            logger.error("s3_init_failed", error=str(e))
            raise

    async def save_file(
        self, file_content: bytes, key: str, content_type: str = "application/pdf"
    ) -> str:
        """
        Save file to storage.
        
        Args:
            file_content: File bytes
            key: Storage key (e.g., "documents/doc123.pdf")
            content_type: MIME type
            
        Returns:
            Storage key/path
        """
        if self.use_s3:
            return await self._save_to_s3(file_content, key, content_type)
        else:
            return await self._save_to_local(file_content, key)

    async def _save_to_s3(
        self, file_content: bytes, key: str, content_type: str
    ) -> str:
        """Save file to S3."""
        try:
            self.s3_client.put_object(
                Bucket=settings.s3_bucket_name,
                Key=key,
                Body=file_content,
                ContentType=content_type,
                ServerSideEncryption="AES256",
            )
            logger.info("file_saved_to_s3", key=key, size=len(file_content))
            return key
        except Exception as e:
            logger.error("s3_save_failed", key=key, error=str(e))
            raise

    async def _save_to_local(self, file_content: bytes, key: str) -> str:
        """Save file to local filesystem."""
        file_path = self.local_storage_path / key
        file_path.parent.mkdir(parents=True, exist_ok=True)

        async with aiofiles.open(file_path, "wb") as f:
            await f.write(file_content)

        logger.info("file_saved_locally", path=str(file_path), size=len(file_content))
        return str(file_path)

    async def get_file(self, key: str) -> bytes:
        """
        Retrieve file from storage.
        
        Args:
            key: Storage key or path
            
        Returns:
            File bytes
        """
        if self.use_s3:
            return await self._get_from_s3(key)
        else:
            return await self._get_from_local(key)

    async def _get_from_s3(self, key: str) -> bytes:
        """Get file from S3."""
        try:
            response = self.s3_client.get_object(
                Bucket=settings.s3_bucket_name, Key=key
            )
            content = response["Body"].read()
            logger.info("file_retrieved_from_s3", key=key, size=len(content))
            return content
        except Exception as e:
            logger.error("s3_get_failed", key=key, error=str(e))
            raise

    async def _get_from_local(self, key: str) -> bytes:
        """Get file from local filesystem."""
        file_path = Path(key) if os.path.isabs(key) else self.local_storage_path / key

        async with aiofiles.open(file_path, "rb") as f:
            content = await f.read()

        logger.info("file_retrieved_locally", path=str(file_path), size=len(content))
        return content

    async def delete_file(self, key: str) -> bool:
        """
        Delete file from storage.
        
        Args:
            key: Storage key or path
            
        Returns:
            True if deleted successfully
        """
        if self.use_s3:
            return await self._delete_from_s3(key)
        else:
            return await self._delete_from_local(key)

    async def _delete_from_s3(self, key: str) -> bool:
        """Delete file from S3."""
        try:
            self.s3_client.delete_object(Bucket=settings.s3_bucket_name, Key=key)
            logger.info("file_deleted_from_s3", key=key)
            return True
        except Exception as e:
            logger.error("s3_delete_failed", key=key, error=str(e))
            return False

    async def _delete_from_local(self, key: str) -> bool:
        """Delete file from local filesystem."""
        try:
            file_path = Path(key) if os.path.isabs(key) else self.local_storage_path / key
            if file_path.exists():
                file_path.unlink()
                logger.info("file_deleted_locally", path=str(file_path))
                return True
            return False
        except Exception as e:
            logger.error("local_delete_failed", key=key, error=str(e))
            return False

    async def generate_presigned_url(
        self, key: str, expires_in: int = 3600
    ) -> Optional[str]:
        """
        Generate presigned URL for file access (S3 only).
        
        Args:
            key: Storage key
            expires_in: URL expiration in seconds
            
        Returns:
            Presigned URL or None if local storage
        """
        if not self.use_s3:
            logger.warning("presigned_url_not_supported_for_local_storage")
            return None

        try:
            url = self.s3_client.generate_presigned_url(
                "get_object",
                Params={"Bucket": settings.s3_bucket_name, "Key": key},
                ExpiresIn=expires_in,
            )
            logger.info("presigned_url_generated", key=key, expires_in=expires_in)
            return url
        except Exception as e:
            logger.error("presigned_url_failed", key=key, error=str(e))
            return None

    def get_file_path(self, key: str) -> str:
        """
        Get file path (for local storage) or key (for S3).
        
        Args:
            key: Storage key
            
        Returns:
            File path or S3 key
        """
        if self.use_s3:
            return key
        else:
            return str(self.local_storage_path / key)


# Global storage manager instance
_storage_manager: Optional[StorageManager] = None


def get_storage_manager() -> StorageManager:
    """Get global storage manager instance."""
    global _storage_manager
    if _storage_manager is None:
        _storage_manager = StorageManager()
    return _storage_manager
