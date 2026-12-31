"""Metadata tracking for scraper."""

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import structlog

logger = structlog.get_logger()


@dataclass
class DocumentMetadata:
    """Metadata for a downloaded document."""
    
    company_name: str
    company_code: str
    announcement_title: str
    announcement_date: str  # ISO format string
    download_date: str  # ISO format string
    file_path: str
    file_size: int
    source_url: str
    year: int


@dataclass
class ScrapeHistory:
    """History of scraping runs for a company."""
    
    company_name: str
    last_scrape_date: str  # ISO format string
    last_successful_date: Optional[str]  # ISO format string
    total_documents: int
    failed_downloads: List[str]


class MetadataTracker:
    """Tracker for document metadata and scrape history."""
    
    def __init__(self, metadata_path: str):
        """Initialize metadata tracker.
        
        Args:
            metadata_path: Directory path for metadata files
        """
        self.metadata_path = Path(metadata_path)
        self.metadata_path.mkdir(parents=True, exist_ok=True)
        
        self.metadata_file = self.metadata_path / "announcements_metadata.json"
        self.history_file = self.metadata_path / "scrape_history.json"
        
        logger.info(
            "metadata_tracker_initialized",
            metadata_path=str(self.metadata_path)
        )
    
    def add_document(self, metadata: DocumentMetadata):
        """Add document metadata.
        
        Args:
            metadata: DocumentMetadata instance
        """
        try:
            # Load existing metadata
            all_metadata = self._load_metadata()
            
            # Add new entry
            all_metadata.append(asdict(metadata))
            
            # Save back to file
            self._save_metadata(all_metadata)
            
            logger.info(
                "document_metadata_added",
                company=metadata.company_name,
                title=metadata.announcement_title[:50]
            )
            
        except Exception as e:
            logger.error(
                "failed_to_add_document_metadata",
                company=metadata.company_name,
                error=str(e)
            )
    
    def get_last_scrape_date(self, company: str) -> Optional[datetime]:
        """Get last successful scrape date for company.
        
        Args:
            company: Company name
            
        Returns:
            datetime of last successful scrape, or None
        """
        try:
            history = self._load_history()
            
            if company in history:
                date_str = history[company].get('last_successful_date')
                if date_str:
                    return datetime.fromisoformat(date_str)
            
            return None
            
        except Exception as e:
            logger.error(
                "failed_to_get_last_scrape_date",
                company=company,
                error=str(e)
            )
            return None
    
    def update_scrape_history(
        self,
        company: str,
        success: bool,
        doc_count: int,
        failed_urls: Optional[List[str]] = None
    ):
        """Update scrape history for a company.
        
        Args:
            company: Company name
            success: Whether scrape was successful
            doc_count: Number of documents downloaded
            failed_urls: List of failed download URLs
        """
        try:
            history = self._load_history()
            
            now = datetime.now().isoformat()
            
            if company not in history:
                history[company] = {
                    'company_name': company,
                    'last_scrape_date': now,
                    'last_successful_date': now if success else None,
                    'total_documents': doc_count,
                    'failed_downloads': failed_urls or []
                }
            else:
                history[company]['last_scrape_date'] = now
                if success:
                    history[company]['last_successful_date'] = now
                history[company]['total_documents'] = history[company].get('total_documents', 0) + doc_count
                
                # Update failed downloads
                existing_failed = history[company].get('failed_downloads', [])
                if failed_urls:
                    existing_failed.extend(failed_urls)
                history[company]['failed_downloads'] = existing_failed
            
            self._save_history(history)
            
            logger.info(
                "scrape_history_updated",
                company=company,
                success=success,
                doc_count=doc_count
            )
            
        except Exception as e:
            logger.error(
                "failed_to_update_scrape_history",
                company=company,
                error=str(e)
            )
    
    def get_all_metadata(self) -> List[DocumentMetadata]:
        """Get all document metadata.
        
        Returns:
            List of DocumentMetadata instances
        """
        try:
            all_metadata = self._load_metadata()
            return [
                DocumentMetadata(**item)
                for item in all_metadata
            ]
        except Exception as e:
            logger.error("failed_to_get_all_metadata", error=str(e))
            return []
    
    def get_company_metadata(self, company: str) -> List[DocumentMetadata]:
        """Get metadata for a specific company.
        
        Args:
            company: Company name
            
        Returns:
            List of DocumentMetadata instances for the company
        """
        all_metadata = self.get_all_metadata()
        return [
            meta for meta in all_metadata
            if meta.company_name == company
        ]
    
    def _load_metadata(self) -> List[dict]:
        """Load metadata from file.
        
        Returns:
            List of metadata dictionaries
        """
        if not self.metadata_file.exists():
            return []
        
        try:
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError:
            logger.warning("corrupted_metadata_file", file=str(self.metadata_file))
            return []
    
    def _save_metadata(self, metadata: List[dict]):
        """Save metadata to file.
        
        Args:
            metadata: List of metadata dictionaries
        """
        with open(self.metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def _load_history(self) -> Dict[str, dict]:
        """Load scrape history from file.
        
        Returns:
            Dictionary of company histories
        """
        if not self.history_file.exists():
            return {}
        
        try:
            with open(self.history_file, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError:
            logger.warning("corrupted_history_file", file=str(self.history_file))
            return {}
    
    def _save_history(self, history: Dict[str, dict]):
        """Save scrape history to file.
        
        Args:
            history: Dictionary of company histories
        """
        with open(self.history_file, 'w') as f:
            json.dump(history, f, indent=2)
