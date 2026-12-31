"""Configuration management for BSE scraper."""

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Literal

import yaml


@dataclass
class CompanyConfig:
    """Configuration for a single company to scrape."""
    
    name: str
    bse_code: str
    display_name: str


@dataclass
class ScraperConfig:
    """Main configuration for BSE scraper."""
    
    companies: List[CompanyConfig]
    start_year: int = 2020
    end_year: int = field(default_factory=lambda: datetime.now().year)
    storage_backend: Literal["local", "s3"] = "local"
    storage_path: str = "./data/raw_documents"
    metadata_path: str = "./data/metadata"
    request_delay: float = 2.0
    retry_attempts: int = 3
    user_agent: str = "FinancialRAG-Scraper/1.0"
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.start_year > self.end_year:
            raise ValueError(
                f"Invalid date range: start_year ({self.start_year}) "
                f"must be <= end_year ({self.end_year})"
            )
        
        if not self.companies:
            raise ValueError("At least one company must be configured")
        
        # Validate all companies have required fields
        for company in self.companies:
            if not company.name or not company.bse_code:
                raise ValueError(
                    f"Company missing required fields: {company}"
                )
    
    @classmethod
    def from_file(cls, path: str) -> "ScraperConfig":
        """Load configuration from YAML file.
        
        Args:
            path: Path to YAML configuration file
            
        Returns:
            ScraperConfig instance
            
        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config is invalid
        """
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        
        with open(config_path, 'r') as f:
            data = yaml.safe_load(f)
        
        # Parse companies
        companies = [
            CompanyConfig(**company_data)
            for company_data in data.get('companies', [])
        ]
        
        # Parse scraping settings
        scraping = data.get('scraping', {})
        storage = data.get('storage', {})
        
        return cls(
            companies=companies,
            start_year=scraping.get('start_year', 2020),
            end_year=scraping.get('end_year', datetime.now().year),
            request_delay=scraping.get('request_delay', 2.0),
            retry_attempts=scraping.get('retry_attempts', 3),
            user_agent=scraping.get('user_agent', 'FinancialRAG-Scraper/1.0'),
            storage_backend=storage.get('backend', 'local'),
            storage_path=storage.get('path', './data/raw_documents'),
            metadata_path=storage.get('metadata_path', './data/metadata'),
        )
    
    @classmethod
    def from_env(cls) -> "ScraperConfig":
        """Load configuration from environment variables.
        
        Returns:
            ScraperConfig instance with defaults and env overrides
        """
        # Check if config file path is specified in env
        config_file = os.getenv('BSE_SCRAPER_CONFIG')
        if config_file:
            return cls.from_file(config_file)
        
        # Otherwise use environment variables with defaults
        # For MVP, we'll require a config file
        raise ValueError(
            "BSE_SCRAPER_CONFIG environment variable must be set "
            "to point to configuration YAML file"
        )
