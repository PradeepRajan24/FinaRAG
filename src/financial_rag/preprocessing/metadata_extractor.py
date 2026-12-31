"""
Metadata extraction for financial document chunks.
Extracts structured information like dates, companies, metrics, vehicle types.
"""

import re
from typing import Dict, List, Optional, Any
import structlog

logger = structlog.get_logger()


class MetadataExtractor:
    """Extract structured metadata from financial document text."""
    
    # Month patterns
    MONTHS = {
        "january": "01", "jan": "01",
        "february": "02", "feb": "02",
        "march": "03", "mar": "03",
        "april": "04", "apr": "04",
        "may": "05",
        "june": "06", "jun": "06",
        "july": "07", "jul": "07",
        "august": "08", "aug": "08",
        "september": "09", "sep": "09", "sept": "09",
        "october": "10", "oct": "10",
        "november": "11", "nov": "11",
        "december": "12", "dec": "12"
    }
    
    # Vehicle type patterns
    VEHICLE_TYPES = [
        "lcv", "light commercial vehicle", "light commercial vehicles",
        "scv", "small commercial vehicle", "small commercial vehicles",
        "uv", "utility vehicle", "utility vehicles",
        "suv", "sports utility vehicle", "sports utility vehicles",
        "tractor", "tractors"
    ]
    
    # Metric patterns
    METRICS = [
        "production", "sales", "export", "domestic",
        "units", "volume", "numbers", "data"
    ]
    
    # Company patterns
    COMPANIES = [
        "force motors", "force",
        "hyundai", "maruti", "tata", "mahindra"
    ]
    
    def extract_metadata(self, text: str, page: Optional[int] = None) -> Dict[str, Any]:
        """
        Extract all metadata from text.
        
        Args:
            text: Text to extract from
            page: Optional page number
            
        Returns:
            Dictionary with extracted metadata
        """
        metadata = {}
        
        # Extract temporal information
        years = self.extract_years(text)
        if years:
            metadata["years"] = years
            metadata["primary_year"] = years[0]  # First mentioned year
        
        months = self.extract_months(text)
        if months:
            metadata["months"] = months
            metadata["primary_month"] = months[0]  # First mentioned month
        
        # Extract entities
        vehicle_types = self.extract_vehicle_types(text)
        if vehicle_types:
            metadata["vehicle_types"] = vehicle_types
        
        metrics = self.extract_metrics(text)
        if metrics:
            metadata["metrics"] = metrics
        
        companies = self.extract_companies(text)
        if companies:
            metadata["companies"] = companies
            metadata["primary_company"] = companies[0]
        
        # Extract document type
        doc_type = self.extract_document_type(text)
        if doc_type:
            metadata["document_type"] = doc_type
        
        # Add page if provided
        if page is not None:
            metadata["page"] = page
        
        return metadata
    
    def extract_years(self, text: str) -> List[str]:
        """Extract years from text (2000-2099)."""
        pattern = r'\b(20[0-9]{2})\b'
        years = re.findall(pattern, text)
        # Return unique years in order of appearance
        seen = set()
        unique_years = []
        for year in years:
            if year not in seen:
                seen.add(year)
                unique_years.append(year)
        return unique_years
    
    def extract_months(self, text: str) -> List[str]:
        """Extract months from text."""
        text_lower = text.lower()
        found_months = []
        seen = set()
        
        for month_name, month_num in self.MONTHS.items():
            # Look for month name as whole word
            pattern = r'\b' + re.escape(month_name) + r'\b'
            if re.search(pattern, text_lower):
                if month_num not in seen:
                    seen.add(month_num)
                    found_months.append(month_num)
        
        return found_months
    
    def extract_vehicle_types(self, text: str) -> List[str]:
        """Extract vehicle types from text."""
        text_lower = text.lower()
        found_types = []
        seen = set()
        
        # Normalize vehicle types to standard abbreviations
        type_mapping = {
            "lcv": "LCV",
            "light commercial vehicle": "LCV",
            "light commercial vehicles": "LCV",
            "scv": "SCV",
            "small commercial vehicle": "SCV",
            "small commercial vehicles": "SCV",
            "uv": "UV",
            "utility vehicle": "UV",
            "utility vehicles": "UV",
            "suv": "SUV",
            "sports utility vehicle": "SUV",
            "sports utility vehicles": "SUV",
            "tractor": "TRACTOR",
            "tractors": "TRACTOR"
        }
        
        for vehicle_type in self.VEHICLE_TYPES:
            # Use word boundaries for better matching
            pattern = r'\b' + re.escape(vehicle_type) + r'\b'
            if re.search(pattern, text_lower):
                normalized = type_mapping.get(vehicle_type)
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    found_types.append(normalized)
        
        return found_types
    
    def extract_metrics(self, text: str) -> List[str]:
        """Extract metric types from text."""
        text_lower = text.lower()
        found_metrics = []
        seen = set()
        
        for metric in self.METRICS:
            pattern = r'\b' + re.escape(metric) + r'\b'
            if re.search(pattern, text_lower):
                if metric not in seen:
                    seen.add(metric)
                    found_metrics.append(metric)
        
        return found_metrics
    
    def extract_companies(self, text: str) -> List[str]:
        """Extract company names from text."""
        text_lower = text.lower()
        found_companies = []
        seen = set()
        
        for company in self.COMPANIES:
            pattern = r'\b' + re.escape(company) + r'\b'
            if re.search(pattern, text_lower):
                # Normalize to title case
                normalized = company.title()
                if normalized not in seen:
                    seen.add(normalized)
                    found_companies.append(normalized)
        
        return found_companies
    
    def extract_document_type(self, text: str) -> Optional[str]:
        """Extract document type from text."""
        text_lower = text.lower()
        
        if "production" in text_lower and "sales" in text_lower:
            return "monthly_report"
        elif "annual report" in text_lower:
            return "annual_report"
        elif "quarterly" in text_lower or "quarter" in text_lower:
            return "quarterly_report"
        elif "concall" in text_lower or "conference call" in text_lower:
            return "concall"
        
        return None
    
    def extract_date_context(self, text: str) -> Optional[str]:
        """
        Extract date context like 'March 2020' or 'Q1 2024'.
        Returns formatted date string if found.
        """
        # Pattern: Month Year
        month_year_pattern = r'\b(' + '|'.join(self.MONTHS.keys()) + r')\s+(20[0-9]{2})\b'
        match = re.search(month_year_pattern, text.lower())
        if match:
            month_name = match.group(1)
            year = match.group(2)
            month_num = self.MONTHS.get(month_name)
            return f"{year}-{month_num}"
        
        # Pattern: Year-Month (2020-03)
        iso_pattern = r'\b(20[0-9]{2})[-/](0[1-9]|1[0-2])\b'
        match = re.search(iso_pattern, text)
        if match:
            return f"{match.group(1)}-{match.group(2)}"
        
        return None


# Convenience function
def extract_chunk_metadata(text: str, page: Optional[int] = None) -> Dict[str, Any]:
    """
    Extract metadata from chunk text.
    
    Args:
        text: Chunk text
        page: Optional page number
        
    Returns:
        Dictionary with extracted metadata
    """
    extractor = MetadataExtractor()
    return extractor.extract_metadata(text, page)
