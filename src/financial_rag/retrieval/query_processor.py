"""
Rule-based Query Processor for Financial RAG
Handles query preprocessing, expansion, and entity extraction without LLM
"""

import re
from typing import List, Dict, Set, Optional, Tuple
from dataclasses import dataclass
import structlog

logger = structlog.get_logger()


@dataclass
class QueryEntities:
    """Extracted entities from query."""
    years: Set[str]
    months: Set[str]
    vehicle_types: Set[str]
    companies: Set[str]
    numbers: Set[str]
    financial_terms: Set[str]


class FinancialQueryProcessor:
    """Rule-based query processor for financial documents."""
    
    def __init__(self):
        """Initialize query processor with financial domain knowledge."""
        
        # Financial domain mappings
        self.vehicle_synonyms = {
            'lcv': ['light commercial vehicles', 'light commercial vehicle'],
            'scv': ['small commercial vehicles', 'small commercial vehicle'],
            'suv': ['sports utility vehicles', 'sports utility vehicle', 'sport utility vehicle'],
            'uv': ['utility vehicles', 'utility vehicle'],
            'cv': ['commercial vehicles', 'commercial vehicle'],
            'passenger': ['passenger vehicles', 'passenger vehicle', 'passenger cars'],
            'tractor': ['tractors', 'tractor'],
        }
        
        self.month_variations = {
            'january': ['jan', 'january2025', 'january2024', 'january 2025', 'january 2024'],
            'february': ['feb', 'february2025', 'february2024', 'february 2025', 'february 2024'],
            'march': ['mar', 'march2025', 'march2024', 'march 2025', 'march 2024'],
            'april': ['apr', 'april2025', 'april2024', 'april 2025', 'april 2024'],
            'may': ['may2025', 'may2024', 'may 2025', 'may 2024'],
            'june': ['jun', 'june2025', 'june2024', 'june 2025', 'june 2024'],
            'july': ['jul', 'july2025', 'july2024', 'july 2025', 'july 2024'],
            'august': ['aug', 'august2025', 'august2024', 'august 2025', 'august 2024'],
            'september': ['sep', 'sept', 'september2025', 'september2024', 'september 2025', 'september 2024'],
            'october': ['oct', 'october2025', 'october2024', 'october 2025', 'october 2024'],
            'november': ['nov', 'november2025', 'november2024', 'november 2025', 'november 2024'],
            'december': ['dec', 'december2025', 'december2024', 'december 2025', 'december 2024'],
        }
        
        self.financial_terms = {
            'sales': ['units sold', 'production', 'volume', 'sold', 'revenue'],
            'performance': ['results', 'numbers', 'data', 'figures', 'metrics'],
            'growth': ['increase', 'growth', 'rise', 'improvement'],
            'decline': ['decrease', 'drop', 'fall', 'reduction'],
            'units': ['pieces', 'vehicles', 'numbers'],
        }
        
        self.company_names = {
            'force motors': ['force', 'forcemot', 'force motor'],
            'tata': ['tata motors', 'tata motor'],
            'mahindra': ['mahindra & mahindra', 'm&m'],
            'maruti': ['maruti suzuki', 'maruti'],
            'hyundai': ['hyundai motor', 'hyundai motors'],
        }
        
        logger.info("query_processor_initialized")
    
    def extract_entities(self, query: str) -> QueryEntities:
        """Extract entities from query using rule-based approach."""
        
        query_lower = query.lower()
        
        # Extract years
        years = set(re.findall(r'\b(20\d{2})\b', query))
        
        # Extract months
        months = set()
        for month, variations in self.month_variations.items():
            if month in query_lower or any(var in query_lower for var in variations):
                months.add(month)
        
        # Extract vehicle types
        vehicle_types = set()
        for vehicle, synonyms in self.vehicle_synonyms.items():
            if vehicle in query_lower or any(syn in query_lower for syn in synonyms):
                vehicle_types.add(vehicle)
        
        # Extract companies
        companies = set()
        for company, variations in self.company_names.items():
            if company in query_lower or any(var in query_lower for var in variations):
                companies.add(company)
        
        # Extract numbers (potential sales figures)
        numbers = set(re.findall(r'\b(\d{1,3}(?:,\d{3})*|\d+)\b', query))
        
        # Extract financial terms
        financial_terms = set()
        for term, synonyms in self.financial_terms.items():
            if term in query_lower or any(syn in query_lower for syn in synonyms):
                financial_terms.add(term)
        
        entities = QueryEntities(
            years=years,
            months=months,
            vehicle_types=vehicle_types,
            companies=companies,
            numbers=numbers,
            financial_terms=financial_terms
        )
        
        logger.debug(
            "entities_extracted",
            years=list(years),
            months=list(months),
            vehicles=list(vehicle_types),
            companies=list(companies),
            numbers=list(numbers),
            financial=list(financial_terms)
        )
        
        return entities
    
    def normalize_query(self, query: str) -> str:
        """Normalize query to match document format."""
        
        normalized = query.lower()
        
        # Fix common spacing issues in dates
        # "February 2025" → "February2025"
        normalized = re.sub(r'\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+(20\d{2})\b', 
                           r'\1\2', normalized)
        
        # Expand abbreviations
        abbreviation_map = {
            r'\blcv\b': 'light commercial vehicles',
            r'\bscv\b': 'small commercial vehicles',
            r'\bsuv\b': 'sports utility vehicles',
            r'\buv\b': 'utility vehicles',
            r'\bcv\b': 'commercial vehicles',
        }
        
        for abbrev, expansion in abbreviation_map.items():
            normalized = re.sub(abbrev, expansion, normalized)
        
        return normalized
    
    def generate_query_variations(self, query: str) -> List[str]:
        """Generate multiple query variations for better recall."""
        
        entities = self.extract_entities(query)
        variations = [query]  # Original query
        
        # Add normalized version
        normalized = self.normalize_query(query)
        if normalized != query.lower():
            variations.append(normalized)
        
        # Generate variations based on extracted entities
        if entities.months and entities.years:
            for month in entities.months:
                for year in entities.years:
                    # Add concatenated version: "February2025"
                    variations.append(f"{month}{year}")
                    # Add spaced version: "February 2025"
                    variations.append(f"{month} {year}")
        
        # Add vehicle type expansions
        if entities.vehicle_types:
            for vehicle in entities.vehicle_types:
                if vehicle in self.vehicle_synonyms:
                    for synonym in self.vehicle_synonyms[vehicle]:
                        # Replace vehicle type with synonym
                        variation = query.lower().replace(vehicle, synonym)
                        variations.append(variation)
        
        # Add number-focused queries
        if entities.numbers:
            for number in entities.numbers:
                variations.append(f"{number} units")
                if entities.months and entities.years:
                    for month in entities.months:
                        for year in entities.years:
                            variations.append(f"{number} {month}{year}")
        
        # Remove duplicates while preserving order
        unique_variations = []
        seen = set()
        for var in variations:
            if var.lower() not in seen:
                unique_variations.append(var)
                seen.add(var.lower())
        
        logger.debug("query_variations_generated", count=len(unique_variations), variations=unique_variations[:5])
        
        return unique_variations[:10]  # Limit to 10 variations
    
    def get_search_filters(self, query: str) -> Dict[str, Optional[str]]:
        """Extract search filters from query."""
        
        entities = self.extract_entities(query)
        
        filters = {}
        
        # Year filter
        if entities.years:
            # Use the most recent year if multiple
            filters['year_filter'] = max(entities.years)
        
        # Company filter
        if entities.companies:
            # Use first company found
            filters['company_filter'] = list(entities.companies)[0]
        
        return filters
    
    def prioritize_queries(self, query: str, variations: List[str]) -> List[Tuple[str, float]]:
        """Prioritize query variations based on specificity."""
        
        entities = self.extract_entities(query)
        
        prioritized = []
        
        for variation in variations:
            score = 1.0  # Base score
            
            # Boost queries with specific numbers
            if entities.numbers and any(num in variation for num in entities.numbers):
                score += 0.3
            
            # Boost queries with concatenated dates (February2025)
            if re.search(r'\b(january|february|march|april|may|june|july|august|september|october|november|december)20\d{2}\b', variation.lower()):
                score += 0.2
            
            # Boost queries with expanded vehicle types
            expanded_vehicles = []
            for vehicle in entities.vehicle_types:
                if vehicle in self.vehicle_synonyms:
                    expanded_vehicles.extend(self.vehicle_synonyms[vehicle])
            
            if any(vehicle in variation.lower() for vehicle in expanded_vehicles):
                score += 0.1
            
            prioritized.append((variation, score))
        
        # Sort by score (descending)
        prioritized.sort(key=lambda x: x[1], reverse=True)
        
        return prioritized


def process_query_for_search(query: str) -> Dict:
    """
    Main function to process a query for search.
    Returns processed queries and filters.
    """
    
    processor = FinancialQueryProcessor()
    
    # Extract entities
    entities = processor.extract_entities(query)
    
    # Generate variations
    variations = processor.generate_query_variations(query)
    
    # Get filters
    filters = processor.get_search_filters(query)
    
    # Prioritize queries
    prioritized = processor.prioritize_queries(query, variations)
    
    return {
        'original_query': query,
        'entities': entities,
        'query_variations': [q for q, _ in prioritized],
        'prioritized_queries': prioritized,
        'filters': filters,
        'top_query': prioritized[0][0] if prioritized else query
    }