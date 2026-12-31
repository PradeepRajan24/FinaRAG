"""Pydantic schemas for API requests and responses."""

from datetime import datetime
from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field, field_validator
from enum import Enum


# Task Decomposer Schemas
class TaskType(str, Enum):
    """Task type for decomposition."""

    RETRIEVE_TABLE = "retrieve_table"
    RETRIEVE_TEXT = "retrieve_text"
    CALCULATE = "calculate"
    ANALYZE = "analyze"


class DecomposedTask(BaseModel):
    """Single decomposed task."""

    task_id: str = Field(..., description="Unique task identifier")
    type: TaskType = Field(..., description="Task type")
    subquery: str = Field(..., description="Specific query for this task")
    index_hint: Optional[str] = Field(None, description="Index hint for retrieval")
    priority: int = Field(..., ge=1, le=10, description="Task priority (1-10)")


class TaskPlan(BaseModel):
    """Complete task decomposition plan."""

    tasks: List[DecomposedTask] = Field(..., max_length=8, description="List of tasks")
    query_hash: str = Field(..., description="Hash of original query")


# Chunk Schemas
class ChunkMetadata(BaseModel):
    """Chunk metadata."""

    doc_id: str
    chunk_id: str
    type: Literal["text", "table", "figure"]
    page: Optional[int] = None
    source_id: str
    extraction_quality: Optional[float] = None


class RetrievedChunk(BaseModel):
    """Retrieved chunk with content."""

    type: Literal["text", "table", "figure"]
    content: str | Dict[str, Any]
    source_id: str
    page: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None


class RetrievalResult(BaseModel):
    """Retrieval API response."""

    query: str
    results: List[RetrievedChunk]
    total_chunks: int
    retrieval_time_ms: int


# Agent Tool Schemas
class CalculatorInput(BaseModel):
    """Calculator tool input."""

    expression: str = Field(..., description="Mathematical expression to evaluate")


class CalculatorOutput(BaseModel):
    """Calculator tool output."""

    result: float | int
    expression: str
    success: bool
    error: Optional[str] = None


class TableQueryInput(BaseModel):
    """Table query tool input."""

    table_id: str = Field(..., description="Table chunk ID")
    operation: Literal["get_column", "sum", "filter", "aggregate"]
    params: Dict[str, Any] = Field(..., description="Operation parameters")


class TableQueryOutput(BaseModel):
    """Table query tool output."""

    result: Any
    table_id: str
    operation: str
    success: bool
    error: Optional[str] = None


# Agent Output Schemas
class MetricValue(BaseModel):
    """Single metric with sources."""

    value: float | int | str
    source_ids: List[str] = Field(..., min_length=1)
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)


class RiskItem(BaseModel):
    """Risk item with sources."""

    text: str
    severity: Literal["low", "medium", "high"]
    source_ids: List[str] = Field(..., min_length=1)


class ForecastOutput(BaseModel):
    """Forecast probabilities."""

    prob_up: float = Field(..., ge=0.0, le=1.0)
    prob_down: float = Field(..., ge=0.0, le=1.0)
    prob_neutral: float = Field(..., ge=0.0, le=1.0)
    basis: str
    source_ids: List[str]

    @field_validator("prob_neutral")
    @classmethod
    def validate_probabilities_sum(cls, v: float, info: Any) -> float:
        """Ensure probabilities sum to ~1.0."""
        prob_up = info.data.get("prob_up", 0.0)
        prob_down = info.data.get("prob_down", 0.0)
        total = prob_up + prob_down + v
        if not (0.99 <= total <= 1.01):
            raise ValueError(f"Probabilities must sum to 1.0, got {total}")
        return v


class AgentOutput(BaseModel):
    """Complete agent analysis output."""

    company: str
    metrics: Dict[str, MetricValue]
    sentiment: MetricValue
    risks: List[RiskItem]
    forecast: ForecastOutput
    recommendation: Literal["BUY", "HOLD", "SELL"]
    source_map: Dict[str, Dict[str, Any]]
    reasoning: str


# Verification Schemas
class VerificationIssue(BaseModel):
    """Single verification issue."""

    claim: str
    expected: Any
    actual: Any
    delta: Optional[float] = None
    severity: Literal["minor", "major", "critical"]


class VerificationResult(BaseModel):
    """Verification output."""

    verified: bool
    issues: List[VerificationIssue]
    total_claims: int
    verified_claims: int
    missing_sources: List[str]


# API Request/Response Schemas
class AnalyzeRequest(BaseModel):
    """Analysis request."""

    query: str = Field(..., min_length=10, max_length=500)
    document_ids: Optional[List[str]] = Field(None, description="Specific documents to analyze")
    company: Optional[str] = None
    fiscal_quarter: Optional[str] = None


class AnalyzeResponse(BaseModel):
    """Analysis response."""

    report_id: str
    status: Literal["pending", "processing", "completed", "failed"]
    message: str


class ReportResponse(BaseModel):
    """Report retrieval response."""

    report_id: str
    user_id: str
    company: Optional[str]
    query: str
    status: Literal["pending", "processing", "completed", "failed"]
    verification_status: Literal["not_verified", "verified", "failed"]
    created_at: datetime
    completed_at: Optional[datetime]
    report_data: Optional[AgentOutput] = None
    verification_result: Optional[VerificationResult] = None
    report_pdf_url: Optional[str] = None
    error_message: Optional[str] = None


class DocumentUploadResponse(BaseModel):
    """Document upload response."""

    document_id: str
    filename: str
    status: str
    message: str


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    timestamp: datetime
    services: Dict[str, bool]



# Agent Workflow Schemas
class Task(BaseModel):
    """Task for agent workflow."""

    task_id: str
    type: Literal["retrieve_table", "retrieve_text", "calculate", "analyze"]
    subquery: str
    priority: int
    dependencies: List[str] = Field(default_factory=list)


class MetricValue(BaseModel):
    """Financial metric with source grounding."""

    value: float
    unit: str
    source_ids: List[str]
    calculation: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class RiskFactor(BaseModel):
    """Risk factor identified in analysis."""

    text: str
    category: str
    severity: Literal["low", "medium", "high"]
    source_ids: List[str]


class Recommendation(BaseModel):
    """Investment recommendation."""

    action: Literal["BUY", "HOLD", "SELL"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str
    source_ids: List[str]
    time_horizon: Optional[str] = None


class AgentOutput(BaseModel):
    """Complete agent analysis output."""

    company: str
    fiscal_period: str
    metrics: Dict[str, MetricValue]
    trends: Dict[str, Any]
    risks: List[RiskFactor]
    recommendation: Recommendation
    source_map: Dict[str, Dict[str, Any]]


class VerificationIssue(BaseModel):
    """Issue found during verification."""

    claim: str
    issue_type: Literal["numeric_discrepancy", "missing_source", "invalid_source", "calculation_error"]
    severity: Literal["minor", "major", "critical"]
    claimed_value: Optional[Any] = None
    actual_value: Optional[Any] = None
    delta_percent: Optional[float] = None


class VerificationResult(BaseModel):
    """Result of output verification."""

    verified: bool
    total_claims: int
    verified_claims: int
    issues: List[VerificationIssue]
    has_critical_issues: bool
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# Report Schemas
class FinancialReport(BaseModel):
    """Complete financial analysis report."""

    report_id: str
    company: str
    query: str
    generated_at: datetime
    analysis: AgentOutput
    verification: VerificationResult
    metadata: Dict[str, Any]
