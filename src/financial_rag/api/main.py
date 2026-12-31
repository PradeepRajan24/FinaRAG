"""FastAPI application entry point."""

from contextlib import asynccontextmanager
from datetime import datetime
from typing import AsyncGenerator
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession
import structlog
import time

from ..config import settings
from ..database import init_db, get_db
from ..schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    ReportResponse,
    DocumentUploadResponse,
    HealthResponse,
)
from .. import __version__

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager."""
    # Startup
    await init_db()
    yield
    # Shutdown
    pass


app = FastAPI(
    title="Financial RAG Analyzer",
    description="Agentic RAG system for financial document analysis",
    version=__version__,
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.is_development else [],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all requests with timing."""
    start_time = time.time()
    
    logger.info(
        "request_start",
        method=request.method,
        path=request.url.path,
        client=request.client.host if request.client else None,
    )
    
    try:
        response = await call_next(request)
        
        duration_ms = (time.time() - start_time) * 1000
        
        logger.info(
            "request_complete",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
        )
        
        return response
        
    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        
        logger.error(
            "request_failed",
            method=request.method,
            path=request.url.path,
            error=str(e),
            duration_ms=duration_ms,
        )
        
        raise


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    # TODO: Add actual service checks
    return HealthResponse(
        status="healthy",
        version=__version__,
        timestamp=datetime.utcnow(),
        services={
            "database": True,
            "redis": True,
            "s3": True,
            "pinecone": True,
        },
    )


@app.get("/metrics")
async def get_metrics():
    """Get application metrics."""
    from ..monitoring import metrics_tracker
    
    return metrics_tracker.get_metrics()


@app.post("/api/v1/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    company: str | None = None,
    fiscal_quarter: str | None = None,
    db: AsyncSession = Depends(get_db),
) -> DocumentUploadResponse:
    """Upload a financial document for processing."""
    import uuid
    from ..storage import get_storage_manager
    from ..workers.tasks import process_document_task
    
    # Validate file
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    # Check file size (50MB limit)
    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File size exceeds 50MB limit")
    
    # Generate document ID
    doc_id = str(uuid.uuid4())
    
    # Save file to storage
    storage = get_storage_manager()
    storage_key = f"documents/{doc_id}/{file.filename}"
    file_path = await storage.save_file(content, storage_key, "application/pdf")
    
    # Queue processing task
    task = process_document_task.delay(
        doc_id=doc_id,
        file_path=file_path,
        company=company,
        fiscal_quarter=fiscal_quarter,
    )
    
    return DocumentUploadResponse(
        document_id=doc_id,
        filename=file.filename,
        status="processing",
        message=f"Document queued for processing. Task ID: {task.id}",
    )


@app.post("/api/v1/analyze", response_model=AnalyzeResponse)
async def analyze(
    request: AnalyzeRequest,
    db: AsyncSession = Depends(get_db),
) -> AnalyzeResponse:
    """Analyze financial documents and generate report."""
    import uuid
    import structlog
    from ..database.models import Report, ReportStatus
    from ..agents import AgentService
    
    logger = structlog.get_logger()
    
    # Create report record
    report_id = str(uuid.uuid4())
    report = Report(
        id=report_id,
        user_id="system",  # TODO: Get from auth
        company=request.company,
        query=request.query,
        status=ReportStatus.PENDING,
    )
    
    db.add(report)
    await db.commit()
    
    try:
        # Run agent analysis
        logger.info("starting_analysis", report_id=report_id, query=request.query)
        
        from ..monitoring import metrics_tracker
        
        start_time = time.time()
        metrics_tracker.increment("analysis.started")
        
        agent_service = AgentService()
        
        # Build filters
        filters = {}
        if request.company:
            filters["company"] = request.company
        if request.fiscal_quarter:
            filters["fiscal_quarter"] = request.fiscal_quarter
        
        # Run analysis
        financial_report = await agent_service.analyze_query(
            query=request.query,
            company=request.company,
            filters=filters if filters else None,
        )
        
        # Track metrics
        duration_ms = (time.time() - start_time) * 1000
        metrics_tracker.histogram("analysis.duration_ms", duration_ms)
        metrics_tracker.increment("analysis.completed")
        
        if financial_report.verification.verified:
            metrics_tracker.increment("analysis.verified")
        else:
            metrics_tracker.increment("analysis.verification_failed")
        
        # Update report with results
        report.status = ReportStatus.COMPLETED if financial_report.verification.verified else ReportStatus.FAILED
        report.report_json = financial_report.dict()
        report.verification_status = financial_report.verification.dict()
        report.completed_at = datetime.utcnow()
        
        await db.commit()
        
        logger.info(
            "analysis_complete",
            report_id=report_id,
            verified=financial_report.verification.verified,
            duration_ms=duration_ms,
        )
        
        return AnalyzeResponse(
            report_id=report_id,
            status="completed" if financial_report.verification.verified else "completed_with_issues",
            message=f"Analysis complete. Verified: {financial_report.verification.verified}",
        )
        
    except Exception as e:
        logger.error("analysis_failed", report_id=report_id, error=str(e))
        
        from ..monitoring import metrics_tracker
        metrics_tracker.increment("analysis.failed")
        
        # Update report status
        report.status = ReportStatus.FAILED
        report.error_message = str(e)
        await db.commit()
        
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {str(e)}"
        )


@app.get("/api/v1/reports/{report_id}", response_model=ReportResponse)
async def get_report(
    report_id: str,
    db: AsyncSession = Depends(get_db),
) -> ReportResponse:
    """Get analysis report by ID."""
    from sqlalchemy import select
    from ..database.models import Report
    
    result = await db.execute(select(Report).where(Report.id == report_id))
    report = result.scalar_one_or_none()
    
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    
    if report.status.value == "pending":
        raise HTTPException(status_code=202, detail="Report is still processing")
    
    if report.status.value == "failed":
        raise HTTPException(
            status_code=500,
            detail=f"Report generation failed: {report.error_message}"
        )
    
    # Return report data
    return ReportResponse(
        report_id=report.id,
        company=report.company,
        query=report.query,
        status=report.status.value,
        created_at=report.created_at,
        completed_at=report.completed_at,
        report_data=report.report_json,
        verification=report.verification_status,
    )


@app.get("/api/v1/reports/{report_id}/status")
async def get_report_status(
    report_id: str,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Get report processing status."""
    from sqlalchemy import select
    from ..database.models import Report
    
    result = await db.execute(select(Report).where(Report.id == report_id))
    report = result.scalar_one_or_none()
    
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    
    return {
        "report_id": report.id,
        "status": report.status.value,
        "created_at": report.created_at.isoformat(),
        "completed_at": report.completed_at.isoformat() if report.completed_at else None,
    }


@app.get("/api/v1/reports/{report_id}/pdf")
async def download_report_pdf(
    report_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Download report as PDF."""
    from fastapi.responses import Response
    from sqlalchemy import select
    from ..database.models import Report
    from ..agents import AgentService
    from ..schemas import FinancialReport
    
    result = await db.execute(select(Report).where(Report.id == report_id))
    report = result.scalar_one_or_none()
    
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    
    if report.status.value != "completed":
        raise HTTPException(status_code=400, detail="Report not completed yet")
    
    # Convert report_json to FinancialReport
    financial_report = FinancialReport(**report.report_json)
    
    # Generate PDF
    agent_service = AgentService()
    pdf_bytes = await agent_service.generate_pdf(financial_report)
    
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f"attachment; filename=report_{report_id}.pdf"
        },
    )


@app.post("/api/v1/retrieval/search")
async def search_documents(
    query: str,
    k: int = 8,
    company: str | None = None,
    fiscal_quarter: str | None = None,
) -> dict:
    """Test retrieval endpoint (for debugging)."""
    from ..retrieval import HybridRetriever
    
    retriever = HybridRetriever()
    
    filters = {}
    if company:
        filters["company"] = company
    if fiscal_quarter:
        filters["fiscal_quarter"] = fiscal_quarter
    
    results = await retriever.retrieve(
        query=query,
        k=k,
        filters=filters if filters else None,
    )
    
    return {
        "query": query,
        "results": [r.dict() for r in results],
        "count": len(results),
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler with logging."""
    logger.error(
        "unhandled_exception",
        method=request.method,
        path=request.url.path,
        error_type=type(exc).__name__,
        error=str(exc),
        exc_info=True,
    )
    
    # Don't expose internal errors in production
    if settings.is_production:
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "error_id": f"err_{int(time.time())}",
            },
        )
    else:
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "error": str(exc),
                "error_type": type(exc).__name__,
            },
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "financial_rag.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.is_development,
        workers=1 if settings.is_development else settings.api_workers,
    )
