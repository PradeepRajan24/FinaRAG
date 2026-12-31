"""Agent service layer for financial analysis."""

from typing import Optional, Dict, Any
import uuid
import structlog

from .workflow import FinancialAnalysisWorkflow
from .report_generator import ReportGenerator
from ..schemas import FinancialReport

logger = structlog.get_logger()


class AgentService:
    """Service layer for agent-based financial analysis."""

    def __init__(self):
        """Initialize agent service."""
        self.workflow = FinancialAnalysisWorkflow()
        self.report_generator = ReportGenerator()

    async def analyze_query(
        self,
        query: str,
        company: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> FinancialReport:
        """
        Analyze financial query and generate report.

        Args:
            query: User query
            company: Company to analyze (optional, extracted from query if not provided)
            filters: Optional filters (fiscal_quarter, etc.)

        Returns:
            FinancialReport with analysis and verification
        """
        logger.info("analyze_query_start", query=query, company=company)

        # Generate session ID
        session_id = f"session_{uuid.uuid4().hex[:12]}"

        # Run workflow
        workflow_result = await self.workflow.run(
            query=query,
            session_id=session_id,
            filters=filters,
        )

        # Extract company from filters or query
        if not company:
            company = filters.get("company") if filters else "Unknown"

        # Generate report
        report = self.report_generator.generate_json_report(
            query=query,
            company=company,
            workflow_result=workflow_result,
        )

        logger.info(
            "analyze_query_complete",
            report_id=report.report_id,
            verified=report.verification.verified,
        )

        return report

    async def generate_pdf(self, report: FinancialReport) -> bytes:
        """
        Generate PDF from report.

        Args:
            report: Financial report

        Returns:
            PDF bytes
        """
        return self.report_generator.generate_pdf_report(report)
