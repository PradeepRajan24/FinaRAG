"""Report generation for financial analysis."""

from datetime import datetime
from typing import Dict, Any
import uuid
import structlog

from ..schemas import FinancialReport, AgentOutput, VerificationResult

logger = structlog.get_logger()


class ReportGenerator:
    """Generate financial analysis reports."""

    def generate_json_report(
        self,
        query: str,
        company: str,
        workflow_result: Dict[str, Any],
    ) -> FinancialReport:
        """
        Generate JSON report from workflow result.

        Args:
            query: Original user query
            company: Company analyzed
            workflow_result: Result from workflow execution

        Returns:
            FinancialReport
        """
        logger.info("generate_json_report_start", company=company)

        # Extract data from workflow result
        calculated_metrics = workflow_result.get("calculated_metrics", {})
        trends = workflow_result.get("trends", {})
        risks = workflow_result.get("risks", [])
        recommendation = workflow_result.get("recommendation", {})
        verification_result = workflow_result.get("verification_result")

        # Build source map
        source_map = self._build_source_map(workflow_result.get("chunks", []))

        # Create AgentOutput
        agent_output = AgentOutput(
            company=company,
            fiscal_period=self._extract_fiscal_period(workflow_result),
            metrics=calculated_metrics,
            trends=trends,
            risks=risks,
            recommendation=recommendation,
            source_map=source_map,
        )

        # Create report
        report = FinancialReport(
            report_id=f"rpt_{uuid.uuid4().hex[:12]}",
            company=company,
            query=query,
            generated_at=datetime.utcnow(),
            analysis=agent_output,
            verification=verification_result or VerificationResult(
                verified=False,
                total_claims=0,
                verified_claims=0,
                issues=[],
                has_critical_issues=True,
            ),
            metadata={
                "errors": workflow_result.get("errors", []),
                "chunks_used": len(workflow_result.get("chunks", [])),
            },
        )

        logger.info("generate_json_report_complete", report_id=report.report_id)
        return report

    def _build_source_map(self, chunks: list) -> Dict[str, Dict[str, Any]]:
        """Build source map from chunks."""
        source_map = {}

        for chunk in chunks:
            chunk_id = chunk.get("id")
            if chunk_id:
                source_map[chunk_id] = {
                    "page": chunk.get("metadata", {}).get("page"),
                    "section": chunk.get("metadata", {}).get("section"),
                    "type": chunk.get("chunk_type"),
                }

        return source_map

    def _extract_fiscal_period(self, workflow_result: Dict[str, Any]) -> str:
        """Extract fiscal period from workflow result."""
        # Try to extract from filters or metadata
        filters = workflow_result.get("filters", {})
        fiscal_quarter = filters.get("fiscal_quarter")

        if fiscal_quarter:
            return fiscal_quarter

        # Default
        return "Unknown"


    def generate_pdf_report(
        self,
        report: FinancialReport,
    ) -> bytes:
        """
        Generate PDF report.

        Args:
            report: Financial report

        Returns:
            PDF bytes
        """
        logger.info("generate_pdf_report_start", report_id=report.report_id)

        # Simple text-based PDF for now
        # In production, use reportlab or weasyprint for better formatting
        pdf_content = self._format_text_report(report)

        logger.info("generate_pdf_report_complete")
        return pdf_content.encode("utf-8")

    def _format_text_report(self, report: FinancialReport) -> str:
        """Format report as text."""
        lines = []

        # Header
        lines.append("=" * 70)
        lines.append("FINANCIAL ANALYSIS REPORT".center(70))
        lines.append(f"{report.company} - {report.analysis.fiscal_period}".center(70))
        lines.append("=" * 70)
        lines.append("")
        lines.append(f"Generated: {report.generated_at.strftime('%Y-%m-%d %H:%M:%S UTC')}")
        lines.append(f"Report ID: {report.report_id}")
        lines.append("")

        # Executive Summary
        lines.append("-" * 70)
        lines.append("EXECUTIVE SUMMARY")
        lines.append("-" * 70)
        lines.append("")
        rec = report.analysis.recommendation
        lines.append(f"Recommendation: {rec.get('action', 'N/A')}")
        lines.append(f"Confidence: {rec.get('confidence', 0) * 100:.1f}%")
        lines.append("")
        lines.append(rec.get("reasoning", "No reasoning provided"))
        lines.append("")

        # Financial Metrics
        lines.append("-" * 70)
        lines.append("FINANCIAL METRICS")
        lines.append("-" * 70)
        lines.append("")

        for metric_name, metric_data in report.analysis.metrics.items():
            if isinstance(metric_data, dict):
                value = metric_data.get("value", "N/A")
                unit = metric_data.get("unit", "")
                lines.append(f"{metric_name}: {value} {unit}")

        lines.append("")

        # Risks
        lines.append("-" * 70)
        lines.append("RISK FACTORS")
        lines.append("-" * 70)
        lines.append("")

        for i, risk in enumerate(report.analysis.risks, 1):
            if isinstance(risk, dict):
                lines.append(f"{i}. {risk.get('text', 'N/A')} ({risk.get('severity', 'unknown')} severity)")

        lines.append("")

        # Verification Status
        lines.append("-" * 70)
        lines.append("VERIFICATION STATUS")
        lines.append("-" * 70)
        lines.append("")

        ver = report.verification
        status = "✓ VERIFIED" if ver.verified else "✗ NOT VERIFIED"
        lines.append(f"Status: {status}")
        lines.append(f"Claims Verified: {ver.verified_claims}/{ver.total_claims}")

        if ver.issues:
            lines.append("")
            lines.append("Issues:")
            for issue in ver.issues:
                lines.append(f"  - {issue.claim}: {issue.issue_type} ({issue.severity})")

        lines.append("")
        lines.append("=" * 70)

        return "\n".join(lines)
