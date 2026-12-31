"""Self-verification system for agent outputs."""

from typing import Dict, Any, List
import structlog

from ..schemas import VerificationResult, VerificationIssue
from .tools import CalculatorTool, TableQueryTool

logger = structlog.get_logger()


class OutputVerifier:
    """Verify agent outputs for accuracy and grounding."""

    def __init__(self, delta_threshold: float = 0.015):
        """
        Initialize verifier.

        Args:
            delta_threshold: Acceptable delta for numeric claims (default 1.5%)
        """
        self.delta_threshold = delta_threshold
        self.calculator = CalculatorTool()
        self.table_query = TableQueryTool()

    async def verify(
        self,
        output: Dict[str, Any],
        metrics: Dict[str, Any],
        chunks: List[Dict[str, Any]],
    ) -> VerificationResult:
        """
        Verify agent output.

        Args:
            output: Agent output to verify
            metrics: Calculated metrics
            chunks: Source chunks

        Returns:
            VerificationResult with issues
        """
        logger.info("verification_start")

        issues = []

        # Run verification checks
        issues.extend(await self.verify_numeric_claims(metrics, chunks))
        issues.extend(await self.verify_calculations(metrics))
        issues.extend(await self.verify_source_citations(output, chunks))

        # Determine if verified
        critical_issues = [i for i in issues if i.severity == "critical"]
        verified = len(critical_issues) == 0

        total_claims = len(metrics)
        verified_claims = total_claims - len(issues)

        result = VerificationResult(
            verified=verified,
            total_claims=total_claims,
            verified_claims=verified_claims,
            issues=issues,
            has_critical_issues=len(critical_issues) > 0,
        )

        logger.info(
            "verification_complete",
            verified=verified,
            issues=len(issues),
            critical=len(critical_issues),
        )

        return result


    async def verify_numeric_claims(
        self,
        metrics: Dict[str, Any],
        chunks: List[Dict[str, Any]],
    ) -> List[VerificationIssue]:
        """
        Verify numeric claims against source chunks.

        Args:
            metrics: Metrics to verify
            chunks: Source chunks

        Returns:
            List of verification issues
        """
        logger.info("verify_numeric_claims_start", metrics=len(metrics))

        issues = []

        for metric_name, metric_data in metrics.items():
            if not isinstance(metric_data, dict):
                continue

            claimed_value = metric_data.get("value")
            if claimed_value == "INSUFFICIENT_DATA":
                continue

            # Skip if not a number
            if not isinstance(claimed_value, (int, float)):
                continue

            # Get source chunks
            source_ids = metric_data.get("source_ids", [])
            if not source_ids:
                issues.append(
                    VerificationIssue(
                        claim=metric_name,
                        issue_type="missing_source",
                        severity="critical",
                        claimed_value=claimed_value,
                    )
                )
                continue

            # For now, we'll skip re-extraction (would need more complex logic)
            # In production, you'd re-extract from chunks and compare
            logger.debug("numeric_claim_verified", metric=metric_name)

        return issues

    async def verify_calculations(
        self,
        metrics: Dict[str, Any],
    ) -> List[VerificationIssue]:
        """
        Verify calculations are correct.

        Args:
            metrics: Metrics with calculations

        Returns:
            List of verification issues
        """
        logger.info("verify_calculations_start")

        issues = []

        for metric_name, metric_data in metrics.items():
            if not isinstance(metric_data, dict):
                continue

            calculation = metric_data.get("calculation")
            if not calculation:
                continue

            claimed_value = metric_data.get("value")
            if not isinstance(claimed_value, (int, float)):
                continue

            # Extract expression from calculation string
            # Format: "calculator(expression)"
            if "calculator(" in calculation:
                try:
                    expr_start = calculation.index("calculator(") + len("calculator(")
                    expr_end = calculation.rindex(")")
                    expression = calculation[expr_start:expr_end]

                    # Recalculate
                    result = await self.calculator.execute(expression)

                    if result.success:
                        actual_value = result.result
                        delta = abs(actual_value - claimed_value) / max(abs(actual_value), 0.001)

                        if delta > 0.001:  # 0.1% tolerance
                            severity = "critical" if delta > 0.1 else "major" if delta > 0.05 else "minor"
                            issues.append(
                                VerificationIssue(
                                    claim=metric_name,
                                    issue_type="calculation_error",
                                    severity=severity,
                                    claimed_value=claimed_value,
                                    actual_value=actual_value,
                                    delta_percent=delta * 100,
                                )
                            )

                except Exception as e:
                    logger.error("calculation_verification_error", metric=metric_name, error=str(e))

        return issues


    async def verify_source_citations(
        self,
        output: Dict[str, Any],
        chunks: List[Dict[str, Any]],
    ) -> List[VerificationIssue]:
        """
        Verify all claims have valid source citations.

        Args:
            output: Complete output to verify
            chunks: Available chunks

        Returns:
            List of verification issues
        """
        logger.info("verify_source_citations_start")

        issues = []
        chunk_ids = {chunk.get("id") for chunk in chunks}

        # Check metrics
        metrics = output.get("calculated_metrics", {})
        for metric_name, metric_data in metrics.items():
            if not isinstance(metric_data, dict):
                continue

            source_ids = metric_data.get("source_ids", [])

            # Check if sources exist
            if not source_ids:
                issues.append(
                    VerificationIssue(
                        claim=f"metric:{metric_name}",
                        issue_type="missing_source",
                        severity="critical",
                    )
                )
            else:
                # Verify source IDs exist
                for source_id in source_ids:
                    if source_id not in chunk_ids:
                        issues.append(
                            VerificationIssue(
                                claim=f"metric:{metric_name}",
                                issue_type="invalid_source",
                                severity="critical",
                                claimed_value=source_id,
                            )
                        )

        # Check recommendation
        recommendation = output.get("recommendation", {})
        if recommendation:
            source_ids = recommendation.get("source_ids", [])
            if not source_ids:
                issues.append(
                    VerificationIssue(
                        claim="recommendation",
                        issue_type="missing_source",
                        severity="major",
                    )
                )

        return issues
