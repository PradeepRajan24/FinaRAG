"""Metrics tracking for monitoring."""

from typing import Dict, Any
from collections import defaultdict
from datetime import datetime
import structlog

logger = structlog.get_logger()


class MetricsTracker:
    """Simple in-memory metrics tracker."""

    def __init__(self):
        """Initialize metrics tracker."""
        self.counters: Dict[str, int] = defaultdict(int)
        self.gauges: Dict[str, float] = {}
        self.histograms: Dict[str, list] = defaultdict(list)
        self.last_reset = datetime.utcnow()

    def increment(self, metric: str, value: int = 1, tags: Dict[str, str] = None):
        """Increment a counter metric."""
        key = self._make_key(metric, tags)
        self.counters[key] += value
        logger.debug("metric_increment", metric=metric, value=value, tags=tags)

    def gauge(self, metric: str, value: float, tags: Dict[str, str] = None):
        """Set a gauge metric."""
        key = self._make_key(metric, tags)
        self.gauges[key] = value
        logger.debug("metric_gauge", metric=metric, value=value, tags=tags)

    def histogram(self, metric: str, value: float, tags: Dict[str, str] = None):
        """Record a histogram value."""
        key = self._make_key(metric, tags)
        self.histograms[key].append(value)
        logger.debug("metric_histogram", metric=metric, value=value, tags=tags)

    def _make_key(self, metric: str, tags: Dict[str, str] = None) -> str:
        """Make metric key with tags."""
        if not tags:
            return metric
        tag_str = ",".join(f"{k}={v}" for k, v in sorted(tags.items()))
        return f"{metric}[{tag_str}]"

    def get_metrics(self) -> Dict[str, Any]:
        """Get all metrics."""
        return {
            "counters": dict(self.counters),
            "gauges": dict(self.gauges),
            "histograms": {
                k: {
                    "count": len(v),
                    "min": min(v) if v else 0,
                    "max": max(v) if v else 0,
                    "avg": sum(v) / len(v) if v else 0,
                }
                for k, v in self.histograms.items()
            },
            "last_reset": self.last_reset.isoformat(),
        }

    def reset(self):
        """Reset all metrics."""
        self.counters.clear()
        self.gauges.clear()
        self.histograms.clear()
        self.last_reset = datetime.utcnow()
        logger.info("metrics_reset")


# Global metrics tracker instance
metrics_tracker = MetricsTracker()
