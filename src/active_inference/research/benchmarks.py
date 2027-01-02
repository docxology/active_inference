"""
Research Framework - Benchmarking Suite

Standardized evaluation metrics and benchmarking tools for Active Inference models.
Provides comprehensive performance evaluation, comparison frameworks, and
standardized testing protocols.
"""

import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from math import copysign, isfinite
from numbers import Integral, Real
from typing import Any, Callable, Dict, List, Literal, Optional, overload

logger = logging.getLogger(__name__)


def _encode_numeric_scalar(value: Any) -> int | float:
    """Encode real scalar types that are not built-in JSON numbers."""
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class MetricType(Enum):
    """Types of performance metrics"""

    ACCURACY = "accuracy"
    PRECISION = "precision"
    RECALL = "recall"
    F1_SCORE = "f1_score"
    FREE_ENERGY = "free_energy"
    CONVERGENCE_TIME = "convergence_time"
    COMPUTATIONAL_COST = "computational_cost"
    INFORMATION_EFFICIENCY = "information_efficiency"


_MINIMIZE = {
    MetricType.FREE_ENERGY.value,
    MetricType.CONVERGENCE_TIME.value,
    MetricType.COMPUTATIONAL_COST.value,
}


class _Unmeasured(float):
    """Keep the public zero default distinguishable from a measured zero."""

    __slots__ = ()


_UNMEASURED = _Unmeasured(0.0)


@dataclass
class PerformanceMetrics:
    """Performance values. Only supplied or measured fields enter comparisons."""

    accuracy: float = _UNMEASURED
    precision: float = _UNMEASURED
    recall: float = _UNMEASURED
    f1_score: float = _UNMEASURED
    free_energy: float = _UNMEASURED
    convergence_time: float = _UNMEASURED
    computational_cost: float = _UNMEASURED
    information_efficiency: float = _UNMEASURED

    def to_dict(self, *, measured_only: bool = False) -> Dict[str, float]:
        """Export all fields by default, or only finite measurements."""
        values: Dict[str, float] = {}
        for metric in MetricType:
            value = getattr(self, metric.value)
            if measured_only and (
                isinstance(value, _Unmeasured) or not isfinite(value)
            ):
                continue
            values[metric.value] = value
        return values


class BenchmarkSuite:
    """Comprehensive benchmarking suite for model evaluation"""

    def __init__(self) -> None:
        self.metrics: Dict[str, PerformanceMetrics] = {}
        self.baselines: Dict[str, PerformanceMetrics] = {}
        logger.info("BenchmarkSuite initialized")

    def register_baseline(self, model_name: str, metrics: PerformanceMetrics) -> None:
        """Register baseline performance for a model"""
        self.baselines[model_name] = metrics
        logger.info(f"Registered baseline for {model_name}")

    def evaluate_model(
        self,
        model_name: str,
        evaluation_function: Callable,
        test_data: Optional[Dict[str, Any]] = None,
    ) -> PerformanceMetrics:
        """Collect reported metrics and time dictionary-returning evaluators.

        Elapsed time supplies computational cost and fallback convergence time.
        A non-dictionary result supplies no comparable measurements.
        """
        logger.info(f"Evaluating model: {model_name}")

        start_time = time.time()

        # Run evaluation
        results = evaluation_function(test_data or {})

        evaluation_time = time.time() - start_time

        measurements: Dict[str, float] = {}
        if isinstance(results, dict):
            measurements = {
                metric.value: results[metric.value]
                for metric in MetricType
                if results.get(metric.value) is not None
            }
            measurements.setdefault("convergence_time", evaluation_time)
            measurements["computational_cost"] = evaluation_time

        metrics = PerformanceMetrics(**measurements)
        self.metrics[model_name] = metrics

        logger.info(
            f"Model {model_name} evaluation completed in {evaluation_time:.2f}s"
        )
        return metrics

    def compare_models(self, model_names: List[str]) -> Dict[str, Any]:
        """Rank best first and report gains relative to each nonzero baseline.

        Lower free energy, convergence time and computational cost are better.
        A positive change denotes improvement, including for negative baselines.
        Gains require finite measurements on both sides and a finite result.
        """
        comparison: Dict[str, Any] = {
            "models": model_names,
            "rankings": {},
            "improvements": {},
            "summary": {},
        }

        if not self.metrics:
            return comparison

        measured = {
            name: self.metrics[name].to_dict(measured_only=True)
            for name in model_names
            if name in self.metrics
        }
        for metric in MetricType:
            metric_name = metric.value
            values = [
                (name, measured[name][metric_name])
                for name in model_names
                if name in measured and metric_name in measured[name]
            ]

            if values:
                comparison["rankings"][metric_name] = sorted(
                    values,
                    key=lambda pair: pair[1],
                    reverse=metric_name not in _MINIMIZE,
                )

        for model_name, current in measured.items():
            if model_name not in self.baselines:
                continue
            baseline = self.baselines[model_name].to_dict(measured_only=True)
            improvements = {}
            for field, value in current.items():
                if field not in baseline:
                    continue
                reference = baseline[field]
                if reference == 0:
                    improvements[field] = 0.0
                    continue
                # Normalize before subtracting or scaling to avoid overflow
                # even when large finite values have opposite signs.
                change = value / abs(reference) - copysign(1.0, reference)
                gain = change * (-100 if field in _MINIMIZE else 100)
                if isfinite(gain):
                    improvements[field] = gain
            if improvements:
                comparison["improvements"][model_name] = improvements

        # Generate summary
        comparison["summary"] = {
            "total_models": len(model_names),
            "evaluated_models": len(
                [name for name in model_names if name in self.metrics]
            ),
            "best_overall": self._determine_best_model(),
        }

        return comparison

    def _determine_best_model(self) -> Optional[str]:
        """Determine the best performing model overall"""
        if not self.metrics:
            return None

        # Simple scoring: average normalized metrics
        scores: Dict[str, float] = {}

        for model_name, metrics in self.metrics.items():
            score = 0.0
            count = 0

            measured = metrics.to_dict(measured_only=True)
            for field in ["accuracy", "precision", "recall", "f1_score"]:
                value = measured.get(field, 0.0)
                if value > 0:
                    score += value
                    count += 1

            if count > 0:
                scores[model_name] = score / count

        if scores:
            return max(scores, key=lambda name: scores[name])

        return None

    @overload
    def generate_report(
        self, output_format: Literal["dict"] = "dict"
    ) -> Dict[str, Any]: ...

    @overload
    def generate_report(self, output_format: Literal["json"]) -> str: ...

    @overload
    def generate_report(self, output_format: str) -> Dict[str, Any] | str: ...

    def generate_report(self, output_format: str = "dict") -> Dict[str, Any] | str:
        """Return a UTC-stamped dictionary or JSON string.

        Results and baselines include only finite measurements.
        Raises ValueError for unsupported formats. JSON rankings contain
        two-element arrays in the same order as the dictionary's tuples.
        """
        if output_format not in ("dict", "json"):
            raise ValueError("output_format must be 'dict' or 'json'")
        report = {
            "timestamp": datetime.now(UTC).isoformat(),
            "total_models": len(self.metrics),
            "baselines": {
                name: metrics.to_dict(measured_only=True)
                for name, metrics in self.baselines.items()
            },
            "results": {
                name: metrics.to_dict(measured_only=True)
                for name, metrics in self.metrics.items()
            },
            "comparison": self.compare_models(list(self.metrics.keys())),
        }

        return (
            json.dumps(report, allow_nan=False, default=_encode_numeric_scalar)
            if output_format == "json"
            else report
        )
