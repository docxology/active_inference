"""Coverage tests for active_inference.research.benchmarks."""

import json
from datetime import UTC, datetime
from math import isfinite
from types import SimpleNamespace

import numpy as np
import pytest

from active_inference.research import benchmarks as benchmarks_module
from active_inference.research.benchmarks import (
    BenchmarkSuite,
    MetricType,
    PerformanceMetrics,
)

FIELDS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "free_energy",
    "convergence_time",
    "computational_cost",
    "information_efficiency",
]


class _FakeClock:
    """Deterministic replacement for time.time."""

    def __init__(self, *values: float) -> None:
        self._values = list(values)

    def __call__(self) -> float:
        return self._values.pop(0)


@pytest.fixture
def suite() -> BenchmarkSuite:
    return BenchmarkSuite()


def test_metric_type_values():
    assert [m.value for m in MetricType] == FIELDS


def test_performance_metrics_to_dict():
    metrics = PerformanceMetrics(accuracy=0.9, free_energy=1.5)
    as_dict = metrics.to_dict()
    assert list(as_dict) == FIELDS
    assert as_dict["accuracy"] == 0.9
    assert as_dict["free_energy"] == 1.5
    assert as_dict["recall"] == 0.0
    assert metrics.to_dict(measured_only=True) == {"accuracy": 0.9, "free_energy": 1.5}


def test_explicit_zeros_are_measurements_for_every_metric(suite):
    values = dict.fromkeys(FIELDS, 0.0)
    suite.metrics["zero"] = PerformanceMetrics(**values)
    assert suite.metrics["zero"].to_dict(measured_only=True) == values
    assert suite.compare_models(["zero"])["rankings"] == {
        field: [("zero", 0.0)] for field in FIELDS
    }


class TestEvaluateModel:
    def test_extracts_metrics_and_timing(self, suite, monkeypatch):
        monkeypatch.setattr(
            benchmarks_module, "time", SimpleNamespace(time=_FakeClock(10.0, 12.5))
        )
        received = {}

        def evaluate(data):
            received.update(data)
            return {"accuracy": 0.8, "precision": 0.7, "information_efficiency": 0.3}

        metrics = suite.evaluate_model("m", evaluate, {"x": [1, 2]})

        assert received == {"x": [1, 2]}
        assert metrics.accuracy == 0.8
        assert metrics.precision == 0.7
        assert metrics.recall == 0.0
        assert metrics.information_efficiency == 0.3
        # convergence_time falls back to evaluation time when not reported
        assert metrics.convergence_time == 2.5
        assert metrics.computational_cost == 2.5
        assert suite.metrics["m"] is metrics

    def test_reported_convergence_time_wins(self, suite, monkeypatch):
        monkeypatch.setattr(
            benchmarks_module, "time", SimpleNamespace(time=_FakeClock(0.0, 1.0))
        )
        metrics = suite.evaluate_model("m", lambda _d: {"convergence_time": 42.0})
        assert metrics.convergence_time == 42.0
        assert metrics.computational_cost == 1.0

    def test_default_test_data_and_non_dict_result(self, suite, monkeypatch):
        monkeypatch.setattr(
            benchmarks_module, "time", SimpleNamespace(time=_FakeClock(0.0, 3.0))
        )
        seen = []

        def evaluate(data):
            seen.append(data)
            return [0.9]

        metrics = suite.evaluate_model("m", evaluate)
        assert seen == [{}]
        assert metrics.to_dict() == PerformanceMetrics().to_dict()
        assert suite.metrics["m"] is metrics


class TestCompareModels:
    def test_no_metrics_returns_skeleton(self, suite):
        assert suite.compare_models(["a"]) == {
            "models": ["a"],
            "rankings": {},
            "improvements": {},
            "summary": {},
        }

    def test_rankings_improvements_and_summary(self, suite):
        suite.metrics["a"] = PerformanceMetrics(accuracy=0.9, precision=0.8)
        suite.metrics["b"] = PerformanceMetrics(accuracy=0.6, precision=0.95)
        suite.register_baseline("a", PerformanceMetrics(accuracy=0.6, precision=0.0))
        assert suite.baselines["a"].accuracy == 0.6

        comparison = suite.compare_models(["a", "b", "unknown"])

        assert comparison["rankings"]["accuracy"] == [("a", 0.9), ("b", 0.6)]
        assert comparison["rankings"]["precision"] == [("b", 0.95), ("a", 0.8)]
        assert set(comparison["rankings"]) == {"accuracy", "precision"}

        improvements = comparison["improvements"]
        assert list(improvements) == ["a"]
        assert improvements["a"]["accuracy"] == pytest.approx(50.0)
        # zero baseline -> improvement reported as 0
        assert improvements["a"]["precision"] == 0.0

        assert comparison["summary"] == {
            "total_models": 3,
            "evaluated_models": 2,
            "best_overall": "a",  # mean(0.9, 0.8)=0.85 > mean(0.6, 0.95)=0.775
        }

    def test_lower_costs_rank_first_and_count_as_improvements(self, suite):
        suite.metrics["slow"] = PerformanceMetrics(
            free_energy=-1, convergence_time=4, computational_cost=8, recall=0.9
        )
        suite.metrics["fast"] = PerformanceMetrics(
            free_energy=-2, convergence_time=2, computational_cost=2, recall=0.8
        )
        suite.register_baseline("fast", suite.metrics["slow"])
        comparison = suite.compare_models(["slow", "fast"])
        for field, gain in (
            ("free_energy", 100),
            ("convergence_time", 50),
            ("computational_cost", 75),
        ):
            assert comparison["rankings"][field][0][0] == "fast"
            assert comparison["improvements"]["fast"][field] == pytest.approx(gain)
        assert comparison["rankings"]["recall"][0][0] == "slow"
        assert comparison["improvements"]["fast"]["recall"] < 0

    def test_only_measured_values_compete_in_both_reports(self, suite, monkeypatch):
        clock = _FakeClock(0.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0, 9.0)
        monkeypatch.setattr(benchmarks_module, "time", SimpleNamespace(time=clock))
        suite.evaluate_model("partial", lambda _: {"accuracy": 0.9})
        suite.evaluate_model("invalid", lambda _: [0.8])
        suite.evaluate_model("measured", lambda _: {"free_energy": 0.5})
        suite.evaluate_model(
            "zero", lambda _: {"free_energy": 0.0, "convergence_time": 0.0}
        )
        for name in suite.metrics:
            suite.register_baseline(name, PerformanceMetrics(free_energy=2.0))

        comparison = suite.compare_models(list(suite.metrics))
        assert comparison["rankings"] == {
            "accuracy": [("partial", 0.9)],
            "free_energy": [("zero", 0.0), ("measured", 0.5)],
            "convergence_time": [("zero", 0.0), ("measured", 2.0), ("partial", 3.0)],
            "computational_cost": [
                ("zero", 0.0),
                ("measured", 2.0),
                ("partial", 3.0),
            ],
        }
        assert comparison["improvements"] == {
            "measured": {"free_energy": 75.0},
            "zero": {"free_energy": 100.0},
        }
        report = suite.generate_report()
        assert report["comparison"] == comparison
        assert report["results"]["invalid"] == {}
        assert "free_energy" not in report["results"]["partial"]
        assert report["results"]["zero"]["free_energy"] == 0.0
        encoded = json.loads(suite.generate_report("json"))
        assert encoded["comparison"] == json.loads(json.dumps(comparison))
        assert encoded["results"] == report["results"]
        assert encoded["baselines"] == report["baselines"]

    def test_replacing_or_updating_metrics_preserves_explicit_zero(self, suite):
        suite.metrics["m"] = PerformanceMetrics(accuracy=0.5)
        suite.register_baseline("m", PerformanceMetrics(free_energy=1.0))
        assert "free_energy" not in suite.compare_models(["m"])["rankings"]
        suite.metrics["m"].free_energy = 0.0
        assert suite.compare_models(["m"])["improvements"]["m"] == {
            "free_energy": 100.0
        }
        suite.evaluate_model("m", lambda _: {})
        assert suite.compare_models(["m"])["improvements"] == {}

    @pytest.mark.parametrize("value, gain", [(5e307, 50.0), (-1e308, 200.0)])
    def test_large_finite_cost_gains_remain_json_safe(self, suite, value, gain):
        suite.register_baseline("m", PerformanceMetrics(free_energy=1e308))
        suite.evaluate_model("m", lambda _: {"free_energy": value})
        report = json.loads(suite.generate_report("json"))
        assert report["comparison"]["improvements"]["m"]["free_energy"] == gain

    @pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
    def test_nonfinite_values_do_not_compete_or_break_reports(self, suite, invalid):
        suite.register_baseline(
            "mixed", PerformanceMetrics(free_energy=2.0, precision=invalid, recall=0.5)
        )
        mixed = suite.evaluate_model(
            "mixed",
            lambda _: {
                "accuracy": invalid,
                "precision": 0.25,
                "recall": 0.75,
                "free_energy": invalid,
                "convergence_time": invalid,
            },
        )
        suite.metrics["finite"] = PerformanceMetrics(accuracy=0.875, free_energy=0.5)
        assert not isfinite(mixed.to_dict()["free_energy"])
        measured = {
            "precision": 0.25,
            "recall": 0.75,
            "computational_cost": mixed.computational_cost,
        }
        assert mixed.to_dict(measured_only=True) == measured

        comparison = suite.compare_models(["mixed", "finite"])
        assert comparison["rankings"] == {
            "accuracy": [("finite", 0.875)],
            "precision": [("mixed", 0.25)],
            "recall": [("mixed", 0.75)],
            "free_energy": [("finite", 0.5)],
            "computational_cost": [("mixed", mixed.computational_cost)],
        }
        assert comparison["improvements"] == {"mixed": {"recall": 50.0}}
        assert comparison["summary"]["best_overall"] == "finite"

        report = suite.generate_report()
        assert report["results"]["mixed"] == measured
        assert report["baselines"]["mixed"] == {"free_energy": 2.0, "recall": 0.5}
        assert report["comparison"] == comparison
        expected = json.loads(json.dumps(report, allow_nan=False))
        encoded = json.loads(suite.generate_report("json"))
        for key in ("results", "baselines", "comparison"):
            assert encoded[key] == expected[key]

    def test_unrepresentable_gain_keeps_the_underlying_measurements(self, suite):
        suite.register_baseline("m", PerformanceMetrics(free_energy=1e-308))
        suite.metrics["m"] = PerformanceMetrics(free_energy=1e308)
        report = json.loads(suite.generate_report("json"))
        assert report["comparison"]["improvements"] == {}
        assert report["baselines"]["m"]["free_energy"] == 1e-308
        assert report["comparison"]["rankings"]["free_energy"] == [["m", 1e308]]

    def test_unknown_models_only(self, suite):
        suite.metrics["a"] = PerformanceMetrics(accuracy=0.5)
        comparison = suite.compare_models(["zzz"])
        assert comparison["rankings"] == {}
        assert comparison["summary"]["evaluated_models"] == 0
        assert comparison["summary"]["best_overall"] == "a"


class TestDetermineBestModel:
    def test_no_metrics(self, suite):
        assert suite._determine_best_model() is None

    def test_all_zero_scores(self, suite):
        suite.metrics["a"] = PerformanceMetrics(free_energy=3.0)
        assert suite._determine_best_model() is None

    def test_only_positive_metrics_are_averaged(self, suite):
        suite.metrics["sparse"] = PerformanceMetrics(recall=0.7)
        suite.metrics["dense"] = PerformanceMetrics(
            accuracy=0.9, precision=0.5, recall=0.5, f1_score=0.5
        )
        # sparse averages over 1 metric (0.7) vs dense 0.6
        assert suite._determine_best_model() == "sparse"


def test_generate_report(suite):
    suite.register_baseline("a", PerformanceMetrics(accuracy=0.5))
    suite.metrics["a"] = PerformanceMetrics(accuracy=0.75)
    start = datetime.now(UTC)
    report = suite.generate_report()

    stamp = datetime.fromisoformat(report["timestamp"])
    assert start <= stamp <= datetime.now(UTC)
    assert stamp.tzinfo == UTC
    assert report["total_models"] == 1
    assert report["baselines"]["a"]["accuracy"] == 0.5
    assert report["results"]["a"]["accuracy"] == 0.75
    assert report["comparison"]["models"] == ["a"]
    assert report["comparison"]["improvements"]["a"]["accuracy"] == pytest.approx(50)


def test_generate_report_empty(suite):
    report = json.loads(suite.generate_report(output_format="json"))
    assert report["total_models"] == 0
    assert report["baselines"] == {}
    assert report["results"] == {}
    assert report["comparison"]["summary"] == {}


def test_generate_report_json_accepts_numpy_scalars(suite):
    suite.register_baseline("model", PerformanceMetrics(accuracy=np.float32(0.5)))
    scores = {"accuracy": np.float32(0.75), "convergence_time": np.int64(3)}
    suite.evaluate_model("model", lambda _: scores)

    report = json.loads(suite.generate_report("json"))

    assert report["baselines"]["model"] == {"accuracy": 0.5}
    assert report["results"]["model"]["accuracy"] == 0.75
    assert report["results"]["model"]["convergence_time"] == 3
    assert report["comparison"]["rankings"]["accuracy"] == [["model", 0.75]]
    assert "recall" not in report["results"]["model"]


def test_generate_report_json_and_invalid_format(suite):
    suite.metrics["a"] = PerformanceMetrics(free_energy=2.0)
    suite.metrics["b"] = PerformanceMetrics(free_energy=1.0)
    report = json.loads(suite.generate_report("json"))
    assert report["comparison"]["rankings"]["free_energy"] == [["b", 1.0], ["a", 2.0]]
    with pytest.raises(ValueError, match="output_format"):
        suite.generate_report("html")
