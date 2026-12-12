"""Tests for deterministic reporting and output path safety."""

import json
from datetime import date
from pathlib import Path

import pytest

from stock_price_prediction.errors import ReportingError
from stock_price_prediction.reporting import (
    DISCLAIMER,
    format_json,
    format_summary,
    validate_output_path,
    write_comparison_csv_report,
    write_comparison_json_report,
    write_json_report,
)
from stock_price_prediction.types import (
    EvaluationMetrics,
    ForecastResult,
    ModelComparisonEntry,
    MultiModelForecastReport,
)


def test_deterministic_json_output(tmp_path: Path) -> None:
    """JSON serialization and summary formatting are deterministic and include BR-8 notice."""
    result = ForecastResult(
        ticker="MSFT",
        last_trading_date=date(2025, 2, 10),
        last_close=412.345,
        predicted_close=412.345,
        model_name="NaiveBaseline",
    )
    first_json = format_json(result)
    second_json = format_json(result)
    assert first_json == second_json

    out_path = tmp_path / "nested" / "forecast.json"
    written = write_json_report(result, out_path)
    assert written == out_path
    assert out_path.read_text(encoding="utf-8") == first_json

    payload = json.loads(first_json)
    assert payload == {
        "last_close": 412.35,
        "last_trading_date": "2025-02-10",
        "model_name": "NaiveBaseline",
        "notice": DISCLAIMER,
        "predicted_close": 412.35,
        "ticker": "MSFT",
    }

    summary = format_summary(result)
    assert "Ticker: MSFT" in summary
    assert "Last trading date: 2025-02-10" in summary
    assert "Last close: 412.35" in summary
    assert "Predicted next close: 412.35" in summary
    assert "Model: NaiveBaseline" in summary
    assert DISCLAIMER in summary


def test_output_path_traversal_rejected(tmp_path: Path) -> None:
    """Reject directory traversal ('..'), empty paths, and existing directory targets."""
    unsafe_path = tmp_path / "sub" / ".." / "escape.json"
    with pytest.raises(ReportingError):
        validate_output_path(unsafe_path)
    assert not (tmp_path / "escape.json").exists()

    with pytest.raises(ReportingError):
        validate_output_path(Path(""))

    with pytest.raises(ReportingError):
        validate_output_path(tmp_path)


def test_comparison_json_and_csv_export_and_path_traversal_guard(tmp_path: Path) -> None:
    """AC-5: Comparison JSON keeps notice+disclaimer and CSV writes Test rows safely."""
    report = MultiModelForecastReport(
        ticker="AAPL",
        last_trading_date=date(2026, 12, 11),
        last_close=200.5,
        selected_model="Ridge",
        predicted_close=201.75,
        split_sizes=(56, 12, 12),
        feature_groups=("technical", "fundamental", "macro"),
        test_dates=(date(2026, 12, 10), date(2026, 12, 11)),
        test_actuals=(199.0, 200.5),
        models=(
            ModelComparisonEntry(
                model_name="NaiveBaseline",
                validation_metrics=EvaluationMetrics(1.5, 1.8, 0.75, 0.50),
                test_metrics=EvaluationMetrics(1.4, 1.7, 0.70, 0.55),
                test_predictions=(198.0, 199.0),
                predicted_next_close=200.5,
            ),
            ModelComparisonEntry(
                model_name="Ridge",
                validation_metrics=EvaluationMetrics(0.9, 1.1, 0.45, 0.75),
                test_metrics=EvaluationMetrics(1.0, 1.2, 0.50, 0.70),
                test_predictions=(199.2, 200.8),
                predicted_next_close=201.75,
            ),
            ModelComparisonEntry(
                model_name="HistGradientBoostingRegressor",
                validation_metrics=EvaluationMetrics(1.2, 1.4, 0.60, 0.65),
                test_metrics=EvaluationMetrics(1.3, 1.5, 0.65, 0.60),
                test_predictions=(198.8, 200.1),
                predicted_next_close=200.9,
            ),
        ),
        random_state=42,
    )

    json_path = tmp_path / "out" / "comparison.json"
    csv_path = tmp_path / "out" / "trajectories.csv"
    write_comparison_json_report(report, json_path)
    write_comparison_csv_report(report, csv_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["ticker"] == "AAPL"
    assert payload["selected_model"] == "Ridge"
    assert payload["model_name"] == "Ridge"
    assert payload["predicted_close"] == pytest.approx(201.75)
    assert payload["notice"] == DISCLAIMER
    assert payload["disclaimer"] == DISCLAIMER
    assert payload["split_sizes"] == {"train": 56, "validation": 12, "test": 12}
    assert set(payload["models"].keys()) == {
        "NaiveBaseline",
        "Ridge",
        "HistGradientBoostingRegressor",
    }

    csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert csv_lines[0] == "date,actual_close,NaiveBaseline,Ridge,HistGradientBoostingRegressor"
    assert csv_lines[1] == "2026-12-10,199.000000,198.000000,199.200000,198.800000"
    assert csv_lines[2] == "2026-12-11,200.500000,199.000000,200.800000,200.100000"

    unsafe_csv = tmp_path / "sub" / ".." / "leak.csv"
    with pytest.raises(ReportingError):
        write_comparison_csv_report(report, unsafe_csv)
    assert not (tmp_path / "leak.csv").exists()
