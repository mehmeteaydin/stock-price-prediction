"""Unit tests for headless OOP Matplotlib model comparison PNG charts."""

import struct
import sys
from datetime import date
from pathlib import Path

import pytest

from stock_price_prediction.errors import ReportingError
from stock_price_prediction.reporting import (
    render_actual_vs_predicted_chart,
    render_metric_comparison_chart,
    validate_charts_dir,
    write_comparison_charts,
)
from stock_price_prediction.types import (
    EvaluationMetrics,
    ModelComparisonEntry,
    MultiModelForecastReport,
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _sample_report() -> MultiModelForecastReport:
    return MultiModelForecastReport(
        ticker="AAPL",
        last_trading_date=date(2026, 12, 11),
        last_close=204.25,
        selected_model="Ridge",
        predicted_close=205.10,
        split_sizes=(56, 12, 12),
        feature_groups=("technical", "fundamental", "macro"),
        test_dates=(
            date(2026, 12, 7),
            date(2026, 12, 8),
            date(2026, 12, 9),
            date(2026, 12, 10),
            date(2026, 12, 11),
        ),
        test_actuals=(199.0, 200.5, 201.2, 203.0, 204.25),
        models=(
            ModelComparisonEntry(
                model_name="NaiveBaseline",
                validation_metrics=EvaluationMetrics(1.8, 2.1, 0.90, 0.50),
                test_metrics=EvaluationMetrics(1.4, 1.7, 0.70, 0.55),
                test_predictions=(198.2, 199.0, 200.5, 201.2, 203.0),
                predicted_next_close=204.25,
            ),
            ModelComparisonEntry(
                model_name="Ridge",
                validation_metrics=EvaluationMetrics(0.9, 1.1, 0.45, 0.75),
                test_metrics=EvaluationMetrics(0.8, 1.0, 0.40, 0.80),
                test_predictions=(198.9, 200.1, 201.0, 202.7, 204.4),
                predicted_next_close=205.10,
            ),
            ModelComparisonEntry(
                model_name="HistGradientBoostingRegressor",
                validation_metrics=EvaluationMetrics(1.2, 1.5, 0.60, 0.65),
                test_metrics=EvaluationMetrics(1.1, 1.3, 0.55, 0.60),
                test_predictions=(198.7, 199.8, 200.8, 202.1, 203.3),
                predicted_next_close=204.60,
            ),
        ),
        random_state=42,
    )


def _read_png_dimensions(png_path: Path) -> tuple[int, int]:
    raw = png_path.read_bytes()
    assert raw[:8] == _PNG_SIGNATURE
    assert raw[12:16] == b"IHDR"
    width, height = struct.unpack(">II", raw[16:24])
    assert len(raw) > 10_000
    return int(width), int(height)


def test_actual_vs_predicted_chart_renders_valid_png_headlessly(tmp_path: Path) -> None:
    """AC-1: Actual vs predicted chart renders valid PNG headlessly without pyplot."""
    out_path = tmp_path / "charts" / "aapl_actual_vs_predicted.png"
    written = render_actual_vs_predicted_chart(_sample_report(), out_path)

    assert written == out_path
    assert out_path.is_file()
    assert _read_png_dimensions(out_path) == (1500, 825)
    assert "matplotlib.pyplot" not in sys.modules


def test_metric_comparison_chart_renders_test_metrics_bars(tmp_path: Path) -> None:
    """AC-2: Metric comparison chart renders valid 2x2 Test metrics PNG without pyplot."""
    out_path = tmp_path / "charts" / "aapl_metric_comparison.png"
    written = render_metric_comparison_chart(_sample_report(), out_path)

    assert written == out_path
    assert out_path.is_file()
    assert _read_png_dimensions(out_path) == (1500, 1050)
    assert "matplotlib.pyplot" not in sys.modules


def test_charts_reproducible_bytes_and_validation_errors(tmp_path: Path) -> None:
    """AC-4/AC-5: Repeated chart renders are byte-identical and unsafe inputs raise cleanly."""
    report = _sample_report()
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    paths_a = write_comparison_charts(report, dir_a)
    paths_b = write_comparison_charts(report, dir_b)

    assert paths_a.actual_vs_predicted.name == "aapl_actual_vs_predicted.png"
    assert paths_a.metric_comparison.name == "aapl_metric_comparison.png"
    assert paths_a.actual_vs_predicted.read_bytes() == paths_b.actual_vs_predicted.read_bytes()
    assert paths_a.metric_comparison.read_bytes() == paths_b.metric_comparison.read_bytes()

    unsafe_dir = tmp_path / "nested" / ".." / "escape_charts"
    with pytest.raises(ReportingError):
        validate_charts_dir(unsafe_dir)
    assert not (tmp_path / "escape_charts").exists()

    with pytest.raises(ReportingError):
        validate_charts_dir(Path(""))
    with pytest.raises(ReportingError):
        validate_charts_dir(Path("."))

    file_target = tmp_path / "not_a_dir.txt"
    file_target.write_text("occupied", encoding="utf-8")
    with pytest.raises(ReportingError):
        write_comparison_charts(report, file_target)

    empty_dates_report = MultiModelForecastReport(
        ticker=report.ticker,
        last_trading_date=report.last_trading_date,
        last_close=report.last_close,
        selected_model=report.selected_model,
        predicted_close=report.predicted_close,
        split_sizes=report.split_sizes,
        feature_groups=report.feature_groups,
        test_dates=(),
        test_actuals=(),
        models=report.models,
        random_state=report.random_state,
    )
    with pytest.raises(ReportingError):
        write_comparison_charts(empty_dates_report, tmp_path / "empty_dates")

    bad_len_entry = ModelComparisonEntry(
        model_name="Ridge",
        validation_metrics=report.models[1].validation_metrics,
        test_metrics=report.models[1].test_metrics,
        test_predictions=(199.0,),
        predicted_next_close=205.10,
    )
    mismatch_report = MultiModelForecastReport(
        ticker=report.ticker,
        last_trading_date=report.last_trading_date,
        last_close=report.last_close,
        selected_model=report.selected_model,
        predicted_close=report.predicted_close,
        split_sizes=report.split_sizes,
        feature_groups=report.feature_groups,
        test_dates=report.test_dates,
        test_actuals=report.test_actuals,
        models=(report.models[0], bad_len_entry, report.models[2]),
        random_state=report.random_state,
    )
    with pytest.raises(ReportingError):
        write_comparison_charts(mismatch_report, tmp_path / "mismatch")
