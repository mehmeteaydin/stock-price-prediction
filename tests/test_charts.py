"""Unit tests for headless OOP Matplotlib model comparison PNG charts."""

import csv
import io
import json
import struct
import sys
from datetime import date
from pathlib import Path

import pytest

from stock_price_prediction.errors import ReportingError
from stock_price_prediction.reporting import (
    DISCLAIMER,
    format_benchmark_csv,
    format_benchmark_json,
    format_benchmark_summary,
    format_comparison_json,
    format_comparison_summary,
    render_actual_vs_predicted_chart,
    render_metric_comparison_chart,
    render_retained_features_chart,
    validate_charts_dir,
    write_benchmark_charts,
    write_comparison_charts,
)
from stock_price_prediction.types import (
    BenchmarkRunRecord,
    DieboldMarianoResult,
    DirectionalBinomialResult,
    DroppedFeatureEntry,
    EvaluationMetrics,
    FeatureSelectionSummary,
    FriedmanTestResult,
    MetricDistributionStats,
    ModelBenchmarkSummary,
    ModelComparisonEntry,
    MultiModelForecastReport,
    PairwiseComparisonResult,
    RetainedFeatureEntry,
    ShapiroWilkResult,
    StatisticalBenchmarkReport,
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


def test_retained_features_chart_renders_reproducible_png_and_json_summary(
    tmp_path: Path,
) -> None:
    """AC-3, AC-4: Retained-features bar PNG (1500x1125) and JSON/text summary outputs."""
    base = _sample_report()
    fs_summary = FeatureSelectionSummary(
        enabled=True,
        min_variance=1e-12,
        max_correlation=0.95,
        total_input_features=5,
        retained=(
            RetainedFeatureEntry(
                name="close_ma_5",
                group="technical",
                target_abs_correlation=0.912,
            ),
            RetainedFeatureEntry(
                name="macro_gc_f_close",
                group="macro",
                target_abs_correlation=0.645,
            ),
            RetainedFeatureEntry(
                name="fund_revenue_ttm",
                group="fundamental",
                target_abs_correlation=0.411,
            ),
        ),
        dropped=(
            DroppedFeatureEntry(
                name="macro_flat",
                group="macro",
                reason="low_variance",
                correlated_with=None,
            ),
            DroppedFeatureEntry(
                name="close_ma_10",
                group="technical",
                reason="high_correlation",
                correlated_with="close_ma_5",
            ),
        ),
    )
    report = MultiModelForecastReport(
        ticker=base.ticker,
        last_trading_date=base.last_trading_date,
        last_close=base.last_close,
        selected_model=base.selected_model,
        predicted_close=base.predicted_close,
        split_sizes=base.split_sizes,
        feature_groups=base.feature_groups,
        test_dates=base.test_dates,
        test_actuals=base.test_actuals,
        models=base.models,
        random_state=base.random_state,
        feature_selection=fs_summary,
    )

    with pytest.raises(ReportingError):
        render_retained_features_chart(base, tmp_path / "missing_fs.png")

    paths_a = write_comparison_charts(report, tmp_path / "charts_a")
    paths_b = write_comparison_charts(report, tmp_path / "charts_b")

    assert paths_a.retained_features == tmp_path / "charts_a" / "aapl_retained_features.png"
    assert paths_b.retained_features == tmp_path / "charts_b" / "aapl_retained_features.png"
    assert paths_a.retained_features.is_file()
    assert paths_a.retained_features.read_bytes()[:8] == _PNG_SIGNATURE
    assert _read_png_dimensions(paths_a.retained_features) == (1500, 1125)
    assert paths_a.retained_features.read_bytes() == paths_b.retained_features.read_bytes()
    assert "matplotlib.pyplot" not in sys.modules

    text_summary = format_comparison_summary(report)
    assert "Feature filter: enabled=true (retained 3/5, dropped 2" in text_summary
    assert (
        "Retained features: close_ma_5[technical, |r|=0.912], "
        "macro_gc_f_close[macro, |r|=0.645], "
        "fund_revenue_ttm[fundamental, |r|=0.411]"
    ) in text_summary
    assert (
        "Dropped features: macro_flat[macro: low_variance], "
        "close_ma_10[technical: high_correlation -> close_ma_5]"
    ) in text_summary

    json_payload = json.loads(format_comparison_json(report))
    fs_json = json_payload["feature_selection"]
    assert fs_json["enabled"] is True
    assert fs_json["total_input_features"] == 5
    assert fs_json["retained_count"] == 3
    assert fs_json["dropped_count"] == 2
    assert fs_json["retained"][0]["name"] == "close_ma_5"
    assert fs_json["dropped"][1]["correlated_with"] == "close_ma_5"


def test_benchmark_distribution_and_hypothesis_charts_and_reports(tmp_path: Path) -> None:
    """AC-4, AC-5: Benchmark PNG charts (1650x825, 1200x1020) and JSON/CSV/text reports."""
    names = ("NaiveBaseline", "Ridge", "HistGradientBoostingRegressor", "RandomForest", "MLP")
    models: list[ModelBenchmarkSummary] = []
    for m_idx, name in enumerate(names):
        base_mae = 2.0 + m_idx * 0.4
        runs = tuple(
            BenchmarkRunRecord(
                run_index=r_idx,
                seed=42 + r_idx,
                train_size=400 + r_idx * 5,
                test_size=10,
                metrics=EvaluationMetrics(
                    mae=base_mae + r_idx * 0.08,
                    rmse=base_mae + 0.5 + r_idx * 0.09,
                    mape=1.1 + m_idx * 0.2,
                    directional_accuracy=0.5 + m_idx * 0.01,
                ),
            )
            for r_idx in range(5)
        )
        dist = MetricDistributionStats(
            mean=base_mae + 0.16,
            std=0.12,
            median=base_mae + 0.16,
            iqr=0.16,
            min_val=base_mae,
            max_val=base_mae + 0.32,
            ci_low=base_mae + 0.01,
            ci_high=base_mae + 0.31,
        )
        models.append(
            ModelBenchmarkSummary(
                model_name=name,
                runs=runs,
                mae_stats=dist,
                rmse_stats=dist,
                mape_stats=dist,
                directional_accuracy_stats=dist,
                shapiro_mae=ShapiroWilkResult(0.96, 0.72, True, False),
                directional_binomial=DirectionalBinomialResult(6, 10, 0.6, 0.37, False),
            )
        )

    pairs: list[PairwiseComparisonResult] = []
    dms: list[DieboldMarianoResult] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            sig = i == 0 and j >= 3
            p_h = 0.02 if sig else 0.45
            pairs.append(
                PairwiseComparisonResult(
                    model_a=names[i],
                    model_b=names[j],
                    mean_mae_diff=-0.5 if sig else -0.1,
                    wilcoxon_statistic=1.0,
                    p_raw=p_h / 2.0,
                    p_holm=p_h,
                    cohens_d=-1.2 if sig else -0.3,
                    better_model=names[i],
                    significant=sig,
                )
            )
            dms.append(
                DieboldMarianoResult(
                    model_a=names[i],
                    model_b=names[j],
                    dm_statistic=-2.1 if sig else -0.5,
                    p_raw=p_h / 2.0,
                    p_holm=p_h,
                    better_model=names[i],
                    significant=sig,
                )
            )

    report = StatisticalBenchmarkReport(
        ticker="AAPL",
        last_trading_date=date(2026, 12, 11),
        mode="walk-forward",
        n_runs=5,
        alpha=0.05,
        base_random_state=42,
        feature_groups=("technical", "fundamental", "macro"),
        feature_filter_enabled=True,
        min_variance=1e-12,
        max_correlation=0.95,
        best_model_by_mean_mae="NaiveBaseline",
        models=tuple(models),
        friedman=FriedmanTestResult(14.2, 0.0067, True),
        pairwise_wilcoxon=tuple(pairs),
        diebold_mariano=tuple(dms),
    )

    paths_a = write_benchmark_charts(report, tmp_path / "bench_a")
    paths_b = write_benchmark_charts(report, tmp_path / "bench_b")
    assert paths_a.model_distributions.name == "aapl_model_distributions.png"
    assert paths_a.hypothesis_matrix.name == "aapl_hypothesis_matrix.png"
    assert _read_png_dimensions(paths_a.model_distributions) == (1650, 825)
    assert _read_png_dimensions(paths_a.hypothesis_matrix) == (1200, 1020)
    assert paths_a.model_distributions.read_bytes() == paths_b.model_distributions.read_bytes()
    assert paths_a.hypothesis_matrix.read_bytes() == paths_b.hypothesis_matrix.read_bytes()
    assert "matplotlib.pyplot" not in sys.modules

    text = format_benchmark_summary(report, chart_paths=paths_a)
    assert "Friedman omnibus test:" in text
    assert "Pairwise Wilcoxon" in text
    assert "Diebold-Mariano" in text
    assert DISCLAIMER in text

    payload = json.loads(format_benchmark_json(report))
    assert payload["n_runs"] == 5
    assert payload["notice"] == DISCLAIMER
    assert "effect_size" in payload["pairwise_wilcoxon"][0]

    csv_rows = list(csv.DictReader(io.StringIO(format_benchmark_csv(report))))
    assert len(csv_rows) == 25  # 5 models * 5 runs
    assert all(row["notice"] == DISCLAIMER for row in csv_rows)
