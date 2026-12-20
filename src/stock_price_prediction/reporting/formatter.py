"""Deterministic terminal summaries and safe JSON/CSV report serialization."""

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path

from stock_price_prediction.errors import ReportingError
from stock_price_prediction.types import (
    EvaluationMetrics,
    ForecastResult,
    MultiModelForecastReport,
    StatisticalBenchmarkReport,
)

DISCLAIMER: str = "Informational/research forecast only — not financial advice."


@dataclass(frozen=True, slots=True)
class ChartPaths:
    """File paths for rendered multi-model comparison PNG charts."""

    actual_vs_predicted: Path
    metric_comparison: Path
    retained_features: Path | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkChartPaths:
    """File paths for rendered statistical benchmark PNG charts."""

    model_distributions: Path
    hypothesis_matrix: Path


def validate_output_path(output_path: Path) -> Path:
    """Reject empty paths, directory traversal ('..'), and directory targets."""
    raw = str(output_path).strip()
    if not raw or raw == ".":
        raise ReportingError("Output path must be a valid file path.")
    if ".." in output_path.parts:
        raise ReportingError(
            f"Unsafe output path '{output_path}': directory traversal ('..') is forbidden."
        )
    if output_path.exists() and output_path.is_dir():
        raise ReportingError(f"Output path '{output_path}' points to an existing directory.")
    return output_path


def _write_validated_text(content: str, output_path: Path, *, label: str) -> Path:
    validated = validate_output_path(output_path)
    try:
        validated.parent.mkdir(parents=True, exist_ok=True)
        validated.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise ReportingError(f"Failed to write {label} to '{validated}': {exc}") from exc
    return validated


def _metrics_dict(metrics: EvaluationMetrics) -> dict[str, float]:
    return {
        "directional_accuracy": round(metrics.directional_accuracy, 6),
        "mae": round(metrics.mae, 6),
        "mape": round(metrics.mape, 6),
        "rmse": round(metrics.rmse, 6),
    }


def format_summary(result: ForecastResult) -> str:
    """Format a concise multi-line forecast summary for stdout."""
    lines = [
        f"Ticker: {result.ticker}",
        f"Last trading date: {result.last_trading_date.isoformat()}",
        f"Last close: {result.last_close:.2f}",
        f"Predicted next close: {result.predicted_close:.2f}",
        f"Model: {result.model_name}",
        f"Notice: {DISCLAIMER}",
    ]
    return "\n".join(lines) + "\n"


def format_json(result: ForecastResult) -> str:
    """Serialize a forecast result into deterministic sorted JSON."""
    payload: dict[str, str | float] = {
        "last_close": round(result.last_close, 2),
        "last_trading_date": result.last_trading_date.isoformat(),
        "model_name": result.model_name,
        "notice": DISCLAIMER,
        "predicted_close": round(result.predicted_close, 2),
        "ticker": result.ticker,
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def write_json_report(result: ForecastResult, output_path: Path) -> Path:
    """Validate the destination path and write the JSON forecast report."""
    return _write_validated_text(format_json(result), output_path, label="JSON report")


def format_comparison_summary(
    report: MultiModelForecastReport,
    *,
    chart_paths: ChartPaths | None = None,
) -> str:
    """Format deterministic 70/15/15 model comparison metrics and next-day forecasts."""
    train_size, val_size, test_size = report.split_sizes
    lines = [
        f"Ticker: {report.ticker}",
        f"Last trading date: {report.last_trading_date.isoformat()}",
        f"Last close: {report.last_close:.2f}",
        f"Selected model (lowest Val MAE): {report.selected_model}",
        f"Predicted next close: {report.predicted_close:.2f}",
        f"Feature groups: {', '.join(report.feature_groups)}",
        f"Split sizes (train/val/test): {train_size}/{val_size}/{test_size}",
        "Model comparison:",
    ]
    for entry in report.models:
        v = entry.validation_metrics
        t = entry.test_metrics
        lines.append(
            f"  {entry.model_name}: "
            f"Val(MAE={v.mae:.4f}, RMSE={v.rmse:.4f}, MAPE={v.mape:.2f}%, "
            f"DirAcc={v.directional_accuracy:.2%}) | "
            f"Test(MAE={t.mae:.4f}, RMSE={t.rmse:.4f}, MAPE={t.mape:.2f}%, "
            f"DirAcc={t.directional_accuracy:.2%}) | "
            f"Next={entry.predicted_next_close:.2f}"
        )
    if report.feature_selection is not None:
        fs = report.feature_selection
        retained_items = ", ".join(
            f"{entry.name}[{entry.group}, |r|={entry.target_abs_correlation:.3f}]"
            for entry in fs.retained
        )
        dropped_items = (
            ", ".join(
                (
                    f"{entry.name}[{entry.group}: {entry.reason} -> {entry.correlated_with}]"
                    if entry.correlated_with is not None
                    else f"{entry.name}[{entry.group}: {entry.reason}]"
                )
                for entry in fs.dropped
            )
            if fs.dropped
            else "none"
        )
        lines.append(
            f"Feature filter: enabled={str(fs.enabled).lower()} "
            f"(retained {len(fs.retained)}/{fs.total_input_features}, "
            f"dropped {len(fs.dropped)}; min_var={fs.min_variance:.1e}, "
            f"max_corr={fs.max_correlation:.2f})"
        )
        lines.append(f"Retained features: {retained_items}")
        lines.append(f"Dropped features: {dropped_items}")
    if chart_paths is not None:
        chart_items = [
            f"actual_vs_predicted={chart_paths.actual_vs_predicted}",
            f"metric_comparison={chart_paths.metric_comparison}",
        ]
        if chart_paths.retained_features is not None:
            chart_items.append(f"retained_features={chart_paths.retained_features}")
        lines.append("Charts: " + ", ".join(chart_items))
    lines.append(f"Notice: {DISCLAIMER}")
    return "\n".join(lines) + "\n"


def format_comparison_json(report: MultiModelForecastReport) -> str:
    """Serialize a multi-model evaluation report into deterministic sorted JSON."""
    train_size, val_size, test_size = report.split_sizes
    models_payload: dict[str, object] = {
        entry.model_name: {
            "predicted_next_close": round(entry.predicted_next_close, 4),
            "test": _metrics_dict(entry.test_metrics),
            "validation": _metrics_dict(entry.validation_metrics),
        }
        for entry in report.models
    }
    payload: dict[str, object] = {
        "disclaimer": DISCLAIMER,
        "feature_groups": list(report.feature_groups),
        "last_close": round(report.last_close, 4),
        "last_trading_date": report.last_trading_date.isoformat(),
        "model_name": report.selected_model,
        "models": models_payload,
        "notice": DISCLAIMER,
        "predicted_close": round(report.predicted_close, 4),
        "random_state": report.random_state,
        "selected_model": report.selected_model,
        "split_sizes": {
            "test": test_size,
            "train": train_size,
            "validation": val_size,
        },
        "ticker": report.ticker,
    }
    if report.feature_selection is not None:
        fs = report.feature_selection
        payload["feature_selection"] = {
            "dropped": [
                {
                    "correlated_with": item.correlated_with,
                    "group": item.group,
                    "name": item.name,
                    "reason": item.reason,
                }
                for item in fs.dropped
            ],
            "dropped_count": len(fs.dropped),
            "enabled": fs.enabled,
            "max_correlation": fs.max_correlation,
            "min_variance": fs.min_variance,
            "retained": [
                {
                    "group": item.group,
                    "name": item.name,
                    "target_abs_correlation": round(item.target_abs_correlation, 6),
                }
                for item in fs.retained
            ],
            "retained_count": len(fs.retained),
            "total_input_features": fs.total_input_features,
        }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def write_comparison_json_report(
    report: MultiModelForecastReport,
    output_path: Path,
) -> Path:
    """Validate destination path and write multi-model JSON report."""
    return _write_validated_text(
        format_comparison_json(report), output_path, label="comparison JSON report"
    )


def format_comparison_csv(report: MultiModelForecastReport) -> str:
    """Serialize strictly out-of-sample Test actual vs. predicted rows as CSV."""
    n_test = len(report.test_dates)
    if len(report.test_actuals) != n_test:
        raise ReportingError("Test dates and test actuals length mismatch in comparison report.")
    for entry in report.models:
        if len(entry.test_predictions) != n_test:
            raise ReportingError(
                f"Model '{entry.model_name}' test predictions length {len(entry.test_predictions)} "
                f"does not match test dates length {n_test}."
            )

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["date", "actual_close", *[entry.model_name for entry in report.models]])
    for row_idx, test_date in enumerate(report.test_dates):
        writer.writerow(
            [
                test_date.isoformat(),
                f"{report.test_actuals[row_idx]:.6f}",
                *[f"{entry.test_predictions[row_idx]:.6f}" for entry in report.models],
            ]
        )
    return buf.getvalue()


def write_comparison_csv_report(
    report: MultiModelForecastReport,
    output_path: Path,
) -> Path:
    """Validate destination path and write out-of-sample Test trajectories CSV."""
    return _write_validated_text(
        format_comparison_csv(report), output_path, label="comparison CSV report"
    )


def _dist_stats_dict(
    stats_obj: object,
) -> dict[str, float]:
    from stock_price_prediction.types import MetricDistributionStats

    assert isinstance(stats_obj, MetricDistributionStats)
    return {
        "ci_high": round(stats_obj.ci_high, 6),
        "ci_low": round(stats_obj.ci_low, 6),
        "iqr": round(stats_obj.iqr, 6),
        "max": round(stats_obj.max_val, 6),
        "mean": round(stats_obj.mean, 6),
        "median": round(stats_obj.median, 6),
        "min": round(stats_obj.min_val, 6),
        "std": round(stats_obj.std, 6),
    }


def format_benchmark_summary(
    report: StatisticalBenchmarkReport,
    *,
    chart_paths: BenchmarkChartPaths | None = None,
) -> str:
    """Format repeated statistical benchmark and hypothesis test results for stdout."""
    lines = [
        f"Ticker: {report.ticker}",
        f"Last trading date: {report.last_trading_date.isoformat()}",
        (
            f"Benchmark mode: {report.mode} | runs={report.n_runs} | "
            f"alpha={report.alpha:.4g} | base_seed={report.base_random_state}"
        ),
        f"Feature groups: {', '.join(report.feature_groups)}",
        (
            f"Feature filter: enabled={str(report.feature_filter_enabled).lower()} "
            f"(min_var={report.min_variance:.1e}, max_corr={report.max_correlation:.2f})"
        ),
        f"Best model (lowest mean MAE): {report.best_model_by_mean_mae}",
        "Model distributions (mean +/- std [95% CI]):",
    ]
    for model in report.models:
        ms = model.mae_stats
        rs = model.rmse_stats
        sh = model.shapiro_mae
        bi = model.directional_binomial
        sh_label = "skipped(zero-var)" if sh.skipped_zero_variance else f"p={sh.p_value:.4g}"
        lines.append(
            f"  {model.model_name}: "
            f"MAE={ms.mean:.4f} +/- {ms.std:.4f} [{ms.ci_low:.4f}, {ms.ci_high:.4f}] | "
            f"RMSE={rs.mean:.4f} +/- {rs.std:.4f} | "
            f"Shapiro({sh_label}) | "
            f"DirBinom({bi.n_hits}/{bi.n_trials}, acc={bi.observed_accuracy:.2%}, "
            f"p={bi.p_value:.4g}, sig={str(bi.significant).lower()})"
        )
    fr = report.friedman
    lines.append(
        f"Friedman omnibus test: chi2={fr.statistic:.4f}, p={fr.p_value:.4g}, "
        f"significant={str(fr.significant).lower()}"
    )
    lines.append("Pairwise Wilcoxon (Holm-Bonferroni corrected):")
    for pair in report.pairwise_wilcoxon:
        d_text = f"{pair.cohens_d:.3f}" if pair.cohens_d is not None else "n/a"
        better = pair.better_model if pair.better_model is not None else "tie"
        lines.append(
            f"  {pair.model_a} vs {pair.model_b}: "
            f"p_raw={pair.p_raw:.4g}, p_holm={pair.p_holm:.4g}, "
            f"effect_size={d_text}, better={better}, "
            f"sig={str(pair.significant).lower()}"
        )
    lines.append("Diebold-Mariano HAC forecast-error tests:")
    for dm in report.diebold_mariano:
        better = dm.better_model if dm.better_model is not None else "tie"
        lines.append(
            f"  {dm.model_a} vs {dm.model_b}: "
            f"dm={dm.dm_statistic:.4f}, p_raw={dm.p_raw:.4g}, p_holm={dm.p_holm:.4g}, "
            f"better={better}, sig={str(dm.significant).lower()}"
        )
    if chart_paths is not None:
        lines.append(
            "Charts: "
            f"model_distributions={chart_paths.model_distributions}, "
            f"hypothesis_matrix={chart_paths.hypothesis_matrix}"
        )
    lines.append(f"Notice: {DISCLAIMER}")
    return "\n".join(lines) + "\n"


def format_benchmark_json(report: StatisticalBenchmarkReport) -> str:
    """Serialize statistical benchmark results into deterministic sorted JSON."""
    payload: dict[str, object] = {
        "alpha": report.alpha,
        "base_random_state": report.base_random_state,
        "best_model_by_mean_mae": report.best_model_by_mean_mae,
        "diebold_mariano": [
            {
                "better_model": item.better_model,
                "dm_statistic": round(item.dm_statistic, 6),
                "model_a": item.model_a,
                "model_b": item.model_b,
                "p_holm": round(item.p_holm, 6),
                "p_raw": round(item.p_raw, 6),
                "significant": item.significant,
            }
            for item in report.diebold_mariano
        ],
        "disclaimer": DISCLAIMER,
        "feature_filter": {
            "enabled": report.feature_filter_enabled,
            "max_correlation": report.max_correlation,
            "min_variance": report.min_variance,
        },
        "feature_groups": list(report.feature_groups),
        "friedman": {
            "p_value": round(report.friedman.p_value, 6),
            "significant": report.friedman.significant,
            "statistic": round(report.friedman.statistic, 6),
        },
        "last_trading_date": report.last_trading_date.isoformat(),
        "mode": report.mode,
        "models": {
            model.model_name: {
                "directional_accuracy": _dist_stats_dict(model.directional_accuracy_stats),
                "directional_binomial": {
                    "n_hits": model.directional_binomial.n_hits,
                    "n_trials": model.directional_binomial.n_trials,
                    "observed_accuracy": round(model.directional_binomial.observed_accuracy, 6),
                    "p_value": round(model.directional_binomial.p_value, 6),
                    "significant": model.directional_binomial.significant,
                },
                "mae": _dist_stats_dict(model.mae_stats),
                "mape": _dist_stats_dict(model.mape_stats),
                "rmse": _dist_stats_dict(model.rmse_stats),
                "runs": [
                    {
                        "directional_accuracy": round(rec.metrics.directional_accuracy, 6),
                        "mae": round(rec.metrics.mae, 6),
                        "mape": round(rec.metrics.mape, 6),
                        "rmse": round(rec.metrics.rmse, 6),
                        "run_index": rec.run_index,
                        "seed": rec.seed,
                        "test_size": rec.test_size,
                        "train_size": rec.train_size,
                    }
                    for rec in model.runs
                ],
                "shapiro_mae": {
                    "is_normal": model.shapiro_mae.is_normal,
                    "p_value": round(model.shapiro_mae.p_value, 6),
                    "skipped_zero_variance": model.shapiro_mae.skipped_zero_variance,
                    "statistic": round(model.shapiro_mae.statistic, 6),
                },
            }
            for model in report.models
        },
        "n_runs": report.n_runs,
        "notice": DISCLAIMER,
        "pairwise_wilcoxon": [
            {
                "better_model": item.better_model,
                "effect_size": round(item.cohens_d, 6) if item.cohens_d is not None else None,
                "mean_mae_diff": round(item.mean_mae_diff, 6),
                "model_a": item.model_a,
                "model_b": item.model_b,
                "p_holm": round(item.p_holm, 6),
                "p_raw": round(item.p_raw, 6),
                "significant": item.significant,
                "wilcoxon_statistic": round(item.wilcoxon_statistic, 6),
            }
            for item in report.pairwise_wilcoxon
        ],
        "ticker": report.ticker,
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def write_benchmark_json_report(
    report: StatisticalBenchmarkReport,
    output_path: Path,
) -> Path:
    """Validate destination path and write statistical benchmark JSON report."""
    return _write_validated_text(
        format_benchmark_json(report), output_path, label="benchmark JSON report"
    )


def format_benchmark_csv(report: StatisticalBenchmarkReport) -> str:
    """Serialize long-form per-run benchmark rows as RFC-clean CSV with BR-8 notice column."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "run_index",
            "seed",
            "model_name",
            "train_size",
            "test_size",
            "mae",
            "rmse",
            "mape",
            "directional_accuracy",
            "notice",
        ]
    )
    for model in report.models:
        for rec in model.runs:
            writer.writerow(
                [
                    rec.run_index,
                    rec.seed,
                    model.model_name,
                    rec.train_size,
                    rec.test_size,
                    f"{rec.metrics.mae:.6f}",
                    f"{rec.metrics.rmse:.6f}",
                    f"{rec.metrics.mape:.6f}",
                    f"{rec.metrics.directional_accuracy:.6f}",
                    DISCLAIMER,
                ]
            )
    return buf.getvalue()


def write_benchmark_csv_report(
    report: StatisticalBenchmarkReport,
    output_path: Path,
) -> Path:
    """Validate destination path and write per-run benchmark metrics CSV."""
    return _write_validated_text(
        format_benchmark_csv(report), output_path, label="benchmark CSV report"
    )
