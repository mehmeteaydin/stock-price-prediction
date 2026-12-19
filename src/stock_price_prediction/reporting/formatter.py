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
)

DISCLAIMER: str = "Informational/research forecast only — not financial advice."


@dataclass(frozen=True, slots=True)
class ChartPaths:
    """File paths for rendered multi-model comparison PNG charts."""

    actual_vs_predicted: Path
    metric_comparison: Path
    retained_features: Path | None = None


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
