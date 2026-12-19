"""Headless OOP Matplotlib renderers for multi-model comparison PNG charts."""

import math
import re
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from stock_price_prediction.errors import ReportingError
from stock_price_prediction.reporting.formatter import (
    DISCLAIMER,
    BenchmarkChartPaths,
    ChartPaths,
    validate_output_path,
)
from stock_price_prediction.types import (
    ModelComparisonEntry,
    MultiModelForecastReport,
    StatisticalBenchmarkReport,
)

_SAFE_TICKER_CHARS: re.Pattern[str] = re.compile(r"[^a-z0-9._-]")
_MODEL_STYLES: dict[str, tuple[str, str]] = {
    "NaiveBaseline": ("#6B7280", "--"),
    "Ridge": ("#2563EB", "-"),
    "HistGradientBoostingRegressor": ("#D97706", "-."),
    "RandomForest": ("#059669", ":"),
    "MLP": ("#7C3AED", "-"),
}
_FALLBACK_COLOR: str = "#059669"
_GROUP_COLORS: dict[str, str] = {
    "technical": "#2563EB",
    "fundamental": "#7C3AED",
    "macro": "#0D9488",
}


def validate_charts_dir(charts_dir: Path) -> Path:
    """Reject empty paths, directory traversal ('..'), and existing regular files."""
    raw = str(charts_dir).strip()
    if not raw or raw == ".":
        raise ReportingError("Charts directory path must not be empty.")
    if ".." in charts_dir.parts:
        raise ReportingError(
            f"Unsafe charts directory '{charts_dir}': directory traversal ('..') is forbidden."
        )
    if charts_dir.exists() and not charts_dir.is_dir():
        raise ReportingError(
            f"Charts directory '{charts_dir}' points to an existing non-directory file."
        )
    return charts_dir


def _safe_ticker_prefix(ticker: str) -> str:
    lowered = ticker.strip().lower()
    sanitized = _SAFE_TICKER_CHARS.sub("_", lowered)
    if not sanitized or ".." in sanitized or sanitized in {".", "_"}:
        raise ReportingError(f"Cannot derive safe chart filename prefix from ticker '{ticker}'.")
    return sanitized


def _validate_report_for_charts(report: MultiModelForecastReport) -> None:
    if not report.test_dates:
        raise ReportingError("Cannot render charts without out-of-sample Test dates.")
    if len(report.test_actuals) != len(report.test_dates):
        raise ReportingError("Test dates and test actuals length mismatch in comparison report.")
    if not all(math.isfinite(val) for val in report.test_actuals):
        raise ReportingError("Test actuals must be finite numbers to render charts.")
    if not report.models:
        raise ReportingError("Cannot render charts without model comparison entries.")

    for entry in report.models:
        if len(entry.test_predictions) != len(report.test_dates):
            raise ReportingError(
                f"Model '{entry.model_name}' test predictions length "
                f"({len(entry.test_predictions)}) does not match test dates "
                f"({len(report.test_dates)})."
            )
        if not all(math.isfinite(val) for val in entry.test_predictions):
            raise ReportingError(
                f"Model '{entry.model_name}' test predictions contain non-finite values."
            )
        for split_label, metrics in (
            ("validation", entry.validation_metrics),
            ("test", entry.test_metrics),
        ):
            for value in (
                metrics.mae,
                metrics.rmse,
                metrics.mape,
                metrics.directional_accuracy,
            ):
                if not math.isfinite(value):
                    raise ReportingError(
                        f"Model '{entry.model_name}' {split_label} metrics contain non-finite "
                        "values."
                    )


def _save_figure_png(fig: Figure, output_path: Path, *, title: str) -> Path:
    validated = validate_output_path(output_path)
    try:
        validated.parent.mkdir(parents=True, exist_ok=True)
        FigureCanvasAgg(fig)
        fig.savefig(
            str(validated),
            format="png",
            dpi=150,
            metadata={"Software": "stock-price-prediction", "Title": title},
        )
    except OSError as exc:
        raise ReportingError(f"Failed to write chart PNG to '{validated}': {exc}") from exc
    finally:
        fig.clear()
    return validated


def _model_style(model_name: str) -> tuple[str, str]:
    return _MODEL_STYLES.get(model_name, (_FALLBACK_COLOR, "-"))


def render_actual_vs_predicted_chart(
    report: MultiModelForecastReport,
    output_path: Path,
) -> Path:
    """Render out-of-sample Test actual vs. predicted closing prices headlessly as PNG."""
    _validate_report_for_charts(report)
    train_size, val_size, test_size = report.split_sizes
    n_points = len(report.test_dates)
    x_positions = list(range(n_points))
    fig = Figure(figsize=(10.0, 5.5), dpi=150)
    try:
        ax = fig.subplots()
        ax.plot(
            x_positions,
            report.test_actuals,
            color="#111827",
            linewidth=2.2,
            label="Actual Close",
        )
        for entry in report.models:
            color, linestyle = _model_style(entry.model_name)
            label = entry.model_name
            if entry.model_name == report.selected_model:
                label = f"{label} (selected)"
            ax.plot(
                x_positions,
                entry.test_predictions,
                color=color,
                linestyle=linestyle,
                linewidth=1.7,
                label=label,
            )

        n_ticks = min(6, n_points)
        if n_ticks == 1:
            tick_indices = [0]
        else:
            tick_indices = sorted(
                {round(i * (n_points - 1) / (n_ticks - 1)) for i in range(n_ticks)}
            )
        ax.set_xticks(tick_indices)
        ax.set_xticklabels(
            [report.test_dates[idx].isoformat() for idx in tick_indices],
            fontsize=8,
        )
        ax.set_title(
            f"{report.ticker} — Test Actual vs. Predicted Close "
            f"(Split {train_size}/{val_size}/{test_size}, Selected: {report.selected_model})",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Trading Date")
        ax.set_ylabel("Adjusted Close Price")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="best", frameon=True)
        fig.text(0.5, 0.01, DISCLAIMER, ha="center", va="bottom", fontsize=8, color="#4B5563")
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
        return _save_figure_png(
            fig,
            output_path,
            title=f"{report.ticker} Actual vs Predicted Close",
        )
    finally:
        fig.clear()


def _short_name(model_name: str) -> str:
    if model_name == "HistGradientBoostingRegressor":
        return "HistGBR"
    if model_name == "RandomForest":
        return "RF"
    if model_name == "NaiveBaseline":
        return "Naive"
    return model_name


def _short_model_label(entry: ModelComparisonEntry, selected_model: str) -> str:
    base = _short_name(entry.model_name)
    return f"{base}*" if entry.model_name == selected_model else base


def render_metric_comparison_chart(
    report: MultiModelForecastReport,
    output_path: Path,
) -> Path:
    """Render a 2x2 bar comparison of out-of-sample Test metrics benchmarked vs. NaiveBaseline."""
    _validate_report_for_charts(report)
    train_size, val_size, test_size = report.split_sizes
    labels = [_short_model_label(entry, report.selected_model) for entry in report.models]
    colors = [_model_style(entry.model_name)[0] for entry in report.models]
    positions = list(range(len(report.models)))

    metric_panels: tuple[tuple[str, str, list[float], str], ...] = (
        (
            "Test MAE (lower is better)",
            "MAE",
            [entry.test_metrics.mae for entry in report.models],
            "{:.3f}",
        ),
        (
            "Test RMSE (lower is better)",
            "RMSE",
            [entry.test_metrics.rmse for entry in report.models],
            "{:.3f}",
        ),
        (
            "Test MAPE % (lower is better)",
            "MAPE (%)",
            [entry.test_metrics.mape for entry in report.models],
            "{:.2f}%",
        ),
        (
            "Test Directional Accuracy % (higher is better)",
            "Accuracy (%)",
            [entry.test_metrics.directional_accuracy * 100.0 for entry in report.models],
            "{:.1f}%",
        ),
    )

    fig = Figure(figsize=(10.0, 7.0), dpi=150)
    try:
        axes = fig.subplots(2, 2).ravel()
        for ax, (panel_title, ylabel, values, fmt) in zip(axes, metric_panels, strict=True):
            bars = ax.bar(positions, values, color=colors, width=0.55, edgecolor="#1F2937")
            max_val = max(values) if values else 0.0
            ax.set_ylim(0.0, max(max_val * 1.18, 1.0))
            ax.set_xticks(positions)
            ax.set_xticklabels(labels, fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_title(panel_title, fontsize=10, fontweight="bold")
            ax.grid(True, axis="y", linestyle=":", alpha=0.4)
            for bar, val in zip(bars, values, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height(),
                    fmt.format(val),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        fig.suptitle(
            f"{report.ticker} — Out-of-Sample Test Metric Comparison "
            f"(Split {train_size}/{val_size}/{test_size}, * = {report.selected_model})",
            fontsize=11,
            fontweight="bold",
        )
        fig.text(0.5, 0.01, DISCLAIMER, ha="center", va="bottom", fontsize=8, color="#4B5563")
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))
        return _save_figure_png(
            fig,
            output_path,
            title=f"{report.ticker} Test Metric Comparison",
        )
    finally:
        fig.clear()


def render_retained_features_chart(
    report: MultiModelForecastReport,
    output_path: Path,
) -> Path:
    """Render a headless PNG bar chart of features retained by training filtering."""
    fs = report.feature_selection
    if fs is None or not fs.retained:
        raise ReportingError(
            "Cannot render retained-features chart without retained feature selection metadata."
        )
    for item in fs.retained:
        if not math.isfinite(item.target_abs_correlation):
            raise ReportingError(
                f"Feature '{item.name}' has non-finite target correlation metadata."
            )

    names = [item.name for item in fs.retained]
    corrs = [item.target_abs_correlation for item in fs.retained]
    colors = [_GROUP_COLORS.get(item.group, "#4B5563") for item in fs.retained]
    y_positions = list(range(len(names)))
    max_corr = max(corrs) if corrs else 0.0
    filter_mode = "Filtered" if fs.enabled else "Unfiltered"

    fig = Figure(figsize=(10.0, 7.5), dpi=150)
    try:
        ax = fig.subplots()
        bars = ax.barh(y_positions, corrs, color=colors, edgecolor="#1F2937", height=0.68)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0.0, max(max_corr * 1.18, 0.1))
        ax.set_xlabel("Training |Pearson r| vs. Next Close")
        ax.set_title(
            f"{report.ticker} — {filter_mode} Retained Features "
            f"({len(fs.retained)}/{fs.total_input_features} kept, "
            f"{len(fs.dropped)} dropped)",
            fontsize=11,
            fontweight="bold",
        )
        ax.grid(True, axis="x", linestyle=":", alpha=0.4)
        for bar, corr_val in zip(bars, corrs, strict=True):
            ax.text(
                bar.get_width() + max(max_corr * 0.012, 0.002),
                bar.get_y() + bar.get_height() / 2.0,
                f"{corr_val:.3f}",
                va="center",
                ha="left",
                fontsize=7.5,
            )

        seen_groups = tuple(dict.fromkeys(item.group for item in fs.retained))
        legend_handles = [
            Patch(
                facecolor=_GROUP_COLORS.get(grp, "#4B5563"),
                edgecolor="#1F2937",
                label=grp,
            )
            for grp in seen_groups
        ]
        if legend_handles:
            ax.legend(handles=legend_handles, title="Feature Group", loc="lower right", fontsize=8)

        fig.text(0.5, 0.01, DISCLAIMER, ha="center", va="bottom", fontsize=8, color="#4B5563")
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
        return _save_figure_png(
            fig,
            output_path,
            title=f"{report.ticker} Retained Features",
        )
    finally:
        fig.clear()


def write_comparison_charts(
    report: MultiModelForecastReport,
    charts_dir: Path,
) -> ChartPaths:
    """Validate charts_dir, write comparison PNG charts, and return their paths."""
    validated_dir = validate_charts_dir(charts_dir)
    _validate_report_for_charts(report)
    prefix = _safe_ticker_prefix(report.ticker)
    try:
        validated_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ReportingError(
            f"Failed to prepare charts directory '{validated_dir}': {exc}"
        ) from exc

    actual_path = render_actual_vs_predicted_chart(
        report, validated_dir / f"{prefix}_actual_vs_predicted.png"
    )
    metric_path = render_metric_comparison_chart(
        report, validated_dir / f"{prefix}_metric_comparison.png"
    )
    retained_path: Path | None = None
    if report.feature_selection is not None and report.feature_selection.retained:
        retained_path = render_retained_features_chart(
            report, validated_dir / f"{prefix}_retained_features.png"
        )
    return ChartPaths(
        actual_vs_predicted=actual_path,
        metric_comparison=metric_path,
        retained_features=retained_path,
    )


def render_model_distributions_chart(
    report: StatisticalBenchmarkReport,
    output_path: Path,
) -> Path:
    """Render side-by-side MAE & RMSE boxplots with deterministic per-run scatter overlay."""
    if not report.models:
        raise ReportingError("Cannot render distribution chart without benchmark models.")
    labels = [_short_name(model.model_name) for model in report.models]
    colors = [_model_style(model.model_name)[0] for model in report.models]
    mae_series = [[rec.metrics.mae for rec in model.runs] for model in report.models]
    rmse_series = [[rec.metrics.rmse for rec in model.runs] for model in report.models]
    for series_label, all_vals in (("MAE", mae_series), ("RMSE", rmse_series)):
        for model_name, vals in zip(labels, all_vals, strict=True):
            if not vals or not all(math.isfinite(v) for v in vals):
                raise ReportingError(
                    f"Model '{model_name}' {series_label} distribution contains invalid values."
                )

    fig = Figure(figsize=(11.0, 5.5), dpi=150)
    try:
        axes = fig.subplots(1, 2)
        panels = (
            (axes[0], "MAE Distribution (lower is better)", "MAE", mae_series),
            (axes[1], "RMSE Distribution (lower is better)", "RMSE", rmse_series),
        )
        for ax, panel_title, ylabel, series_list in panels:
            for idx, (vals, color) in enumerate(zip(series_list, colors, strict=True), start=1):
                arr = np.asarray(vals, dtype=np.float64)
                q1, med, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
                iqr = float(q3 - q1)
                low_bound = float(q1) - 1.5 * iqr
                high_bound = float(q3) + 1.5 * iqr
                whisker_vals_low = arr[arr >= low_bound]
                whisker_vals_high = arr[arr <= high_bound]
                w_low = float(np.min(whisker_vals_low)) if whisker_vals_low.size else float(q1)
                w_high = float(np.max(whisker_vals_high)) if whisker_vals_high.size else float(q3)
                box_half = 0.28
                # Draw pure OOP boxplot (Rectangle + lines) so matplotlib.pyplot is never imported.
                box = Rectangle(
                    (idx - box_half, float(q1)),
                    box_half * 2.0,
                    max(iqr, 0.0),
                    facecolor=color,
                    alpha=0.35,
                    edgecolor="#1F2937",
                    linewidth=1.0,
                    zorder=2,
                )
                ax.add_patch(box)
                ax.plot(
                    [idx - box_half, idx + box_half],
                    [float(med), float(med)],
                    color="#111827",
                    linewidth=1.5,
                    zorder=4,
                )
                ax.plot([idx, idx], [w_low, float(q1)], color="#1F2937", linewidth=1.0, zorder=1)
                ax.plot([idx, idx], [float(q3), w_high], color="#1F2937", linewidth=1.0, zorder=1)
                cap_half = 0.14
                ax.plot(
                    [idx - cap_half, idx + cap_half],
                    [w_low, w_low],
                    color="#1F2937",
                    linewidth=1.0,
                    zorder=1,
                )
                ax.plot(
                    [idx - cap_half, idx + cap_half],
                    [w_high, w_high],
                    color="#1F2937",
                    linewidth=1.0,
                    zorder=1,
                )
                offsets = np.linspace(-0.15, 0.15, len(vals)) if len(vals) > 1 else np.array([0.0])
                ax.scatter(
                    np.full(len(vals), float(idx)) + offsets,
                    vals,
                    color=color,
                    alpha=0.72,
                    s=14,
                    edgecolors="none",
                    zorder=3,
                )
            ax.set_xticks(list(range(1, len(labels) + 1)))
            ax.set_xticklabels(labels, fontsize=9)
            ax.set_xlim(0.4, len(labels) + 0.6)
            ax.set_title(panel_title, fontsize=10, fontweight="bold")
            ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(True, axis="y", linestyle=":", alpha=0.4)

        fig.suptitle(
            f"{report.ticker} — Repeated Benchmark Distributions "
            f"({report.mode}, N={report.n_runs}, best={report.best_model_by_mean_mae})",
            fontsize=11,
            fontweight="bold",
        )
        fig.text(0.5, 0.01, DISCLAIMER, ha="center", va="bottom", fontsize=8, color="#4B5563")
        fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.93))
        return _save_figure_png(
            fig,
            output_path,
            title=f"{report.ticker} Benchmark Distributions",
        )
    finally:
        fig.clear()


def render_hypothesis_matrix_chart(
    report: StatisticalBenchmarkReport,
    output_path: Path,
) -> Path:
    """Render annotated pairwise Holm-Bonferroni Wilcoxon p-value heatmap."""
    if not report.models:
        raise ReportingError("Cannot render hypothesis matrix without benchmark models.")
    model_names = [model.model_name for model in report.models]
    labels = [_short_name(name) for name in model_names]
    k = len(model_names)
    index_by_name = {name: idx for idx, name in enumerate(model_names)}
    matrix = np.ones((k, k), dtype=np.float64)
    for pair in report.pairwise_wilcoxon:
        if pair.model_a not in index_by_name or pair.model_b not in index_by_name:
            continue
        if not math.isfinite(pair.p_holm):
            raise ReportingError(f"Non-finite p_holm for pair {pair.model_a} vs {pair.model_b}.")
        ia = index_by_name[pair.model_a]
        ib = index_by_name[pair.model_b]
        matrix[ia, ib] = pair.p_holm
        matrix[ib, ia] = pair.p_holm

    fig = Figure(figsize=(8.0, 6.8), dpi=150)
    try:
        ax = fig.subplots()
        im = ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="YlGn_r", aspect="equal")
        ax.set_xticks(range(k))
        ax.set_yticks(range(k))
        ax.set_xticklabels(labels, fontsize=9, rotation=20, ha="right")
        ax.set_yticklabels(labels, fontsize=9)
        for i in range(k):
            for j in range(k):
                if i == j:
                    text = "—"
                    txt_color = "#4B5563"
                else:
                    p_val = float(matrix[i, j])
                    star = "*" if p_val < report.alpha else ""
                    text = f"{p_val:.3f}{star}"
                    txt_color = "#FFFFFF" if p_val < 0.25 else "#111827"
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold" if (i != j and matrix[i, j] < report.alpha) else "normal",
                    color=txt_color,
                )

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Holm-Bonferroni adjusted p-value", fontsize=9)

        fr = report.friedman
        ax.set_title(
            f"Pairwise Wilcoxon p-values (* = p < {report.alpha:.4g})\n"
            f"Friedman chi2={fr.statistic:.2f}, p={fr.p_value:.4g}",
            fontsize=10,
            fontweight="bold",
            pad=10,
        )
        fig.suptitle(
            f"{report.ticker} — Statistical Hypothesis Matrix ({report.mode}, N={report.n_runs})",
            fontsize=11,
            fontweight="bold",
        )
        fig.text(0.5, 0.01, DISCLAIMER, ha="center", va="bottom", fontsize=8, color="#4B5563")
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))
        return _save_figure_png(
            fig,
            output_path,
            title=f"{report.ticker} Hypothesis Matrix",
        )
    finally:
        fig.clear()


def write_benchmark_charts(
    report: StatisticalBenchmarkReport,
    charts_dir: Path,
) -> BenchmarkChartPaths:
    """Validate charts_dir, write both benchmark PNG charts, and return their paths."""
    validated_dir = validate_charts_dir(charts_dir)
    prefix = _safe_ticker_prefix(report.ticker)
    try:
        validated_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ReportingError(
            f"Failed to prepare charts directory '{validated_dir}': {exc}"
        ) from exc
    dist_path = render_model_distributions_chart(
        report, validated_dir / f"{prefix}_model_distributions.png"
    )
    matrix_path = render_hypothesis_matrix_chart(
        report, validated_dir / f"{prefix}_hypothesis_matrix.png"
    )
    return BenchmarkChartPaths(
        model_distributions=dist_path,
        hypothesis_matrix=matrix_path,
    )
