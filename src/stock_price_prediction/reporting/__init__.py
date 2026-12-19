"""Terminal, structured report, and headless chart formatting."""

from stock_price_prediction.reporting.charts import (
    render_actual_vs_predicted_chart,
    render_metric_comparison_chart,
    render_retained_features_chart,
    validate_charts_dir,
    write_comparison_charts,
)
from stock_price_prediction.reporting.formatter import (
    DISCLAIMER,
    ChartPaths,
    format_comparison_csv,
    format_comparison_json,
    format_comparison_summary,
    format_json,
    format_summary,
    validate_output_path,
    write_comparison_csv_report,
    write_comparison_json_report,
    write_json_report,
)

__all__ = [
    "ChartPaths",
    "DISCLAIMER",
    "format_comparison_csv",
    "format_comparison_json",
    "format_comparison_summary",
    "format_json",
    "format_summary",
    "render_actual_vs_predicted_chart",
    "render_metric_comparison_chart",
    "render_retained_features_chart",
    "validate_charts_dir",
    "validate_output_path",
    "write_comparison_charts",
    "write_comparison_csv_report",
    "write_comparison_json_report",
    "write_json_report",
]
