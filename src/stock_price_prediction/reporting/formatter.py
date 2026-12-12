"""Deterministic terminal summaries and safe JSON report serialization."""

import json
from pathlib import Path

from stock_price_prediction.errors import ReportingError
from stock_price_prediction.types import ForecastResult

DISCLAIMER: str = "Informational/research forecast only — not financial advice."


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
    validated = validate_output_path(output_path)
    content = format_json(result)
    try:
        validated.parent.mkdir(parents=True, exist_ok=True)
        validated.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise ReportingError(f"Failed to write JSON report to '{validated}': {exc}") from exc
    return validated
