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
    write_json_report,
)
from stock_price_prediction.types import ForecastResult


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
