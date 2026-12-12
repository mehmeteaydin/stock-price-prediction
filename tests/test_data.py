"""Tests for ticker and historical CSV validation in the data module."""

from pathlib import Path

import pytest

from stock_price_prediction.data import load_close_csv, validate_ticker
from stock_price_prediction.errors import (
    DataFetchError,
    DataValidationError,
    InsufficientHistoryError,
)


@pytest.mark.parametrize(
    "bad_ticker",
    [
        "",
        " ",
        " AAPL",
        "AAPL ",
        "aapl",
        "TOOLONGTICKER",
        "../AAPL",
        "AAPL;rm",
        "AAPL/MSFT",
        "AA..PL",
    ],
)
def test_malformed_tickers_rejected(bad_ticker: str) -> None:
    """Reject empty, lowercase, overlength, whitespace, and path/shell ticker inputs."""
    with pytest.raises(DataValidationError):
        validate_ticker(bad_ticker)


def test_invalid_history_csv_rejected(tmp_path: Path) -> None:
    """Reject missing files, missing headers, bad dates/prices, unsorted dates, and <2 rows."""
    missing_file = tmp_path / "missing.csv"
    with pytest.raises(DataFetchError):
        load_close_csv(missing_file, "AAPL")

    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(DataValidationError):
        load_close_csv(empty_file, "AAPL")

    wrong_headers = tmp_path / "wrong_headers.csv"
    wrong_headers.write_text("Date,Open\n2025-01-02,100.0\n2025-01-03,101.0\n", encoding="utf-8")
    with pytest.raises(DataValidationError):
        load_close_csv(wrong_headers, "AAPL")

    non_ascending = tmp_path / "non_ascending.csv"
    non_ascending.write_text(
        "Date,Close\n2025-01-03,101.0\n2025-01-02,100.0\n",
        encoding="utf-8",
    )
    with pytest.raises(DataValidationError):
        load_close_csv(non_ascending, "AAPL")

    duplicate_date = tmp_path / "duplicate_date.csv"
    duplicate_date.write_text(
        "Date,Close\n2025-01-02,100.0\n2025-01-02,101.0\n",
        encoding="utf-8",
    )
    with pytest.raises(DataValidationError):
        load_close_csv(duplicate_date, "AAPL")

    nan_close = tmp_path / "nan_close.csv"
    nan_close.write_text(
        "Date,Close\n2025-01-02,100.0\n2025-01-03,nan\n",
        encoding="utf-8",
    )
    with pytest.raises(DataValidationError):
        load_close_csv(nan_close, "AAPL")

    non_positive_close = tmp_path / "non_positive.csv"
    non_positive_close.write_text(
        "Date,Close\n2025-01-02,100.0\n2025-01-03,0.0\n",
        encoding="utf-8",
    )
    with pytest.raises(DataValidationError):
        load_close_csv(non_positive_close, "AAPL")

    one_row = tmp_path / "one_row.csv"
    one_row.write_text("Date,Close\n2025-01-02,100.0\n", encoding="utf-8")
    with pytest.raises(InsufficientHistoryError):
        load_close_csv(one_row, "AAPL")
