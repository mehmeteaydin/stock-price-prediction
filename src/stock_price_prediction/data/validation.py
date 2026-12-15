"""Boundary validation and leak-free alignment helpers for market data."""

import csv
import math
import re
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from stock_price_prediction.errors import (
    DataFetchError,
    DataValidationError,
    InsufficientHistoryError,
)
from stock_price_prediction.types import MacroSeries, PriceRecord, PriceSeries

TICKER_PATTERN: re.Pattern[str] = re.compile(r"^[A-Z0-9.\-^=]{1,12}$")
_ISO_DATE_PATTERN: re.Pattern[str] = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MIN_TRADING_DAYS: int = 2
MIN_YFINANCE_TRADING_DAYS: int = 500
DEFAULT_MACRO_SYMBOLS: tuple[str, ...] = (
    "^TNX",
    "^VIX",
    "^GSPC",
    "DX-Y.NYB",
    "GC=F",
    "RB=F",
)


def validate_ticker(ticker: str) -> str:
    """Validate a single ticker symbol against the strict allowlist pattern."""
    if not TICKER_PATTERN.fullmatch(ticker) or ".." in ticker:
        raise DataValidationError(
            f"Invalid ticker '{ticker}'. Expected 1-12 uppercase characters matching [A-Z0-9.-^=]."
        )
    return ticker


def validate_cache_dir(cache_dir: Path) -> Path:
    """Reject empty cache paths, directory traversal ('..'), and non-directory files."""
    raw = str(cache_dir).strip()
    if not raw or raw == ".":
        raise DataValidationError("Cache directory path must not be empty.")
    if ".." in cache_dir.parts:
        raise DataValidationError(
            f"Unsafe cache directory '{cache_dir}': directory traversal ('..') is forbidden."
        )
    if cache_dir.exists() and not cache_dir.is_dir():
        raise DataValidationError(
            f"Cache directory '{cache_dir}' points to an existing non-directory file."
        )
    return cache_dir


def align_macro_forward_only(
    trading_dates: Sequence[date],
    macro_series: MacroSeries,
) -> tuple[float | None, ...]:
    """Align macro observations to ascending trading dates using forward-fill only."""
    if not trading_dates:
        return ()

    prev_target: date | None = None
    for target in trading_dates:
        if prev_target is not None and target <= prev_target:
            raise DataValidationError(
                "Target trading dates for alignment must be strictly ascending."
            )
        prev_target = target

    aligned: list[float | None] = []
    macro_records = macro_series.records
    idx = 0
    latest_value: float | None = None
    for target_date in trading_dates:
        while idx < len(macro_records) and macro_records[idx].trading_date <= target_date:
            latest_value = macro_records[idx].close
            idx += 1
        aligned.append(latest_value)
    return tuple(aligned)


def load_close_csv(
    csv_path: Path,
    ticker: str,
    *,
    min_rows: int = MIN_TRADING_DAYS,
) -> PriceSeries:
    """Load and validate an ascending daily Date/Close CSV for one ticker."""
    validated_ticker = validate_ticker(ticker)
    if not csv_path.exists() or not csv_path.is_file():
        raise DataFetchError(f"Input CSV file not found: {csv_path}")

    try:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if (
                reader.fieldnames is None
                or "Date" not in reader.fieldnames
                or ("Close" not in reader.fieldnames)
            ):
                raise DataValidationError("Input CSV must contain 'Date' and 'Close' columns.")

            records: list[PriceRecord] = []
            previous_date: date | None = None
            for row_num, row in enumerate(reader, start=2):
                raw_date = (row.get("Date") or "").strip()
                raw_close = (row.get("Close") or "").strip()
                if not _ISO_DATE_PATTERN.fullmatch(raw_date):
                    raise DataValidationError(
                        f"Invalid trading date '{raw_date}' at CSV row {row_num}; "
                        "expected YYYY-MM-DD."
                    )
                try:
                    trading_date = date.fromisoformat(raw_date)
                except ValueError as exc:
                    raise DataValidationError(
                        f"Invalid calendar date '{raw_date}' at CSV row {row_num}."
                    ) from exc

                try:
                    close_value = float(raw_close)
                except ValueError as exc:
                    raise DataValidationError(
                        f"Invalid Close value '{raw_close}' at CSV row {row_num}."
                    ) from exc

                if not math.isfinite(close_value) or close_value <= 0.0:
                    raise DataValidationError(
                        f"Close price must be a finite positive number at CSV row {row_num}."
                    )

                if previous_date is not None and trading_date <= previous_date:
                    raise DataValidationError(
                        "Trading dates must be strictly ascending and unique "
                        f"(conflict at row {row_num}: {raw_date})."
                    )
                previous_date = trading_date
                records.append(PriceRecord(trading_date=trading_date, close=close_value))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise DataFetchError(f"Unable to read input CSV '{csv_path}': {exc}") from exc

    if len(records) < min_rows:
        raise InsufficientHistoryError(
            f"Insufficient trading history for {validated_ticker}: "
            f"found {len(records)} row(s), require at least {min_rows}."
        )

    return PriceSeries(ticker=validated_ticker, records=tuple(records))
