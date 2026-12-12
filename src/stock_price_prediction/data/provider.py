"""Market data provider protocol, yfinance adapter, and frame normalizers."""

import math
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol

import pandas as pd
import yfinance as yf

from stock_price_prediction.data.validation import (
    DEFAULT_MACRO_SYMBOLS,
    MIN_YFINANCE_TRADING_DAYS,
    validate_ticker,
)
from stock_price_prediction.errors import (
    DataFetchError,
    DataValidationError,
    InsufficientHistoryError,
)
from stock_price_prediction.types import (
    MacroSeries,
    MarketDataset,
    OHLCVRecord,
    PriceRecord,
    QuarterlyStatementSnapshot,
)

REQUIRED_OHLCV_COLUMNS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")
QUARTERLY_STATEMENT_NAMES: tuple[str, ...] = (
    "quarterly_income_stmt",
    "quarterly_balance_sheet",
    "quarterly_cashflow",
)


class MarketDataProvider(Protocol):
    """Protocol for fetching 3-year daily market, fundamental, and macro datasets."""

    def fetch_market_dataset(
        self,
        ticker: str,
        *,
        today_utc: date | None = None,
        min_trading_days: int = MIN_YFINANCE_TRADING_DAYS,
    ) -> MarketDataset:
        """Fetch and normalize a complete MarketDataset for one validated ticker."""
        ...


def _flatten_columns(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Normalize single-level or MultiIndex yfinance columns into flat string names."""
    result = frame.copy()
    if isinstance(result.columns, pd.MultiIndex):
        level0 = [str(v).strip() for v in result.columns.get_level_values(0)]
        level1 = [str(v).strip() for v in result.columns.get_level_values(1)]
        if "Close" in level0:
            if symbol in result.columns.get_level_values(1):
                result = result.xs(symbol, axis=1, level=1)
            else:
                result = result.droplevel(1, axis=1)
        elif "Close" in level1:
            if symbol in result.columns.get_level_values(0):
                result = result.xs(symbol, axis=1, level=0)
            else:
                result = result.droplevel(0, axis=1)
        else:
            result.columns = pd.Index([str(col[0]).strip() for col in result.columns])
    result.columns = pd.Index([str(col).strip() for col in result.columns])
    return result


def _normalize_utc_dates(index: pd.Index) -> list[date]:
    """Convert a DataFrame index to strictly ascending unique UTC calendar dates."""
    try:
        parsed = pd.to_datetime(index, utc=True, errors="raise")
    except Exception as exc:
        raise DataValidationError(f"Invalid trading date index in market data: {exc}") from exc

    dates: list[date] = []
    previous_date: date | None = None
    for idx_pos, ts in enumerate(parsed):
        if pd.isna(ts):
            raise DataValidationError(f"Missing trading date at row {idx_pos}.")
        trading_date = ts.date()
        if previous_date is not None and trading_date <= previous_date:
            raise DataValidationError(
                "Market data dates must be strictly ascending and unique "
                f"(conflict at {trading_date.isoformat()})."
            )
        previous_date = trading_date
        dates.append(trading_date)
    return dates


def _require_finite_float(raw_value: Any, field: str, row_date: date, *, positive: bool) -> float:
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(
            f"Invalid numeric value for '{field}' on {row_date.isoformat()}."
        ) from exc
    if not math.isfinite(value) or (positive and value <= 0.0) or (not positive and value < 0.0):
        constraint = "positive" if positive else "non-negative"
        raise DataValidationError(
            f"Field '{field}' must be finite and {constraint} on {row_date.isoformat()}."
        )
    return value


def normalize_ohlcv_frame(
    frame: pd.DataFrame | None,
    ticker: str,
    *,
    min_rows: int = MIN_YFINANCE_TRADING_DAYS,
) -> tuple[OHLCVRecord, ...]:
    """Normalize and validate an adjusted OHLCV DataFrame for one ticker."""
    validated_ticker = validate_ticker(ticker)
    if frame is None or frame.empty:
        raise DataFetchError(f"No OHLCV market data returned for '{validated_ticker}'.")

    normalized = _flatten_columns(frame, validated_ticker)
    missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in normalized.columns]
    if missing:
        raise DataValidationError(
            f"Missing required OHLCV columns for '{validated_ticker}': {', '.join(missing)}."
        )

    dates = _normalize_utc_dates(normalized.index)
    if len(dates) < min_rows:
        raise InsufficientHistoryError(
            f"Insufficient trading history for {validated_ticker}: "
            f"found {len(dates)} row(s), require at least {min_rows}."
        )

    records: list[OHLCVRecord] = []
    for row_pos, trading_date in enumerate(dates):
        row = normalized.iloc[row_pos]
        records.append(
            OHLCVRecord(
                trading_date=trading_date,
                open=_require_finite_float(row["Open"], "Open", trading_date, positive=True),
                high=_require_finite_float(row["High"], "High", trading_date, positive=True),
                low=_require_finite_float(row["Low"], "Low", trading_date, positive=True),
                close=_require_finite_float(row["Close"], "Close", trading_date, positive=True),
                volume=_require_finite_float(row["Volume"], "Volume", trading_date, positive=False),
            )
        )
    return tuple(records)


def normalize_macro_frame(frame: pd.DataFrame | None, symbol: str) -> MacroSeries:
    """Normalize and validate a daily macroeconomic proxy DataFrame."""
    validated_symbol = validate_ticker(symbol)
    if frame is None or frame.empty:
        raise DataFetchError(f"No data returned for macroeconomic proxy '{validated_symbol}'.")

    normalized = _flatten_columns(frame, validated_symbol)
    if "Close" not in normalized.columns:
        raise DataValidationError(
            f"Macroeconomic proxy '{validated_symbol}' response is missing 'Close' column."
        )

    dates = _normalize_utc_dates(normalized.index)
    records: list[PriceRecord] = []
    for row_pos, trading_date in enumerate(dates):
        raw_close = normalized.iloc[row_pos]["Close"]
        try:
            close_val = float(raw_close)
        except (TypeError, ValueError) as exc:
            raise DataValidationError(
                f"Invalid close value for macro proxy '{validated_symbol}' "
                f"on {trading_date.isoformat()}."
            ) from exc
        if not math.isfinite(close_val):
            raise DataValidationError(
                f"Non-finite close value for macro proxy '{validated_symbol}' "
                f"on {trading_date.isoformat()}."
            )
        records.append(PriceRecord(trading_date=trading_date, close=close_val))
    return MacroSeries(symbol=validated_symbol, records=tuple(records))


def normalize_quarterly_statements(
    statements: Mapping[str, pd.DataFrame | None],
) -> tuple[QuarterlyStatementSnapshot, ...]:
    """Normalize dated quarterly financial statement DataFrames without snapshot leakage."""
    snapshots: list[QuarterlyStatementSnapshot] = []
    for statement_name in QUARTERLY_STATEMENT_NAMES:
        df = statements.get(statement_name)
        if df is None or df.empty:
            continue

        for col in df.columns:
            try:
                period_ts = pd.to_datetime(col, utc=True, errors="raise")
            except Exception as exc:
                raise DataValidationError(
                    f"Invalid quarter period column '{col}' in {statement_name}."
                ) from exc
            if pd.isna(period_ts):
                raise DataValidationError(f"Missing quarter period date in {statement_name}.")
            period_end = period_ts.date()

            metric_pairs: list[tuple[str, float]] = []
            series = df[col]
            for metric_name, raw_val in series.items():
                if pd.isna(raw_val):
                    continue
                try:
                    num_val = float(raw_val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(num_val):
                    metric_pairs.append((str(metric_name), num_val))

            if metric_pairs:
                metric_pairs.sort(key=lambda pair: pair[0])
                snapshots.append(
                    QuarterlyStatementSnapshot(
                        statement_name=statement_name,
                        period_end=period_end,
                        metrics=tuple(metric_pairs),
                    )
                )

    if not snapshots:
        raise DataFetchError("No valid dated quarterly financial statements returned by provider.")

    snapshots.sort(key=lambda snap: (snap.period_end, snap.statement_name))
    return tuple(snapshots)


class YFinanceProvider:
    """Default MarketDataProvider backed by public yfinance endpoints."""

    def __init__(self, yf_client: Any = yf) -> None:
        self._yf = yf_client

    def fetch_market_dataset(
        self,
        ticker: str,
        *,
        today_utc: date | None = None,
        min_trading_days: int = MIN_YFINANCE_TRADING_DAYS,
    ) -> MarketDataset:
        """Fetch 3-year adjusted OHLCV, quarterly statements, and macro proxies."""
        validated_ticker = validate_ticker(ticker)
        ref_date = today_utc if today_utc is not None else datetime.now(UTC).date()
        start_str = (ref_date - timedelta(days=3 * 366)).isoformat()
        end_str = (ref_date + timedelta(days=1)).isoformat()

        ohlcv_raw = self._download_daily(validated_ticker, start_str, end_str)
        ohlcv = normalize_ohlcv_frame(ohlcv_raw, validated_ticker, min_rows=min_trading_days)

        try:
            yf_ticker = self._yf.Ticker(validated_ticker)
            raw_statements: dict[str, pd.DataFrame | None] = {
                name: getattr(yf_ticker, name, None) for name in QUARTERLY_STATEMENT_NAMES
            }
        except Exception as exc:
            raise DataFetchError(
                f"Failed to fetch quarterly statements for '{validated_ticker}': {exc}"
            ) from exc
        quarterly_statements = normalize_quarterly_statements(raw_statements)

        macro_list: list[MacroSeries] = []
        for macro_symbol in DEFAULT_MACRO_SYMBOLS:
            macro_raw = self._download_daily(macro_symbol, start_str, end_str)
            macro_list.append(normalize_macro_frame(macro_raw, macro_symbol))

        return MarketDataset(
            ticker=validated_ticker,
            ohlcv=ohlcv,
            quarterly_statements=quarterly_statements,
            macro_series=tuple(macro_list),
            fetched_utc_date=ref_date,
        )

    def _download_daily(self, symbol: str, start_str: str, end_str: str) -> pd.DataFrame:
        try:
            frame: pd.DataFrame = self._yf.download(
                symbol,
                start=start_str,
                end=end_str,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
        except Exception as exc:
            raise DataFetchError(f"Failed to download daily series for '{symbol}': {exc}") from exc
        return frame
