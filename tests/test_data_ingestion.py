"""Tests for yfinance normalization, zero look-ahead alignment, and fail-fast errors."""

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
import pytest

from stock_price_prediction.data import (
    DEFAULT_MACRO_SYMBOLS,
    YFinanceProvider,
    align_macro_forward_only,
    normalize_ohlcv_frame,
)
from stock_price_prediction.errors import (
    DataFetchError,
    DataValidationError,
    InsufficientHistoryError,
)
from stock_price_prediction.types import MacroSeries, PriceRecord


def _make_ohlcv_frame(
    rows: int = 510,
    *,
    ticker: str = "AAPL",
    multiindex: bool = True,
    tz_aware: bool = True,
) -> pd.DataFrame:
    dates: list[pd.Timestamp] = []
    current = datetime(2024, 1, 2, 16, 0, tzinfo=UTC if tz_aware else None)
    while len(dates) < rows:
        if current.weekday() < 5:
            dates.append(pd.Timestamp(current))
        current += timedelta(days=1)

    idx = pd.DatetimeIndex(dates, name="Date")
    data = {
        "Open": [100.0 + i * 0.1 for i in range(rows)],
        "High": [101.0 + i * 0.1 for i in range(rows)],
        "Low": [99.0 + i * 0.1 for i in range(rows)],
        "Close": [100.5 + i * 0.1 for i in range(rows)],
        "Volume": [1_000_000.0 + i for i in range(rows)],
    }
    frame = pd.DataFrame(data, index=idx)
    if multiindex:
        frame.columns = pd.MultiIndex.from_tuples([(col, ticker) for col in frame.columns])
    return frame


def _make_macro_frame(symbol: str, rows: int = 510) -> pd.DataFrame:
    base = _make_ohlcv_frame(rows=rows, ticker=symbol, multiindex=True)
    return base


class _FakeTicker:
    def __init__(self, statements: dict[str, pd.DataFrame]) -> None:
        self.quarterly_income_stmt = statements.get("quarterly_income_stmt", pd.DataFrame())
        self.quarterly_balance_sheet = statements.get("quarterly_balance_sheet", pd.DataFrame())
        self.quarterly_cashflow = statements.get("quarterly_cashflow", pd.DataFrame())

    @property
    def info(self) -> dict[str, Any]:
        raise AssertionError("ticker.info must never be accessed for historical ingestion")


class _FakeYFClient:
    def __init__(
        self,
        *,
        downloads: dict[str, pd.DataFrame] | None = None,
        statements: dict[str, pd.DataFrame] | None = None,
        failing_symbol: str | None = None,
    ) -> None:
        self.download_calls: list[tuple[str, dict[str, Any]]] = []
        self._downloads = downloads or {}
        self._statements = statements if statements is not None else {}
        self._failing_symbol = failing_symbol

    def download(self, symbol: str, **kwargs: Any) -> pd.DataFrame:
        self.download_calls.append((symbol, kwargs))
        if self._failing_symbol == symbol:
            raise RuntimeError(f"network error for {symbol}")
        return self._downloads.get(symbol, pd.DataFrame())

    def Ticker(self, symbol: str) -> _FakeTicker:  # noqa: N802
        return _FakeTicker(self._statements)


def test_multiindex_ohlcv_normalization_and_validation() -> None:
    """AC-3: Normalize MultiIndex/UTC OHLCV and reject empty, bad, duplicate, or <500 rows."""
    valid_frame = _make_ohlcv_frame(rows=500, ticker="AAPL", multiindex=True, tz_aware=True)
    records = normalize_ohlcv_frame(valid_frame, "AAPL", min_rows=500)
    assert len(records) == 500
    assert records[0].trading_date < records[-1].trading_date
    assert records[-1].close == pytest.approx(100.5 + 499 * 0.1)

    with pytest.raises(DataFetchError):
        normalize_ohlcv_frame(pd.DataFrame(), "AAPL", min_rows=500)

    short_frame = _make_ohlcv_frame(rows=499, ticker="AAPL", multiindex=False)
    with pytest.raises(InsufficientHistoryError):
        normalize_ohlcv_frame(short_frame, "AAPL", min_rows=500)

    non_pos = valid_frame.copy()
    non_pos.iloc[10, 3] = 0.0
    with pytest.raises(DataValidationError):
        normalize_ohlcv_frame(non_pos, "AAPL", min_rows=500)

    dup_idx = valid_frame.copy()
    dup_dates = list(dup_idx.index)
    dup_dates[5] = dup_dates[4]
    dup_idx.index = pd.DatetimeIndex(dup_dates)
    with pytest.raises(DataValidationError):
        normalize_ohlcv_frame(dup_idx, "AAPL", min_rows=500)


def test_quarterly_fundamentals_never_use_ticker_info() -> None:
    """AC-4: Quarterly statements are ingested without reading ticker.info and tolerate partial."""
    downloads: dict[str, pd.DataFrame] = {"AAPL": _make_ohlcv_frame(rows=505, ticker="AAPL")}
    for sym in DEFAULT_MACRO_SYMBOLS:
        downloads[sym] = _make_macro_frame(sym, rows=505)

    income_stmt = pd.DataFrame(
        {
            pd.Timestamp("2025-09-30", tz="UTC"): [100_000.0, 25_000.0],
            pd.Timestamp("2025-12-31", tz="UTC"): [110_000.0, 28_000.0],
        },
        index=["Total Revenue", "Net Income"],
    )
    fake_yf = _FakeYFClient(
        downloads=downloads,
        statements={"quarterly_income_stmt": income_stmt},
    )
    provider = YFinanceProvider(yf_client=fake_yf)

    dataset = provider.fetch_market_dataset("AAPL", today_utc=date(2026, 12, 12))

    assert len(dataset.ohlcv) == 505
    assert len(dataset.quarterly_statements) == 2
    assert dataset.quarterly_statements[0].statement_name == "quarterly_income_stmt"
    assert dataset.quarterly_statements[0].period_end == date(2025, 9, 30)
    assert len(dataset.macro_series) == 6
    for _, kwargs in fake_yf.download_calls:
        assert kwargs["auto_adjust"] is True
        assert kwargs["threads"] is False
        assert kwargs["progress"] is False


def test_macro_alignment_never_backfills() -> None:
    """AC-4: Aligning macro series forward-fills past values and never back-fills from future."""
    trading_dates = (
        date(2025, 1, 2),
        date(2025, 1, 3),
        date(2025, 1, 6),
        date(2025, 1, 7),
    )
    macro_a = MacroSeries(
        symbol="^VIX",
        records=(
            PriceRecord(trading_date=date(2025, 1, 3), close=14.5),
            PriceRecord(trading_date=date(2025, 1, 7), close=16.0),
        ),
    )
    aligned_a = align_macro_forward_only(trading_dates, macro_a)
    assert aligned_a == (None, 14.5, 14.5, 16.0)

    # Perturbing future macro observation (2025-01-07) must not change earlier aligned rows
    macro_b = MacroSeries(
        symbol="^VIX",
        records=(
            PriceRecord(trading_date=date(2025, 1, 3), close=14.5),
            PriceRecord(trading_date=date(2025, 1, 7), close=99.9),
        ),
    )
    aligned_b = align_macro_forward_only(trading_dates, macro_b)
    assert aligned_b[:3] == aligned_a[:3] == (None, 14.5, 14.5)


def test_provider_and_macro_failures_fail_fast() -> None:
    """AC-5: Provider errors, missing macro proxy, or empty fundamentals fail fast."""
    base_downloads: dict[str, pd.DataFrame] = {"AAPL": _make_ohlcv_frame(rows=505, ticker="AAPL")}
    for sym in DEFAULT_MACRO_SYMBOLS:
        base_downloads[sym] = _make_macro_frame(sym, rows=505)
    valid_stmt = {
        "quarterly_income_stmt": pd.DataFrame(
            {pd.Timestamp("2025-12-31", tz="UTC"): [100_000.0]},
            index=["Total Revenue"],
        )
    }

    # Primary download exception
    err_provider = YFinanceProvider(
        yf_client=_FakeYFClient(
            downloads=base_downloads,
            statements=valid_stmt,
            failing_symbol="AAPL",
        )
    )
    with pytest.raises(DataFetchError):
        err_provider.fetch_market_dataset("AAPL", today_utc=date(2026, 12, 12))

    # Empty macro proxy (^VIX)
    missing_macro = dict(base_downloads)
    missing_macro["^VIX"] = pd.DataFrame()
    macro_provider = YFinanceProvider(
        yf_client=_FakeYFClient(downloads=missing_macro, statements=valid_stmt)
    )
    with pytest.raises(DataFetchError):
        macro_provider.fetch_market_dataset("AAPL", today_utc=date(2026, 12, 12))

    # Empty across all three quarterly statements
    empty_stmt_provider = YFinanceProvider(
        yf_client=_FakeYFClient(downloads=base_downloads, statements={})
    )
    with pytest.raises(DataFetchError):
        empty_stmt_provider.fetch_market_dataset("AAPL", today_utc=date(2026, 12, 12))


def test_ingestion_fetches_gold_and_gasoline_macro_proxies() -> None:
    """AC-1: Ingestion includes GC=F (Gold) and RB=F (Gasoline) without reading .info."""
    assert "GC=F" in DEFAULT_MACRO_SYMBOLS
    assert "RB=F" in DEFAULT_MACRO_SYMBOLS
    assert len(DEFAULT_MACRO_SYMBOLS) == 6

    downloads: dict[str, pd.DataFrame] = {"AAPL": _make_ohlcv_frame(rows=505, ticker="AAPL")}
    for sym in DEFAULT_MACRO_SYMBOLS:
        downloads[sym] = _make_macro_frame(sym, rows=505)
    statements = {
        "quarterly_income_stmt": pd.DataFrame(
            {pd.Timestamp("2025-12-31", tz="UTC"): [100_000.0]},
            index=["Total Revenue"],
        )
    }
    fake_yf = _FakeYFClient(downloads=downloads, statements=statements)
    provider = YFinanceProvider(yf_client=fake_yf)

    dataset = provider.fetch_market_dataset("AAPL", today_utc=date(2026, 12, 12))
    symbols = [series.symbol for series in dataset.macro_series]
    assert symbols == list(DEFAULT_MACRO_SYMBOLS)
    by_symbol = {series.symbol: series for series in dataset.macro_series}
    assert len(by_symbol["GC=F"].records) == 505
    assert by_symbol["GC=F"].records[0].close > 0.0
    assert len(by_symbol["RB=F"].records) == 505
