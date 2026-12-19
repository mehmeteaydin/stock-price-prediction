"""Tests for deterministic JSON market-bundle caching and traversal safety."""

from datetime import date, timedelta
from pathlib import Path

import pytest

from stock_price_prediction.data import (
    DEFAULT_MACRO_SYMBOLS,
    cache_bundle_path,
    ingest_market_dataset,
    save_cached_dataset,
    validate_cache_dir,
)
from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.types import (
    MacroSeries,
    MarketDataset,
    OHLCVRecord,
    PriceRecord,
    QuarterlyStatementSnapshot,
)


def _sample_dataset(ticker: str = "AAPL", fetched_date: date = date(2026, 12, 12)) -> MarketDataset:
    start = date(2024, 1, 2)
    ohlcv = tuple(
        OHLCVRecord(
            trading_date=start + timedelta(days=i),
            open=150.0 + i,
            high=151.0 + i,
            low=149.0 + i,
            close=150.5 + i,
            volume=1_000_000.0,
        )
        for i in range(5)
    )
    macros = tuple(
        MacroSeries(
            symbol=sym,
            records=tuple(
                PriceRecord(trading_date=start + timedelta(days=i), close=20.0 + i)
                for i in range(5)
            ),
        )
        for sym in DEFAULT_MACRO_SYMBOLS
    )
    statements = (
        QuarterlyStatementSnapshot(
            statement_name="quarterly_income_stmt",
            period_end=date(2026, 9, 30),
            metrics=(("Net Income", 25000.0), ("Total Revenue", 100000.0)),
        ),
    )
    return MarketDataset(
        ticker=ticker,
        ohlcv=ohlcv,
        quarterly_statements=statements,
        macro_series=macros,
        fetched_utc_date=fetched_date,
    )


class _CountingProvider:
    def __init__(self) -> None:
        self.calls: int = 0

    def fetch_market_dataset(
        self,
        ticker: str,
        *,
        today_utc: date | None = None,
        min_trading_days: int = 500,
    ) -> MarketDataset:
        self.calls += 1
        ref_date = today_utc if today_utc is not None else date(2026, 12, 12)
        return _sample_dataset(ticker=ticker, fetched_date=ref_date)


def test_cache_miss_hit_and_refresh(tmp_path: Path) -> None:
    """AC-6: Cache miss writes bundle, cache hit skips provider, refresh/stale re-fetches."""
    cache_dir = tmp_path / "cache"
    provider = _CountingProvider()
    day_one = date(2026, 12, 12)

    first = ingest_market_dataset(
        "AAPL",
        provider=provider,
        cache_dir=cache_dir,
        today_utc=day_one,
        min_trading_days=5,
    )
    assert provider.calls == 1
    bundle_file = cache_bundle_path(cache_dir, "AAPL")
    assert bundle_file.is_file()

    second = ingest_market_dataset(
        "AAPL",
        provider=provider,
        cache_dir=cache_dir,
        today_utc=day_one,
        min_trading_days=5,
    )
    assert provider.calls == 1
    assert second == first

    refreshed = ingest_market_dataset(
        "AAPL",
        provider=provider,
        cache_dir=cache_dir,
        refresh_cache=True,
        today_utc=day_one,
        min_trading_days=5,
    )
    assert provider.calls == 2
    assert refreshed == first

    day_two = date(2026, 12, 13)
    stale_reload = ingest_market_dataset(
        "AAPL",
        provider=provider,
        cache_dir=cache_dir,
        today_utc=day_two,
        min_trading_days=5,
    )
    assert provider.calls == 3
    assert stale_reload.fetched_utc_date == day_two


def test_cache_dir_traversal_rejected(tmp_path: Path) -> None:
    """AC-7: Directory traversal ('..'), empty paths, and non-directory targets fail pre-write."""
    unsafe_dir = tmp_path / "nested" / ".." / "escape_cache"
    provider = _CountingProvider()

    with pytest.raises(DataValidationError):
        ingest_market_dataset("AAPL", provider=provider, cache_dir=unsafe_dir)
    assert provider.calls == 0
    assert not (tmp_path / "escape_cache").exists()

    with pytest.raises(DataValidationError):
        validate_cache_dir(Path(""))

    existing_file = tmp_path / "not_a_dir.txt"
    existing_file.write_text("x", encoding="utf-8")
    with pytest.raises(DataValidationError):
        validate_cache_dir(existing_file)


def test_legacy_four_macro_cache_triggers_refetch_for_gold_and_gasoline(tmp_path: Path) -> None:
    """AC-4: Cached bundles missing GC=F/RB=F trigger a cache miss and refresh with 6 proxies."""
    cache_dir = tmp_path / "cache"
    day_one = date(2026, 12, 12)
    full_dataset = _sample_dataset(ticker="AAPL", fetched_date=day_one)
    legacy_macros = tuple(
        macro for macro in full_dataset.macro_series if macro.symbol not in {"GC=F", "RB=F"}
    )
    assert len(legacy_macros) == 4
    legacy_dataset = MarketDataset(
        ticker=full_dataset.ticker,
        ohlcv=full_dataset.ohlcv,
        quarterly_statements=full_dataset.quarterly_statements,
        macro_series=legacy_macros,
        fetched_utc_date=day_one,
    )
    save_cached_dataset(cache_dir, legacy_dataset)

    provider = _CountingProvider()
    reloaded = ingest_market_dataset(
        "AAPL",
        provider=provider,
        cache_dir=cache_dir,
        today_utc=day_one,
        min_trading_days=5,
    )
    assert provider.calls == 1
    assert {series.symbol for series in reloaded.macro_series} == set(DEFAULT_MACRO_SYMBOLS)

    cached_hit = ingest_market_dataset(
        "AAPL",
        provider=provider,
        cache_dir=cache_dir,
        today_utc=day_one,
        min_trading_days=5,
    )
    assert provider.calls == 1
    assert cached_hit == reloaded
