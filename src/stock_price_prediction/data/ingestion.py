"""High-level market dataset ingestion orchestrating validation, cache, and provider."""

from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

from stock_price_prediction.data.cache import load_cached_dataset, save_cached_dataset
from stock_price_prediction.data.provider import MarketDataProvider, YFinanceProvider
from stock_price_prediction.data.validation import (
    DEFAULT_MACRO_SYMBOLS,
    MIN_YFINANCE_TRADING_DAYS,
    validate_cache_dir,
    validate_ticker,
)
from stock_price_prediction.types import MarketDataset


def ingest_market_dataset(
    ticker: str,
    *,
    provider: MarketDataProvider | None = None,
    cache_dir: Path | None = None,
    refresh_cache: bool = False,
    today_utc: date | None = None,
    min_trading_days: int = MIN_YFINANCE_TRADING_DAYS,
    required_macro_symbols: Sequence[str] = DEFAULT_MACRO_SYMBOLS,
) -> MarketDataset:
    """Ingest a 3-year market dataset for one ticker with optional UTC-dated caching."""
    validated_ticker = validate_ticker(ticker)
    validated_cache = validate_cache_dir(cache_dir) if cache_dir is not None else None
    ref_date = today_utc if today_utc is not None else datetime.now(UTC).date()
    required_macros = set(required_macro_symbols)

    if validated_cache is not None and not refresh_cache:
        cached = load_cached_dataset(
            validated_cache,
            validated_ticker,
            expected_utc_date=ref_date,
        )
        if cached is not None:
            cached_macros = {series.symbol for series in cached.macro_series}
            if required_macros.issubset(cached_macros):
                return cached

    active_provider = provider if provider is not None else YFinanceProvider()
    dataset = active_provider.fetch_market_dataset(
        validated_ticker,
        today_utc=ref_date,
        min_trading_days=min_trading_days,
    )
    if validated_cache is not None:
        save_cached_dataset(validated_cache, dataset)
    return dataset
