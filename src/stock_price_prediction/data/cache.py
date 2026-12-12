"""Deterministic JSON bundle cache for ingested market datasets."""

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from stock_price_prediction.data.validation import validate_cache_dir, validate_ticker
from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.types import (
    MacroSeries,
    MarketDataset,
    OHLCVRecord,
    PriceRecord,
    QuarterlyStatementSnapshot,
)

_SAFE_FILENAME_CHARS = re.compile(r"[^A-Z0-9._-]")


def cache_bundle_path(cache_dir: Path, ticker: str) -> Path:
    """Return the validated cache file path for one ticker."""
    validated_dir = validate_cache_dir(cache_dir)
    validated_ticker = validate_ticker(ticker)
    safe_stem = _SAFE_FILENAME_CHARS.sub("_", validated_ticker)
    return validated_dir / f"{safe_stem}_bundle.json"


def _dataset_to_payload(dataset: MarketDataset) -> dict[str, Any]:
    return {
        "fetched_utc_date": dataset.fetched_utc_date.isoformat(),
        "macro_series": [
            {
                "records": [
                    {"close": rec.close, "trading_date": rec.trading_date.isoformat()}
                    for rec in macro.records
                ],
                "symbol": macro.symbol,
            }
            for macro in dataset.macro_series
        ],
        "ohlcv": [
            {
                "close": bar.close,
                "high": bar.high,
                "low": bar.low,
                "open": bar.open,
                "trading_date": bar.trading_date.isoformat(),
                "volume": bar.volume,
            }
            for bar in dataset.ohlcv
        ],
        "quarterly_statements": [
            {
                "metrics": [[name, val] for name, val in snap.metrics],
                "period_end": snap.period_end.isoformat(),
                "statement_name": snap.statement_name,
            }
            for snap in dataset.quarterly_statements
        ],
        "ticker": dataset.ticker,
    }


def _payload_to_dataset(payload: Any) -> MarketDataset:
    if not isinstance(payload, dict):
        raise DataValidationError("Corrupted cache bundle: expected JSON object.")
    try:
        ticker = validate_ticker(str(payload["ticker"]))
        fetched_utc_date = date.fromisoformat(str(payload["fetched_utc_date"]))
        ohlcv = tuple(
            OHLCVRecord(
                trading_date=date.fromisoformat(str(item["trading_date"])),
                open=float(item["open"]),
                high=float(item["high"]),
                low=float(item["low"]),
                close=float(item["close"]),
                volume=float(item["volume"]),
            )
            for item in payload["ohlcv"]
        )
        quarterly_statements = tuple(
            QuarterlyStatementSnapshot(
                statement_name=str(item["statement_name"]),
                period_end=date.fromisoformat(str(item["period_end"])),
                metrics=tuple((str(pair[0]), float(pair[1])) for pair in item["metrics"]),
            )
            for item in payload["quarterly_statements"]
        )
        macro_series = tuple(
            MacroSeries(
                symbol=validate_ticker(str(macro["symbol"])),
                records=tuple(
                    PriceRecord(
                        trading_date=date.fromisoformat(str(rec["trading_date"])),
                        close=float(rec["close"]),
                    )
                    for rec in macro["records"]
                ),
            )
            for macro in payload["macro_series"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise DataValidationError(f"Corrupted cache bundle schema: {exc}") from exc

    return MarketDataset(
        ticker=ticker,
        ohlcv=ohlcv,
        quarterly_statements=quarterly_statements,
        macro_series=macro_series,
        fetched_utc_date=fetched_utc_date,
    )


def load_cached_dataset(
    cache_dir: Path,
    ticker: str,
    *,
    expected_utc_date: date,
) -> MarketDataset | None:
    """Load a cached MarketDataset if present and fresh for expected_utc_date."""
    bundle_path = cache_bundle_path(cache_dir, ticker)
    if not bundle_path.exists():
        return None
    if not bundle_path.is_file():
        raise DataValidationError(f"Cache bundle path is not a file: {bundle_path}")

    try:
        raw_text = bundle_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataValidationError(f"Unable to parse cache bundle '{bundle_path}': {exc}") from exc

    dataset = _payload_to_dataset(payload)
    if dataset.fetched_utc_date != expected_utc_date:
        return None
    return dataset


def save_cached_dataset(cache_dir: Path, dataset: MarketDataset) -> Path:
    """Persist a validated MarketDataset deterministically inside cache_dir."""
    bundle_path = cache_bundle_path(cache_dir, dataset.ticker)
    try:
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(_dataset_to_payload(dataset), indent=2, sort_keys=True) + "\n"
        bundle_path.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise DataValidationError(f"Failed to write cache bundle '{bundle_path}': {exc}") from exc
    return bundle_path
