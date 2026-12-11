"""Shared immutable data transfer objects."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True, slots=True)
class PriceRecord:
    """Single validated daily closing-price observation."""

    trading_date: date
    close: float


@dataclass(frozen=True, slots=True)
class PriceSeries:
    """Ordered daily closing-price series for one validated ticker."""

    ticker: str
    records: tuple[PriceRecord, ...]


@dataclass(frozen=True, slots=True)
class ForecastResult:
    """Next-trading-day closing price forecast produced by a model."""

    ticker: str
    last_trading_date: date
    last_close: float
    predicted_close: float
    model_name: str
