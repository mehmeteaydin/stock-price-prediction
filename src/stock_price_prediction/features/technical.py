"""Technical indicator feature builders (populated in Spec 0003)."""

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.types import PriceSeries

FEATURE_GROUP: str = "technical"


def extract_latest_close(series: PriceSeries) -> float:
    """Return the most recent closing price from a validated price series."""
    if not series.records:
        raise DataValidationError("Cannot extract latest close from an empty series.")
    return series.records[-1].close
