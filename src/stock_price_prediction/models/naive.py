"""Naive persistence baseline model (next close equals latest close)."""

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.types import PriceSeries


class NaiveBaseline:
    """Benchmark predictor returning the last observed closing price."""

    MODEL_NAME: str = "NaiveBaseline"

    def __init__(self) -> None:
        self._last_close: float | None = None

    def fit(self, series: PriceSeries) -> "NaiveBaseline":
        """Record the latest observed closing price from a validated series."""
        if not series.records:
            raise DataValidationError("Cannot fit NaiveBaseline on an empty price series.")
        self._last_close = series.records[-1].close
        return self

    def predict_next_close(self) -> float:
        """Return the fitted persistence forecast."""
        if self._last_close is None:
            raise DataValidationError(
                "NaiveBaseline must be fit before calling predict_next_close."
            )
        return self._last_close
