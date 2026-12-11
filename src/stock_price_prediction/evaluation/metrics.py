"""Forecast error metrics."""

import math
from collections.abc import Sequence

from stock_price_prediction.errors import DataValidationError


def mae(actuals: Sequence[float], predictions: Sequence[float]) -> float:
    """Compute mean absolute error across equal-length finite sequences."""
    if not actuals or len(actuals) != len(predictions):
        raise DataValidationError("Actuals and predictions must be non-empty and equal in length.")
    total_abs_error = 0.0
    for actual, pred in zip(actuals, predictions, strict=True):
        if not (math.isfinite(actual) and math.isfinite(pred)):
            raise DataValidationError("Metric inputs must be finite numbers.")
        total_abs_error += abs(actual - pred)
    return total_abs_error / len(actuals)
