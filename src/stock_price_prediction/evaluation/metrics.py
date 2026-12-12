"""Forecast error and directional accuracy metrics."""

import math
from collections.abc import Sequence

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.types import EvaluationMetrics


def _validate_pair_sequences(
    actuals: Sequence[float],
    predictions: Sequence[float],
) -> tuple[list[float], list[float]]:
    if not actuals or len(actuals) != len(predictions):
        raise DataValidationError("Actuals and predictions must be non-empty and equal in length.")
    actual_values: list[float] = []
    pred_values: list[float] = []
    for actual, pred in zip(actuals, predictions, strict=True):
        a = float(actual)
        p = float(pred)
        if not (math.isfinite(a) and math.isfinite(p)):
            raise DataValidationError("Metric inputs must be finite numbers.")
        actual_values.append(a)
        pred_values.append(p)
    return actual_values, pred_values


def _sign(value: float) -> int:
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def mae(actuals: Sequence[float], predictions: Sequence[float]) -> float:
    """Compute mean absolute error across equal-length finite sequences."""
    actual_values, pred_values = _validate_pair_sequences(actuals, predictions)
    total_abs_error = sum(abs(a - p) for a, p in zip(actual_values, pred_values, strict=True))
    return total_abs_error / len(actual_values)


def rmse(actuals: Sequence[float], predictions: Sequence[float]) -> float:
    """Compute root mean squared error across equal-length finite sequences."""
    actual_values, pred_values = _validate_pair_sequences(actuals, predictions)
    total_sq_error = sum((a - p) ** 2 for a, p in zip(actual_values, pred_values, strict=True))
    return math.sqrt(total_sq_error / len(actual_values))


def mape(actuals: Sequence[float], predictions: Sequence[float]) -> float:
    """Compute mean absolute percentage error (%) skipping zero actual closes."""
    actual_values, pred_values = _validate_pair_sequences(actuals, predictions)
    pct_errors = [
        abs(a - p) / abs(a) * 100.0
        for a, p in zip(actual_values, pred_values, strict=True)
        if a != 0.0
    ]
    if not pct_errors:
        raise DataValidationError("Cannot compute MAPE when all actual values are zero.")
    return sum(pct_errors) / len(pct_errors)


def directional_accuracy(
    actuals: Sequence[float],
    predictions: Sequence[float],
    reference_closes: Sequence[float],
) -> float:
    """Compute fraction of matches where sign(pred - ref) == sign(actual - ref)."""
    actual_values, pred_values = _validate_pair_sequences(actuals, predictions)
    if len(reference_closes) != len(actual_values):
        raise DataValidationError("reference_closes must match actuals and predictions in length.")
    correct = 0
    for actual, pred, ref_raw in zip(actual_values, pred_values, reference_closes, strict=True):
        ref = float(ref_raw)
        if not math.isfinite(ref):
            raise DataValidationError("reference_closes inputs must be finite numbers.")
        if _sign(actual - ref) == _sign(pred - ref):
            correct += 1
    return correct / len(actual_values)


def compute_metrics(
    actuals: Sequence[float],
    predictions: Sequence[float],
    reference_closes: Sequence[float],
) -> EvaluationMetrics:
    """Compute MAE, RMSE, MAPE, and directional accuracy as one summary record."""
    return EvaluationMetrics(
        mae=mae(actuals, predictions),
        rmse=rmse(actuals, predictions),
        mape=mape(actuals, predictions),
        directional_accuracy=directional_accuracy(actuals, predictions, reference_closes),
    )
