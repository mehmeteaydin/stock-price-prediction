"""Shared protocol and validation helpers for supervised forecasting models."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from stock_price_prediction.errors import DataValidationError

FloatArray = NDArray[np.float64]


class SupervisedForecastModel(Protocol):
    """Common interface implemented by all supervised next-day close models."""

    @property
    def model_name(self) -> str:
        """Canonical human-readable model identifier."""
        ...

    def fit(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
    ) -> "SupervisedForecastModel":
        """Fit model parameters strictly on the provided training window."""
        ...

    def predict(
        self,
        features: Sequence[Sequence[float]],
        *,
        reference_closes: Sequence[float] | None = None,
    ) -> tuple[float, ...]:
        """Predict next-day closes for a matrix of feature rows."""
        ...

    def predict_one(
        self,
        feature_row: Sequence[float],
        *,
        reference_close: float | None = None,
    ) -> float:
        """Predict the next-day close for a single inference feature row."""
        ...


def validate_feature_matrix(
    features: Sequence[Sequence[float]],
    *,
    model_name: str,
    expected_width: int | None = None,
) -> FloatArray:
    """Validate a 2D feature matrix and return a float64 NumPy array (NaNs preserved)."""
    if not features:
        raise DataValidationError(f"{model_name} received an empty feature matrix.")
    first_width = len(features[0])
    if first_width == 0:
        raise DataValidationError(f"{model_name} requires at least one feature column.")
    for idx, row in enumerate(features):
        if len(row) != first_width:
            raise DataValidationError(
                f"{model_name} expected {first_width} features at row {idx}, got {len(row)}."
            )
    if expected_width is not None and first_width != expected_width:
        raise DataValidationError(
            f"{model_name} was fit on {expected_width} features, got {first_width}."
        )
    try:
        arr = np.asarray(features, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{model_name} features must be numeric: {exc}") from exc
    if np.isinf(arr).any():
        raise DataValidationError(f"{model_name} features cannot contain +/-inf values.")
    return arr


def validate_targets(
    targets: Sequence[float],
    *,
    expected_rows: int,
    model_name: str,
) -> FloatArray:
    """Validate 1D finite regression targets matching the feature row count."""
    if len(targets) != expected_rows:
        raise DataValidationError(
            f"{model_name} received {expected_rows} feature rows but {len(targets)} targets."
        )
    try:
        arr = np.asarray(targets, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{model_name} targets must be numeric: {exc}") from exc
    if not np.isfinite(arr).all():
        raise DataValidationError(f"{model_name} targets must be finite.")
    return arr


def validate_feature_row(
    feature_row: Sequence[float],
    *,
    expected_width: int,
    model_name: str,
) -> FloatArray:
    """Validate a single 1D feature row and return shape (1, width) float64 array."""
    if len(feature_row) != expected_width:
        raise DataValidationError(
            f"{model_name} was fit on {expected_width} features, got {len(feature_row)}."
        )
    try:
        arr = np.asarray(feature_row, dtype=np.float64).reshape(1, expected_width)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{model_name} feature row must be numeric: {exc}") from exc
    if np.isinf(arr).any():
        raise DataValidationError(f"{model_name} feature row cannot contain +/-inf values.")
    return arr


def validate_predictions(predictions: FloatArray, *, model_name: str) -> tuple[float, ...]:
    """Ensure model predictions are finite and return a tuple of Python floats."""
    if not np.isfinite(predictions).all():
        raise DataValidationError(f"{model_name} produced non-finite predictions.")
    return tuple(float(value) for value in predictions)
