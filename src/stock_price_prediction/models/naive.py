"""Naive persistence baseline models (next close equals latest close)."""

import math
from collections.abc import Sequence

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.models.base import (
    validate_feature_matrix,
    validate_feature_row,
    validate_targets,
)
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


class NaiveSupervisedModel:
    """Supervised-interface wrapper for NaiveBaseline using aligned Close[t]."""

    MODEL_NAME: str = NaiveBaseline.MODEL_NAME

    def __init__(self) -> None:
        self._feature_width: int | None = None

    @property
    def model_name(self) -> str:
        """Canonical model identifier shared with NaiveBaseline."""
        return self.MODEL_NAME

    def fit(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
    ) -> "NaiveSupervisedModel":
        """Validate training dimensions while keeping prediction persistence-based."""
        matrix = validate_feature_matrix(features, model_name=self.MODEL_NAME)
        validate_targets(targets, expected_rows=matrix.shape[0], model_name=self.MODEL_NAME)
        self._feature_width = int(matrix.shape[1])
        return self

    def predict(
        self,
        features: Sequence[Sequence[float]],
        *,
        reference_closes: Sequence[float] | None = None,
    ) -> tuple[float, ...]:
        """Return the aligned reference Close[t] values as next-day predictions."""
        if self._feature_width is None:
            raise DataValidationError(f"{self.MODEL_NAME} must be fit before calling predict.")
        matrix = validate_feature_matrix(
            features, expected_width=self._feature_width, model_name=self.MODEL_NAME
        )
        if reference_closes is None or len(reference_closes) != matrix.shape[0]:
            raise DataValidationError(
                f"{self.MODEL_NAME} requires reference_closes aligned with feature rows."
            )
        values: list[float] = []
        for idx, close in enumerate(reference_closes):
            val = float(close)
            if not math.isfinite(val):
                raise DataValidationError(
                    f"{self.MODEL_NAME} reference close at row {idx} must be finite."
                )
            values.append(val)
        return tuple(values)

    def predict_one(
        self,
        feature_row: Sequence[float],
        *,
        reference_close: float | None = None,
    ) -> float:
        """Return reference_close as the next-day persistence forecast."""
        if self._feature_width is None:
            raise DataValidationError(f"{self.MODEL_NAME} must be fit before calling predict_one.")
        validate_feature_row(
            feature_row, expected_width=self._feature_width, model_name=self.MODEL_NAME
        )
        if reference_close is None:
            raise DataValidationError(
                f"{self.MODEL_NAME} requires reference_close for predict_one."
            )
        val = float(reference_close)
        if not math.isfinite(val):
            raise DataValidationError(f"{self.MODEL_NAME} reference_close must be finite.")
        return val
