"""Histogram-based gradient boosting forecasting model."""

from collections.abc import Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.models.base import (
    validate_feature_matrix,
    validate_feature_row,
    validate_predictions,
    validate_targets,
)


class HistGradientBoostingForecastModel:
    """Deterministic HistGradientBoostingRegressor wrapper supporting native NaNs."""

    MODEL_NAME: str = "HistGradientBoostingRegressor"

    def __init__(self, *, random_state: int = 42, max_iter: int = 100) -> None:
        if random_state < 0:
            raise DataValidationError(
                f"{self.MODEL_NAME} random_state must be non-negative, got {random_state}."
            )
        if max_iter < 1:
            raise DataValidationError(f"{self.MODEL_NAME} max_iter must be >= 1, got {max_iter}.")
        self._random_state = int(random_state)
        self._max_iter = int(max_iter)
        self._estimator: HistGradientBoostingRegressor | None = None
        self._feature_width: int | None = None

    @property
    def model_name(self) -> str:
        """Canonical model identifier."""
        return self.MODEL_NAME

    def _require_fitted(self) -> HistGradientBoostingRegressor:
        if self._estimator is None or self._feature_width is None:
            raise DataValidationError(f"{self.MODEL_NAME} must be fit before calling predict.")
        return self._estimator

    def fit(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
    ) -> "HistGradientBoostingForecastModel":
        """Fit HistGradientBoostingRegressor deterministically on the training window."""
        x_train = validate_feature_matrix(features, model_name=self.MODEL_NAME)
        y_train = validate_targets(
            targets, expected_rows=x_train.shape[0], model_name=self.MODEL_NAME
        )
        estimator = HistGradientBoostingRegressor(
            random_state=self._random_state,
            max_iter=self._max_iter,
            early_stopping=False,
        )
        estimator.fit(x_train, y_train)
        self._estimator = estimator
        self._feature_width = int(x_train.shape[1])
        return self

    def predict(
        self,
        features: Sequence[Sequence[float]],
        *,
        reference_closes: Sequence[float] | None = None,
    ) -> tuple[float, ...]:
        """Predict next-day closes for a feature matrix (handling native NaNs)."""
        _ = reference_closes
        estimator = self._require_fitted()
        assert self._feature_width is not None
        x_eval = validate_feature_matrix(
            features, expected_width=self._feature_width, model_name=self.MODEL_NAME
        )
        preds = np.asarray(estimator.predict(x_eval), dtype=np.float64)
        return validate_predictions(preds, model_name=self.MODEL_NAME)

    def predict_one(
        self,
        feature_row: Sequence[float],
        *,
        reference_close: float | None = None,
    ) -> float:
        """Predict next-day close for a single inference feature vector."""
        _ = reference_close
        estimator = self._require_fitted()
        assert self._feature_width is not None
        x_row = validate_feature_row(
            feature_row, expected_width=self._feature_width, model_name=self.MODEL_NAME
        )
        preds = np.asarray(estimator.predict(x_row), dtype=np.float64)
        return validate_predictions(preds, model_name=self.MODEL_NAME)[0]
