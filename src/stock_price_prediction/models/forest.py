"""Random forest regression forecasting model."""

from collections.abc import Sequence

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.models.base import (
    validate_feature_matrix,
    validate_feature_row,
    validate_predictions,
    validate_targets,
)


class RandomForestForecastModel:
    """Deterministic RandomForestRegressor wrapper with train-only median imputation."""

    MODEL_NAME: str = "RandomForest"

    def __init__(
        self,
        *,
        random_state: int = 42,
        n_estimators: int = 50,
        max_depth: int | None = 10,
    ) -> None:
        if isinstance(random_state, bool) or random_state < 0:
            raise DataValidationError(
                f"{self.MODEL_NAME} random_state must be non-negative, got {random_state}."
            )
        if isinstance(n_estimators, bool) or n_estimators < 1:
            raise DataValidationError(
                f"{self.MODEL_NAME} n_estimators must be >= 1, got {n_estimators}."
            )
        if max_depth is not None and (isinstance(max_depth, bool) or max_depth < 1):
            raise DataValidationError(
                f"{self.MODEL_NAME} max_depth must be None or >= 1, got {max_depth}."
            )
        self._random_state = int(random_state)
        self._n_estimators = int(n_estimators)
        self._max_depth = max_depth
        self._pipeline: Pipeline | None = None
        self._feature_width: int | None = None

    @property
    def model_name(self) -> str:
        """Canonical model identifier."""
        return self.MODEL_NAME

    def _require_fitted_pipeline(self) -> Pipeline:
        if self._pipeline is None or self._feature_width is None:
            raise DataValidationError(f"{self.MODEL_NAME} must be fit before calling predict.")
        return self._pipeline

    def fit(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
    ) -> "RandomForestForecastModel":
        """Fit imputer and RandomForest strictly on the provided training window."""
        x_train = validate_feature_matrix(features, model_name=self.MODEL_NAME)
        y_train = validate_targets(
            targets, expected_rows=x_train.shape[0], model_name=self.MODEL_NAME
        )
        pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                ),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=self._n_estimators,
                        max_depth=self._max_depth,
                        max_features="sqrt",
                        random_state=self._random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        pipeline.fit(x_train, y_train)
        self._pipeline = pipeline
        self._feature_width = int(x_train.shape[1])
        return self

    def predict(
        self,
        features: Sequence[Sequence[float]],
        *,
        reference_closes: Sequence[float] | None = None,
    ) -> tuple[float, ...]:
        """Predict next-day closes for a feature matrix using training statistics only."""
        _ = reference_closes
        pipeline = self._require_fitted_pipeline()
        assert self._feature_width is not None
        x_eval = validate_feature_matrix(
            features, expected_width=self._feature_width, model_name=self.MODEL_NAME
        )
        preds = np.asarray(pipeline.predict(x_eval), dtype=np.float64)
        return validate_predictions(preds, model_name=self.MODEL_NAME)

    def predict_one(
        self,
        feature_row: Sequence[float],
        *,
        reference_close: float | None = None,
    ) -> float:
        """Predict next-day close for a single inference feature vector."""
        _ = reference_close
        pipeline = self._require_fitted_pipeline()
        assert self._feature_width is not None
        x_row = validate_feature_row(
            feature_row, expected_width=self._feature_width, model_name=self.MODEL_NAME
        )
        preds = np.asarray(pipeline.predict(x_row), dtype=np.float64)
        return validate_predictions(preds, model_name=self.MODEL_NAME)[0]
