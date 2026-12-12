"""Regularized linear regression forecasting model (Ridge + train-only scaling)."""

import math
from collections.abc import Sequence

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.models.base import (
    validate_feature_matrix,
    validate_feature_row,
    validate_predictions,
    validate_targets,
)


class RidgeForecastModel:
    """Next-day close predictor using median imputation, standard scaling, and Ridge."""

    MODEL_NAME: str = "Ridge"

    def __init__(self, *, alpha: float = 1.0, random_state: int = 42) -> None:
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise DataValidationError(f"{self.MODEL_NAME} alpha must be > 0, got {alpha}.")
        if random_state < 0:
            raise DataValidationError(
                f"{self.MODEL_NAME} random_state must be non-negative, got {random_state}."
            )
        self._alpha = float(alpha)
        self._random_state = int(random_state)
        self._pipeline: Pipeline | None = None
        self._feature_width: int | None = None

    @property
    def model_name(self) -> str:
        """Canonical model identifier."""
        return self.MODEL_NAME

    @property
    def imputer_statistics_(self) -> tuple[float, ...]:
        """Read-only training-window median statistics per feature column."""
        pipeline = self._require_fitted_pipeline()
        imputer = pipeline.named_steps["imputer"]
        stats = np.asarray(imputer.statistics_, dtype=np.float64)
        return tuple(float(v) for v in stats)

    @property
    def scaler_mean_(self) -> tuple[float, ...]:
        """Read-only training-window feature means learned by StandardScaler."""
        pipeline = self._require_fitted_pipeline()
        scaler = pipeline.named_steps["scaler"]
        means = np.asarray(scaler.mean_, dtype=np.float64)
        return tuple(float(v) for v in means)

    @property
    def scaler_scale_(self) -> tuple[float, ...]:
        """Read-only training-window feature scales learned by StandardScaler."""
        pipeline = self._require_fitted_pipeline()
        scaler = pipeline.named_steps["scaler"]
        scales = np.asarray(scaler.scale_, dtype=np.float64)
        return tuple(float(v) for v in scales)

    def _require_fitted_pipeline(self) -> Pipeline:
        if self._pipeline is None or self._feature_width is None:
            raise DataValidationError(
                f"{self.MODEL_NAME} must be fit before inspection or predict."
            )
        return self._pipeline

    def fit(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
    ) -> "RidgeForecastModel":
        """Fit imputer, scaler, and Ridge strictly on the provided training window."""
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
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=self._alpha, random_state=self._random_state)),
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
        """Predict the next-day close for a single inference feature vector."""
        _ = reference_close
        pipeline = self._require_fitted_pipeline()
        assert self._feature_width is not None
        x_row = validate_feature_row(
            feature_row, expected_width=self._feature_width, model_name=self.MODEL_NAME
        )
        preds = np.asarray(pipeline.predict(x_row), dtype=np.float64)
        return validate_predictions(preds, model_name=self.MODEL_NAME)[0]
