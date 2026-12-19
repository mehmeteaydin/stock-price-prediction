"""Multi-layer perceptron regression forecasting model."""

import warnings
from collections.abc import Sequence

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.models.base import (
    validate_feature_matrix,
    validate_feature_row,
    validate_predictions,
    validate_targets,
)


class MLPForecastModel:
    """Deterministic MLPRegressor wrapper with train-only feature and target scaling."""

    MODEL_NAME: str = "MLP"

    def __init__(
        self,
        *,
        random_state: int = 42,
        hidden_layer_sizes: tuple[int, ...] = (32, 16),
        max_iter: int = 500,
    ) -> None:
        if isinstance(random_state, bool) or random_state < 0:
            raise DataValidationError(
                f"{self.MODEL_NAME} random_state must be non-negative, got {random_state}."
            )
        if not hidden_layer_sizes or any(
            isinstance(size, bool) or size < 1 for size in hidden_layer_sizes
        ):
            raise DataValidationError(
                f"{self.MODEL_NAME} hidden_layer_sizes must contain positive integers, "
                f"got {hidden_layer_sizes}."
            )
        if isinstance(max_iter, bool) or max_iter < 1:
            raise DataValidationError(f"{self.MODEL_NAME} max_iter must be >= 1, got {max_iter}.")
        self._random_state = int(random_state)
        self._hidden_layer_sizes = tuple(int(size) for size in hidden_layer_sizes)
        self._max_iter = int(max_iter)
        self._preprocessor: Pipeline | None = None
        self._estimator: MLPRegressor | None = None
        self._y_shift: float = 0.0
        self._y_scale: float = 1.0
        self._feature_width: int | None = None

    @property
    def model_name(self) -> str:
        """Canonical model identifier."""
        return self.MODEL_NAME

    def _require_fitted(self) -> tuple[Pipeline, MLPRegressor]:
        if self._preprocessor is None or self._estimator is None or self._feature_width is None:
            raise DataValidationError(f"{self.MODEL_NAME} must be fit before calling predict.")
        return self._preprocessor, self._estimator

    def fit(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
    ) -> "MLPForecastModel":
        """Fit imputer, scaler, target standardization, and MLP strictly on training rows."""
        x_train = validate_feature_matrix(features, model_name=self.MODEL_NAME)
        y_train = validate_targets(
            targets, expected_rows=x_train.shape[0], model_name=self.MODEL_NAME
        )
        preprocessor = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                ),
                ("scaler", StandardScaler()),
            ]
        )
        x_scaled = preprocessor.fit_transform(x_train)

        y_mean = float(np.mean(y_train))
        y_std = float(np.std(y_train))
        y_scale = y_std if y_std > 1e-12 else 1.0
        y_scaled = (y_train - y_mean) / y_scale

        estimator = MLPRegressor(
            hidden_layer_sizes=self._hidden_layer_sizes,
            max_iter=self._max_iter,
            learning_rate_init=0.01,
            tol=1e-4,
            early_stopping=False,
            random_state=self._random_state,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            estimator.fit(x_scaled, y_scaled)

        self._preprocessor = preprocessor
        self._estimator = estimator
        self._y_shift = y_mean
        self._y_scale = y_scale
        self._feature_width = int(x_train.shape[1])
        return self

    def predict(
        self,
        features: Sequence[Sequence[float]],
        *,
        reference_closes: Sequence[float] | None = None,
    ) -> tuple[float, ...]:
        """Predict next-day closes using training preprocessing and target inverse scaling."""
        _ = reference_closes
        preprocessor, estimator = self._require_fitted()
        assert self._feature_width is not None
        x_eval = validate_feature_matrix(
            features, expected_width=self._feature_width, model_name=self.MODEL_NAME
        )
        x_scaled = preprocessor.transform(x_eval)
        preds_scaled = np.asarray(estimator.predict(x_scaled), dtype=np.float64)
        preds = preds_scaled * self._y_scale + self._y_shift
        return validate_predictions(preds, model_name=self.MODEL_NAME)

    def predict_one(
        self,
        feature_row: Sequence[float],
        *,
        reference_close: float | None = None,
    ) -> float:
        """Predict next-day close for a single inference feature vector."""
        _ = reference_close
        preprocessor, estimator = self._require_fitted()
        assert self._feature_width is not None
        x_row = validate_feature_row(
            feature_row, expected_width=self._feature_width, model_name=self.MODEL_NAME
        )
        x_scaled = preprocessor.transform(x_row)
        preds_scaled = np.asarray(estimator.predict(x_scaled), dtype=np.float64)
        preds = preds_scaled * self._y_scale + self._y_shift
        return validate_predictions(preds, model_name=self.MODEL_NAME)[0]
