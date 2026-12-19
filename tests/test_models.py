"""Tests for NaiveBaseline model, feature helpers, and evaluation metrics."""

from datetime import date

import numpy as np
import pytest

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.evaluation import mae
from stock_price_prediction.features import FEATURE_GROUPS, extract_latest_close
from stock_price_prediction.models import (
    HistGradientBoostingForecastModel,
    MLPForecastModel,
    NaiveBaseline,
    NaiveSupervisedModel,
    RandomForestForecastModel,
    RidgeForecastModel,
)
from stock_price_prediction.types import PriceRecord, PriceSeries


def test_naive_baseline_and_mae() -> None:
    """NaiveBaseline predicts the last observed close and MAE computes exact mean error."""
    series = PriceSeries(
        ticker="AAPL",
        records=(
            PriceRecord(trading_date=date(2025, 1, 2), close=190.25),
            PriceRecord(trading_date=date(2025, 1, 3), close=193.50),
        ),
    )
    model = NaiveBaseline().fit(series)
    assert model.predict_next_close() == pytest.approx(193.50)
    assert extract_latest_close(series) == pytest.approx(193.50)
    assert FEATURE_GROUPS == ("technical", "fundamental", "macro")
    assert mae([100.0, 104.0], [102.0, 101.0]) == pytest.approx(2.5)

    with pytest.raises(DataValidationError):
        NaiveBaseline().predict_next_close()

    with pytest.raises(DataValidationError):
        mae([100.0], [100.0, 101.0])


def test_models_fit_with_nan_and_predict_deterministically() -> None:
    """AC-1: All 3 models handle NaN fundamental columns cleanly and predict deterministically."""
    rng = np.random.default_rng(7)
    n_rows = 40
    base_x = np.linspace(1.0, 20.0, n_rows)
    features = tuple(
        (
            float(base_x[idx]),
            float("nan") if idx < 15 else float(base_x[idx] * 0.5),
            float("nan"),  # all-NaN column before first quarterly snapshot
            float(rng.normal(0.0, 0.05)),
        )
        for idx in range(n_rows)
    )
    targets = tuple(float(100.0 + 2.0 * base_x[idx]) for idx in range(n_rows))
    refs = tuple(float(99.5 + 2.0 * base_x[idx]) for idx in range(n_rows))
    inference_row = (21.0, float("nan"), float("nan"), 0.01)

    naive_a = NaiveSupervisedModel().fit(features, targets)
    naive_b = NaiveSupervisedModel().fit(features, targets)
    assert naive_a.predict(features[-5:], reference_closes=refs[-5:]) == refs[-5:]
    assert naive_b.predict_one(inference_row, reference_close=142.0) == pytest.approx(142.0)

    ridge_a = RidgeForecastModel(random_state=42).fit(features, targets)
    ridge_b = RidgeForecastModel(random_state=42).fit(features, targets)
    ridge_preds_a = ridge_a.predict(features, reference_closes=refs)
    ridge_preds_b = ridge_b.predict(features, reference_closes=refs)
    assert ridge_preds_a == ridge_preds_b
    assert np.isfinite(ridge_preds_a).all()
    assert ridge_a.predict_one(inference_row) == ridge_b.predict_one(inference_row)
    assert np.isfinite(ridge_a.imputer_statistics_).all()
    assert len(ridge_a.scaler_mean_) == 4

    hgbr_a = HistGradientBoostingForecastModel(random_state=42, max_iter=30).fit(features, targets)
    hgbr_b = HistGradientBoostingForecastModel(random_state=42, max_iter=30).fit(features, targets)
    hgbr_preds_a = hgbr_a.predict(features)
    hgbr_preds_b = hgbr_b.predict(features)
    assert hgbr_preds_a == hgbr_preds_b
    assert np.isfinite(hgbr_preds_a).all()
    assert hgbr_a.predict_one(inference_row) == hgbr_b.predict_one(inference_row)

    with pytest.raises(DataValidationError):
        RidgeForecastModel(alpha=0.0)
    with pytest.raises(DataValidationError):
        HistGradientBoostingForecastModel(random_state=-1)
    with pytest.raises(DataValidationError):
        RidgeForecastModel().fit([(1.0, float("inf")), (2.0, 1.0)], [10.0, 11.0])
    with pytest.raises(DataValidationError):
        RidgeForecastModel().fit([(1.0, 2.0), (2.0, 3.0)], [10.0, float("nan")])
    with pytest.raises(DataValidationError):
        ridge_a.predict([(1.0, 2.0)])
    with pytest.raises(DataValidationError):
        HistGradientBoostingForecastModel().predict([(1.0, 2.0)])


def test_random_forest_and_mlp_train_only_nan_handling_and_seed_behavior() -> None:
    """AC-1: RF & MLP handle NaNs/constant targets cleanly, reproduce seeds, and vary on noise."""
    rng = np.random.default_rng(123)
    n_rows = 48
    features = tuple(
        (
            float(rng.normal(0.0, 1.0)),
            float("nan") if idx < 12 else float(rng.normal(2.0, 0.5)),
            float("nan"),  # all-NaN column tests keep_empty_features=True
            float(rng.normal(-1.0, 1.2)),
        )
        for idx in range(n_rows)
    )
    targets = tuple(
        float(200.0 + 3.0 * row[0] - 1.5 * row[3] + rng.normal(0.0, 0.8)) for row in features
    )
    query = (0.5, float("nan"), float("nan"), -0.3)

    rf_a = RandomForestForecastModel(random_state=11, n_estimators=20).fit(features, targets)
    rf_b = RandomForestForecastModel(random_state=11, n_estimators=20).fit(features, targets)
    rf_c = RandomForestForecastModel(random_state=99, n_estimators=20).fit(features, targets)
    assert rf_a.predict(features[-5:]) == rf_b.predict(features[-5:])
    assert rf_a.predict_one(query) == rf_b.predict_one(query)
    assert rf_a.predict(features[-5:]) != rf_c.predict(features[-5:])
    assert np.isfinite(rf_a.predict(features[-5:])).all()

    mlp_a = MLPForecastModel(random_state=11, max_iter=150).fit(features, targets)
    mlp_b = MLPForecastModel(random_state=11, max_iter=150).fit(features, targets)
    mlp_c = MLPForecastModel(random_state=99, max_iter=150).fit(features, targets)
    assert mlp_a.predict(features[-5:]) == mlp_b.predict(features[-5:])
    assert mlp_a.predict_one(query) == mlp_b.predict_one(query)
    assert mlp_a.predict(features[-5:]) != mlp_c.predict(features[-5:])
    assert np.isfinite(mlp_a.predict(features[-5:])).all()

    # Constant target window (y_std == 0) must not divide by zero or emit NaNs
    const_targets = tuple(150.0 for _ in range(n_rows))
    rf_const = RandomForestForecastModel(random_state=7, n_estimators=10).fit(
        features, const_targets
    )
    mlp_const = MLPForecastModel(random_state=7, max_iter=50).fit(features, const_targets)
    assert np.isfinite(rf_const.predict(features[-3:])).all()
    assert np.isfinite(mlp_const.predict(features[-3:])).all()
    assert all(val == pytest.approx(150.0, abs=1e-2) for val in rf_const.predict(features[-3:]))

    for bad_call in (
        lambda: RandomForestForecastModel(random_state=-1),
        lambda: RandomForestForecastModel(n_estimators=0),
        lambda: RandomForestForecastModel(max_depth=0),
        lambda: MLPForecastModel(random_state=-1),
        lambda: MLPForecastModel(hidden_layer_sizes=()),
        lambda: MLPForecastModel(max_iter=0),
    ):
        with pytest.raises(DataValidationError):
            bad_call()
