"""Tests for NaiveBaseline model, feature helpers, and evaluation metrics."""

from datetime import date

import numpy as np
import pytest

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.evaluation import mae
from stock_price_prediction.features import FEATURE_GROUPS, extract_latest_close
from stock_price_prediction.models import (
    HistGradientBoostingForecastModel,
    NaiveBaseline,
    NaiveSupervisedModel,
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
