"""Tests for NaiveBaseline model, feature helpers, and evaluation metrics."""

from datetime import date

import pytest

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.evaluation import mae
from stock_price_prediction.features import FEATURE_GROUPS, extract_latest_close
from stock_price_prediction.models import NaiveBaseline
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
