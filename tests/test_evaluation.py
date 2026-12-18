"""Tests for chronological 70/15/15 evaluation, metrics, leakage isolation, and reproducibility."""

from datetime import date, timedelta

import pytest

from stock_price_prediction.errors import DataValidationError, InsufficientHistoryError
from stock_price_prediction.evaluation import (
    VarianceCorrelationFilter,
    compute_metrics,
    directional_accuracy,
    evaluate_and_forecast,
    mae,
    mape,
    rmse,
    split_train_val_test,
    validate_filter_thresholds,
)
from stock_price_prediction.models import RidgeForecastModel
from stock_price_prediction.reporting import (
    format_comparison_csv,
    format_comparison_json,
    format_comparison_summary,
)
from stock_price_prediction.types import PriceRecord, PriceSeries, SupervisedDataset


def _make_synthetic_dataset(n_rows: int = 80) -> tuple[SupervisedDataset, PriceSeries]:
    dates: list[date] = []
    cur = date(2025, 1, 1)
    while len(dates) < n_rows + 1:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    closes = [100.0 + idx * 1.2 + ((idx % 3) - 1) * 0.25 for idx in range(n_rows + 1)]
    feature_rows = tuple(
        (
            closes[idx],
            float(idx),
            float("nan") if idx < 25 else float(idx * 0.4),
        )
        for idx in range(n_rows)
    )
    targets = tuple(closes[idx + 1] for idx in range(n_rows))
    sup_dates = tuple(dates[:n_rows])
    inference_date = dates[n_rows - 1]
    inference_features = feature_rows[-1]
    dataset = SupervisedDataset(
        ticker="AAPL",
        trading_dates=sup_dates,
        feature_names=("close_signal", "trend", "quarterly_ratio"),
        feature_groups=("technical", "fundamental", "macro"),
        features=feature_rows,
        targets=targets,
        inference_date=inference_date,
        inference_features=inference_features,
    )
    close_series = PriceSeries(
        ticker="AAPL",
        records=tuple(
            PriceRecord(trading_date=d, close=c)
            for d, c in zip(dates[:n_rows], closes[:n_rows], strict=True)
        ),
    )
    return dataset, close_series


def test_chronological_70_15_15_evaluation_metrics_and_selection() -> None:
    """AC-2: Verify 70/15/15 chronological split, exact metrics, and Val-MAE selection."""
    split_100 = split_train_val_test(100)
    assert (split_100.train_size, split_100.val_size, split_100.test_size) == (70, 15, 15)
    assert (split_100.train_end, split_100.val_end) == (70, 85)

    actuals = [100.0, 110.0, 90.0]
    preds = [102.0, 108.0, 96.0]
    refs = [98.0, 105.0, 95.0]
    metrics = compute_metrics(actuals, preds, refs)
    assert metrics.mae == pytest.approx((2.0 + 2.0 + 6.0) / 3.0)
    assert metrics.rmse == pytest.approx(((4.0 + 4.0 + 36.0) / 3.0) ** 0.5)
    assert metrics.mape == pytest.approx(
        ((2.0 / 100.0) + (2.0 / 110.0) + (6.0 / 90.0)) * 100.0 / 3.0
    )
    assert metrics.directional_accuracy == pytest.approx(2.0 / 3.0)

    dataset, close_series = _make_synthetic_dataset(n_rows=80)
    report = evaluate_and_forecast(dataset, close_series, random_state=42)

    assert report.split_sizes == (56, 12, 12)
    assert report.test_dates == dataset.trading_dates[68:]
    assert report.test_actuals == dataset.targets[68:]
    assert [entry.model_name for entry in report.models] == [
        "NaiveBaseline",
        "Ridge",
        "HistGradientBoostingRegressor",
    ]
    best_by_val_mae = min(report.models, key=lambda item: item.validation_metrics.mae)
    assert report.selected_model == best_by_val_mae.model_name
    assert report.predicted_close == best_by_val_mae.predicted_next_close
    for entry in report.models:
        assert len(entry.test_predictions) == 12


def test_zero_leakage_on_validation_and_test_perturbations() -> None:
    """AC-3: Perturbing Val/Test rows never alters Train or Train+Val preprocessors/metrics."""
    dataset, close_series = _make_synthetic_dataset(n_rows=80)
    split = split_train_val_test(len(dataset.features))

    x_train = dataset.features[: split.train_end]
    y_train = dataset.targets[: split.train_end]
    x_val = dataset.features[split.train_end : split.val_end]

    # 1. Perturb Validation and Test rows+targets; verify Train-only fit is bit-for-bit identical
    pert_val_test_features = dataset.features[: split.train_end] + tuple(
        tuple(99_999.0 if v == v else 88_888.0 for v in row)
        for row in dataset.features[split.train_end :]
    )
    pert_val_test_targets = dataset.targets[: split.train_end] + tuple(
        t * 25.0 for t in dataset.targets[split.train_end :]
    )
    ridge_clean = RidgeForecastModel(random_state=42).fit(x_train, y_train)
    ridge_from_pert_split = RidgeForecastModel(random_state=42).fit(
        pert_val_test_features[: split.train_end],
        pert_val_test_targets[: split.train_end],
    )
    assert ridge_from_pert_split.imputer_statistics_ == ridge_clean.imputer_statistics_
    assert ridge_from_pert_split.scaler_mean_ == ridge_clean.scaler_mean_
    assert ridge_from_pert_split.scaler_scale_ == ridge_clean.scaler_scale_
    assert ridge_from_pert_split.predict(x_val) == ridge_clean.predict(x_val)

    # 2. Perturb Test rows+targets; verify Train+Val preprocessors, Val metrics, and selection hold
    report_clean = evaluate_and_forecast(dataset, close_series, random_state=42)

    perturbed_features = dataset.features[: split.val_end] + tuple(
        tuple(1e6 for _ in row) for row in dataset.features[split.val_end :]
    )
    perturbed_targets = dataset.targets[: split.val_end] + tuple(
        target * 50.0 for target in dataset.targets[split.val_end :]
    )

    ridge_trainval_clean = RidgeForecastModel(random_state=42).fit(
        dataset.features[: split.val_end], dataset.targets[: split.val_end]
    )
    ridge_trainval_pert = RidgeForecastModel(random_state=42).fit(
        perturbed_features[: split.val_end], perturbed_targets[: split.val_end]
    )
    assert ridge_trainval_pert.imputer_statistics_ == ridge_trainval_clean.imputer_statistics_
    assert ridge_trainval_pert.scaler_mean_ == ridge_trainval_clean.scaler_mean_
    assert ridge_trainval_pert.scaler_scale_ == ridge_trainval_clean.scaler_scale_
    assert ridge_trainval_pert.predict(x_val) == ridge_trainval_clean.predict(x_val)

    perturbed_dataset = SupervisedDataset(
        ticker=dataset.ticker,
        trading_dates=dataset.trading_dates,
        feature_names=dataset.feature_names,
        feature_groups=dataset.feature_groups,
        features=perturbed_features,
        targets=perturbed_targets,
        inference_date=dataset.inference_date,
        inference_features=dataset.inference_features,
    )
    report_perturbed = evaluate_and_forecast(perturbed_dataset, close_series, random_state=42)

    assert report_perturbed.selected_model == report_clean.selected_model
    for clean_entry, pert_entry in zip(report_clean.models, report_perturbed.models, strict=True):
        assert pert_entry.validation_metrics == clean_entry.validation_metrics


def test_split_validation_rejects_invalid_ratios_or_short_series() -> None:
    """AC-6: Invalid split ratios, short series, bad dates, and all-zero MAPE fail fast."""
    with pytest.raises(DataValidationError):
        split_train_val_test(100, train_ratio=0.5, val_ratio=0.3, test_ratio=0.1)
    with pytest.raises(DataValidationError):
        split_train_val_test(100, train_ratio=0.0, val_ratio=0.5, test_ratio=0.5)
    with pytest.raises(DataValidationError):
        split_train_val_test(-5)
    with pytest.raises(InsufficientHistoryError):
        split_train_val_test(6)

    with pytest.raises(DataValidationError):
        mae([], [])
    with pytest.raises(DataValidationError):
        rmse([1.0], [1.0, 2.0])
    with pytest.raises(DataValidationError):
        mape([0.0, 0.0], [1.0, 2.0])
    with pytest.raises(DataValidationError):
        directional_accuracy([1.0, 2.0], [1.0, 2.0], [1.0])

    dataset, close_series = _make_synthetic_dataset(n_rows=40)
    with pytest.raises(DataValidationError):
        evaluate_and_forecast(dataset, close_series, random_state=-1)

    short_close_series = PriceSeries(ticker="AAPL", records=close_series.records[:-1])
    with pytest.raises(DataValidationError):
        evaluate_and_forecast(dataset, short_close_series)


def test_evaluation_and_reports_are_reproducible_for_fixed_seed() -> None:
    """AC-7: Repeated runs with equal seed yield identical metrics, trajectories, and reports."""
    dataset, close_series = _make_synthetic_dataset(n_rows=80)
    report_a = evaluate_and_forecast(dataset, close_series, random_state=42)
    report_b = evaluate_and_forecast(dataset, close_series, random_state=42)

    assert report_a == report_b
    assert format_comparison_summary(report_a) == format_comparison_summary(report_b)
    assert format_comparison_json(report_a) == format_comparison_json(report_b)
    assert format_comparison_csv(report_a) == format_comparison_csv(report_b)


def test_variance_and_correlation_filter_elimination_and_ranking() -> None:
    """AC-1: Low-variance/all-NaN drops, greedy target-|r| tie-breaking, and bounds."""
    n_rows = 20
    targets = tuple(10.0 + i * 2.0 for i in range(n_rows))
    feature_rows = tuple(
        (
            3.0,  # const_col: zero variance
            float("nan"),  # all_nan: <2 finite values
            float(i * 2.0),  # strong_signal: |r(x, y)| == 1.0
            float(i * 2.0) + ((-1) ** i) * 0.25,  # collinear_weaker: |r| ~ 1 with strong_signal
            float("nan") if i < 4 else float((i % 5) - 2),  # partial_nan_indep: kept via median
        )
        for i in range(n_rows)
    )
    names = ("const_col", "all_nan", "strong_signal", "collinear_weaker", "partial_nan_indep")
    groups = ("technical", "fundamental", "technical", "macro", "fundamental")

    flt = VarianceCorrelationFilter(min_variance=1e-12, max_correlation=0.95).fit(
        feature_rows,
        targets,
        feature_names=names,
        feature_groups=groups,
    )
    assert flt.selected_feature_names_ == ("strong_signal", "partial_nan_indep")
    assert flt.selected_indices_ == (2, 4)

    summary = flt.summary_
    assert summary.enabled is True
    assert summary.total_input_features == 5
    assert [entry.name for entry in summary.retained] == ["strong_signal", "partial_nan_indep"]
    assert summary.retained[0].target_abs_correlation >= summary.retained[1].target_abs_correlation
    assert [(d.name, d.reason, d.correlated_with) for d in summary.dropped] == [
        ("const_col", "low_variance", None),
        ("all_nan", "low_variance", None),
        ("collinear_weaker", "high_correlation", "strong_signal"),
    ]

    projected = flt.transform(feature_rows)
    assert len(projected) == n_rows
    assert len(projected[0]) == 2
    assert flt.transform_one(feature_rows[0]) == projected[0]

    # Constant targets produce finite 0.0 target correlations deterministically
    zero_std_flt = VarianceCorrelationFilter().fit(
        feature_rows,
        tuple(5.0 for _ in range(n_rows)),
        feature_names=names,
        feature_groups=groups,
    )
    assert all(item.target_abs_correlation == 0.0 for item in zero_std_flt.summary_.retained)
    assert zero_std_flt.selected_feature_names_ == ("strong_signal", "partial_nan_indep")

    # All-dropped features and non-finite / out-of-range thresholds fail cleanly
    with pytest.raises(DataValidationError):
        VarianceCorrelationFilter().fit(
            tuple((1.0, 2.0) for _ in range(n_rows)),
            targets,
            feature_names=("a", "b"),
            feature_groups=("technical", "macro"),
        )

    for bad_var, bad_corr in (
        (-1e-3, 0.95),
        (float("nan"), 0.95),
        (float("inf"), 0.95),
        (1e-12, 0.0),
        (1e-12, -0.2),
        (1e-12, 1.01),
        (1e-12, float("nan")),
        (1e-12, float("inf")),
    ):
        with pytest.raises(DataValidationError):
            validate_filter_thresholds(bad_var, bad_corr)


def test_feature_filter_zero_leakage_on_validation_and_test_perturbations() -> None:
    """AC-2: Val/Test perturbations never alter Phase 1 feature_selection or earlier splits."""
    n_rows = 100
    dates: list[date] = []
    cur = date(2025, 1, 1)
    while len(dates) < n_rows + 1:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    closes = [100.0 + idx * 0.5 + (idx % 7) * 0.3 for idx in range(n_rows + 1)]
    base_features = tuple(
        (
            1.0,
            closes[idx],
            closes[idx] * 2.0 + ((-1) ** idx) * 0.01,
            float((idx % 5) - 2),
        )
        for idx in range(n_rows)
    )
    base_targets = tuple(closes[idx + 1] for idx in range(n_rows))
    sup_dates = tuple(dates[:n_rows])

    base_dataset = SupervisedDataset(
        ticker="AAPL",
        trading_dates=sup_dates,
        feature_names=("const_f", "sig_a", "sig_b_clone", "osc_macro"),
        feature_groups=("technical", "technical", "fundamental", "macro"),
        features=base_features,
        targets=base_targets,
        inference_date=dates[n_rows - 1],
        inference_features=base_features[-1],
    )
    base_series = PriceSeries(
        ticker="AAPL",
        records=tuple(
            PriceRecord(trading_date=d, close=c)
            for d, c in zip(dates[:n_rows], closes[:n_rows], strict=True)
        ),
    )

    baseline = evaluate_and_forecast(base_dataset, base_series, random_state=42)
    assert baseline.feature_selection is not None
    assert len(baseline.feature_selection.dropped) >= 2

    # 1. Perturb Test window (indices >= 85): Phase 1 feature_selection and Val metrics unchanged
    test_pert_features = tuple(
        (500.0, -row[1], 10.0, 999.0 + idx) if idx >= 85 else row
        for idx, row in enumerate(base_features)
    )
    test_pert_targets = tuple(
        target + 1000.0 if idx >= 85 else target for idx, target in enumerate(base_targets)
    )
    test_pert_dataset = SupervisedDataset(
        ticker="AAPL",
        trading_dates=sup_dates,
        feature_names=base_dataset.feature_names,
        feature_groups=base_dataset.feature_groups,
        features=test_pert_features,
        targets=test_pert_targets,
        inference_date=dates[n_rows - 1],
        inference_features=test_pert_features[-1],
    )
    test_perturbed = evaluate_and_forecast(test_pert_dataset, base_series, random_state=42)
    assert test_perturbed.feature_selection == baseline.feature_selection
    assert test_perturbed.selected_model == baseline.selected_model
    for mod_base, mod_pert in zip(baseline.models, test_perturbed.models, strict=True):
        assert mod_base.validation_metrics == mod_pert.validation_metrics

    # Train+Val filter mask is also invariant to Test perturbations, and Test target
    # perturbations alone never change Phase 2 model predictions on Test features.
    tv_end = baseline.split_sizes[0] + baseline.split_sizes[1]
    tv_filter_base = VarianceCorrelationFilter().fit(
        base_features[:tv_end],
        base_targets[:tv_end],
        feature_names=base_dataset.feature_names,
        feature_groups=base_dataset.feature_groups,
    )
    tv_filter_pert = VarianceCorrelationFilter().fit(
        test_pert_features[:tv_end],
        test_pert_targets[:tv_end],
        feature_names=base_dataset.feature_names,
        feature_groups=base_dataset.feature_groups,
    )
    assert tv_filter_base.selected_indices_ == tv_filter_pert.selected_indices_
    assert tv_filter_base.summary_ == tv_filter_pert.summary_

    target_only_dataset = SupervisedDataset(
        ticker="AAPL",
        trading_dates=sup_dates,
        feature_names=base_dataset.feature_names,
        feature_groups=base_dataset.feature_groups,
        features=base_features,
        targets=test_pert_targets,
        inference_date=dates[n_rows - 1],
        inference_features=base_features[-1],
    )
    target_only_perturbed = evaluate_and_forecast(target_only_dataset, base_series, random_state=42)
    for mod_base, mod_tgt in zip(baseline.models, target_only_perturbed.models, strict=True):
        assert mod_base.validation_metrics == mod_tgt.validation_metrics
        assert mod_base.test_predictions == mod_tgt.test_predictions

    # 2. Perturb Val + Test (indices >= 70): Phase 1 feature_selection stays bit-identical
    val_pert_features = tuple(
        (float(idx * 50), -float(idx), float(idx * 0.001), 0.0) if idx >= 70 else row
        for idx, row in enumerate(base_features)
    )
    val_pert_targets = tuple(
        target * 3.0 if idx >= 70 else target for idx, target in enumerate(base_targets)
    )
    val_pert_dataset = SupervisedDataset(
        ticker="AAPL",
        trading_dates=sup_dates,
        feature_names=base_dataset.feature_names,
        feature_groups=base_dataset.feature_groups,
        features=val_pert_features,
        targets=val_pert_targets,
        inference_date=dates[n_rows - 1],
        inference_features=val_pert_features[-1],
    )
    val_perturbed = evaluate_and_forecast(val_pert_dataset, base_series, random_state=42)
    assert val_perturbed.feature_selection == baseline.feature_selection
