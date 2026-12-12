"""Leak-free chronological 70/15/15 multi-model evaluation and forecasting."""

from collections.abc import Callable

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.evaluation.metrics import compute_metrics
from stock_price_prediction.evaluation.split import (
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VAL_RATIO,
    split_train_val_test,
)
from stock_price_prediction.models import (
    HistGradientBoostingForecastModel,
    NaiveSupervisedModel,
    RidgeForecastModel,
    SupervisedForecastModel,
)
from stock_price_prediction.types import (
    ModelComparisonEntry,
    MultiModelForecastReport,
    PriceSeries,
    SupervisedDataset,
)


def _align_reference_closes(
    dataset: SupervisedDataset,
    close_series: PriceSeries,
) -> tuple[tuple[float, ...], float]:
    n_rows = len(dataset.features)
    if len(dataset.targets) != n_rows or len(dataset.trading_dates) != n_rows:
        raise DataValidationError(
            "SupervisedDataset trading_dates, features, and targets must match in length."
        )
    for idx in range(1, n_rows):
        if dataset.trading_dates[idx] <= dataset.trading_dates[idx - 1]:
            raise DataValidationError(
                "SupervisedDataset trading_dates must be strictly increasing."
            )

    close_by_date = {record.trading_date: record.close for record in close_series.records}
    aligned_closes: list[float] = []
    for trading_date in dataset.trading_dates:
        if trading_date not in close_by_date:
            raise DataValidationError(
                f"close_series is missing trading date {trading_date.isoformat()}."
            )
        aligned_closes.append(close_by_date[trading_date])

    if dataset.inference_date not in close_by_date:
        raise DataValidationError(
            f"close_series is missing inference date {dataset.inference_date.isoformat()}."
        )
    return tuple(aligned_closes), close_by_date[dataset.inference_date]


def evaluate_and_forecast(
    dataset: SupervisedDataset,
    close_series: PriceSeries,
    *,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    test_ratio: float = DEFAULT_TEST_RATIO,
    random_state: int = 42,
) -> MultiModelForecastReport:
    """Evaluate Naive, Ridge, HGBR on a chronological 70/15/15 split and forecast T+1."""
    if random_state < 0:
        raise DataValidationError(f"random_state must be non-negative, got {random_state}.")
    aligned_closes, inference_last_close = _align_reference_closes(dataset, close_series)
    split = split_train_val_test(
        len(dataset.features),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    x_train = dataset.features[: split.train_end]
    y_train = dataset.targets[: split.train_end]

    x_val = dataset.features[split.train_end : split.val_end]
    y_val = dataset.targets[split.train_end : split.val_end]
    ref_val = aligned_closes[split.train_end : split.val_end]

    x_train_val = dataset.features[: split.val_end]
    y_train_val = dataset.targets[: split.val_end]

    x_test = dataset.features[split.val_end :]
    y_test = dataset.targets[split.val_end :]
    ref_test = aligned_closes[split.val_end :]
    test_dates = dataset.trading_dates[split.val_end :]

    factories: tuple[Callable[[], SupervisedForecastModel], ...] = (
        NaiveSupervisedModel,
        lambda: RidgeForecastModel(random_state=random_state),
        lambda: HistGradientBoostingForecastModel(random_state=random_state),
    )

    entries: list[ModelComparisonEntry] = []
    for create_model in factories:
        # Phase 1: Train -> Validation (never touches Validation/Test during fitting)
        val_model = create_model()
        val_model.fit(x_train, y_train)
        val_preds = val_model.predict(x_val, reference_closes=ref_val)
        val_metrics = compute_metrics(y_val, val_preds, ref_val)

        # Phase 2: Train+Validation -> strictly out-of-sample Test
        test_model = create_model()
        test_model.fit(x_train_val, y_train_val)
        test_preds = test_model.predict(x_test, reference_closes=ref_test)
        test_metrics = compute_metrics(y_test, test_preds, ref_test)

        # Phase 3: 100% supervised rows -> T+1 next trading close forecast
        full_model = create_model()
        full_model.fit(dataset.features, dataset.targets)
        next_close = full_model.predict_one(
            dataset.inference_features, reference_close=inference_last_close
        )

        entries.append(
            ModelComparisonEntry(
                model_name=val_model.model_name,
                validation_metrics=val_metrics,
                test_metrics=test_metrics,
                test_predictions=test_preds,
                predicted_next_close=next_close,
            )
        )

    selected_entry = min(entries, key=lambda entry: entry.validation_metrics.mae)
    return MultiModelForecastReport(
        ticker=dataset.ticker,
        last_trading_date=dataset.inference_date,
        last_close=inference_last_close,
        selected_model=selected_entry.model_name,
        predicted_close=selected_entry.predicted_next_close,
        split_sizes=(split.train_size, split.val_size, split.test_size),
        feature_groups=tuple(dict.fromkeys(dataset.feature_groups)),
        test_dates=test_dates,
        test_actuals=y_test,
        models=tuple(entries),
        random_state=random_state,
    )
