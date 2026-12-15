"""Leak-free feature matrix assembly and separated t -> Close[t+1] target builder."""

from collections.abc import Sequence
from datetime import date

from stock_price_prediction.errors import DataValidationError, InsufficientHistoryError
from stock_price_prediction.features.fundamental import (
    DEFAULT_REPORTING_LAG_DAYS,
    FUNDAMENTAL_FEATURE_NAMES,
    build_fundamental_features,
)
from stock_price_prediction.features.macro import (
    DEFAULT_MACRO_PROXIES,
    build_macro_features,
    macro_feature_names,
    validate_macro_proxies,
)
from stock_price_prediction.features.technical import (
    TECHNICAL_FEATURE_NAMES,
    TECHNICAL_WARMUP_DAYS,
    build_technical_features,
)
from stock_price_prediction.types import FeatureMatrix, MarketDataset, SupervisedDataset

VALID_FEATURE_GROUPS: tuple[str, ...] = ("technical", "fundamental", "macro")


def _validate_feature_groups(feature_groups: Sequence[str]) -> tuple[str, ...]:
    if not feature_groups:
        raise DataValidationError("At least one feature group must be selected.")
    seen: set[str] = set()
    validated: list[str] = []
    for group in feature_groups:
        if group not in VALID_FEATURE_GROUPS:
            raise DataValidationError(
                f"Unknown feature group '{group}'. Expected subset of {VALID_FEATURE_GROUPS}."
            )
        if group in seen:
            raise DataValidationError(f"Duplicate feature group '{group}' in selection.")
        seen.add(group)
        validated.append(group)
    return tuple(validated)


def _validate_ascending_ohlcv(dataset: MarketDataset) -> tuple[date, ...]:
    if not dataset.ohlcv:
        raise DataValidationError("MarketDataset must contain at least one OHLCV bar.")
    dates: list[date] = []
    prev_date: date | None = None
    for bar in dataset.ohlcv:
        if prev_date is not None and bar.trading_date <= prev_date:
            raise DataValidationError(
                "MarketDataset OHLCV dates must be strictly ascending and unique."
            )
        prev_date = bar.trading_date
        dates.append(bar.trading_date)
    return tuple(dates)


def build_feature_matrix(
    dataset: MarketDataset,
    *,
    feature_groups: Sequence[str] = VALID_FEATURE_GROUPS,
    reporting_lag_days: int = DEFAULT_REPORTING_LAG_DAYS,
    macro_proxies: Sequence[str] = DEFAULT_MACRO_PROXIES,
) -> FeatureMatrix:
    """Assemble a deterministic, leak-free feature matrix for the requested feature groups."""
    selected_groups = _validate_feature_groups(feature_groups)
    selected_macro_proxies = (
        validate_macro_proxies(macro_proxies) if "macro" in selected_groups else ()
    )
    all_dates = _validate_ascending_ohlcv(dataset)
    offset = TECHNICAL_WARMUP_DAYS if "technical" in selected_groups else 0
    if len(all_dates) <= offset:
        raise InsufficientHistoryError(
            f"Need at least {offset + 1} trading days for selected feature groups; "
            f"got {len(all_dates)}."
        )

    blocks_by_group: dict[str, tuple[tuple[float, ...], ...]] = {}
    names_by_group: dict[str, tuple[str, ...]] = {
        "technical": TECHNICAL_FEATURE_NAMES,
        "fundamental": FUNDAMENTAL_FEATURE_NAMES,
        "macro": (
            macro_feature_names(selected_macro_proxies) if "macro" in selected_groups else ()
        ),
    }

    if "technical" in selected_groups:
        blocks_by_group["technical"] = build_technical_features(dataset.ohlcv)
    if "fundamental" in selected_groups:
        full_fund = build_fundamental_features(
            all_dates,
            dataset.quarterly_statements,
            reporting_lag_days=reporting_lag_days,
        )
        blocks_by_group["fundamental"] = full_fund[offset:]
    if "macro" in selected_groups:
        full_macro = build_macro_features(
            all_dates,
            dataset.macro_series,
            macro_proxies=selected_macro_proxies,
        )
        blocks_by_group["macro"] = full_macro[offset:]

    feature_names: list[str] = []
    column_groups: list[str] = []
    for group in selected_groups:
        group_cols = names_by_group[group]
        feature_names.extend(group_cols)
        column_groups.extend([group] * len(group_cols))

    output_dates = all_dates[offset:]
    rows: list[tuple[float, ...]] = []
    for row_idx in range(len(output_dates)):
        combined: list[float] = []
        for group in selected_groups:
            combined.extend(blocks_by_group[group][row_idx])
        rows.append(tuple(combined))

    return FeatureMatrix(
        ticker=dataset.ticker,
        trading_dates=output_dates,
        feature_names=tuple(feature_names),
        feature_groups=tuple(column_groups),
        rows=tuple(rows),
    )


def build_supervised_dataset(
    dataset: MarketDataset,
    *,
    feature_groups: Sequence[str] = VALID_FEATURE_GROUPS,
    reporting_lag_days: int = DEFAULT_REPORTING_LAG_DAYS,
    macro_proxies: Sequence[str] = DEFAULT_MACRO_PROXIES,
) -> SupervisedDataset:
    """Pair day t features with Close[t+1] and expose day T separately for inference."""
    matrix = build_feature_matrix(
        dataset,
        feature_groups=feature_groups,
        reporting_lag_days=reporting_lag_days,
        macro_proxies=macro_proxies,
    )
    if len(matrix.trading_dates) < 2:
        raise InsufficientHistoryError(
            "Need at least 2 post-warmup rows to form supervised targets and an inference row; "
            f"got {len(matrix.trading_dates)}."
        )

    offset = len(dataset.ohlcv) - len(matrix.trading_dates)
    supervised_count = len(matrix.trading_dates) - 1
    targets = tuple(float(dataset.ohlcv[offset + idx + 1].close) for idx in range(supervised_count))

    return SupervisedDataset(
        ticker=matrix.ticker,
        trading_dates=matrix.trading_dates[:supervised_count],
        feature_names=matrix.feature_names,
        feature_groups=matrix.feature_groups,
        features=matrix.rows[:supervised_count],
        targets=targets,
        inference_date=matrix.trading_dates[-1],
        inference_features=matrix.rows[-1],
    )
