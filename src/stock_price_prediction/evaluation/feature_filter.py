"""Leak-free training-window variance and pairwise correlation feature filter."""

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.types import (
    DroppedFeatureEntry,
    FeatureSelectionSummary,
    RetainedFeatureEntry,
)

FloatArray = NDArray[np.float64]

DEFAULT_MIN_VARIANCE: float = 1e-12
DEFAULT_MAX_CORRELATION: float = 0.95


def validate_filter_thresholds(
    min_variance: float,
    max_correlation: float,
) -> tuple[float, float]:
    """Validate finite bounds for variance and correlation filtering thresholds."""
    if not math.isfinite(min_variance) or min_variance < 0.0:
        raise DataValidationError(f"min_variance must be finite and >= 0, got {min_variance}.")
    if not math.isfinite(max_correlation) or max_correlation <= 0.0 or max_correlation > 1.0:
        raise DataValidationError(
            f"max_correlation must be finite in (0, 1], got {max_correlation}."
        )
    return float(min_variance), float(max_correlation)


def _validate_filter_inputs(
    features: Sequence[Sequence[float]],
    targets: Sequence[float],
    feature_names: Sequence[str],
    feature_groups: Sequence[str],
) -> tuple[FloatArray, FloatArray]:
    if not features:
        raise DataValidationError("Feature filter received an empty feature matrix.")
    n_cols = len(features[0])
    if n_cols == 0:
        raise DataValidationError("Feature filter requires at least one feature column.")
    for idx, row in enumerate(features):
        if len(row) != n_cols:
            raise DataValidationError(
                f"Expected {n_cols} feature columns at row {idx}, got {len(row)}."
            )
    if len(targets) != len(features):
        raise DataValidationError(
            f"Feature filter expected {len(features)} targets, got {len(targets)}."
        )
    if len(feature_names) != n_cols or len(feature_groups) != n_cols:
        raise DataValidationError(
            "feature_names and feature_groups must match the feature matrix width."
        )
    try:
        x_arr = np.asarray(features, dtype=np.float64)
        y_arr = np.asarray(targets, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"Feature filter inputs must be numeric: {exc}") from exc
    if np.isinf(x_arr).any():
        raise DataValidationError("Feature filter features cannot contain +/-inf values.")
    if not np.isfinite(y_arr).all():
        raise DataValidationError("Feature filter targets must be finite.")
    return x_arr, y_arr


def _impute_columns_with_train_median(x_sub: FloatArray) -> FloatArray:
    """Impute NaN values column-wise strictly from training finite medians."""
    out = x_sub.copy()
    for col_idx in range(out.shape[1]):
        col = out[:, col_idx]
        finite_mask = np.isfinite(col)
        fill_val = float(np.median(col[finite_mask])) if finite_mask.any() else 0.0
        if not finite_mask.all():
            col[~finite_mask] = fill_val
    return out


def _abs_pearson_corr(x_vec: FloatArray, y_vec: FloatArray) -> float:
    x_centered = x_vec - float(np.mean(x_vec))
    y_centered = y_vec - float(np.mean(y_vec))
    denom = float(np.sqrt(np.sum(x_centered * x_centered) * np.sum(y_centered * y_centered)))
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    corr = abs(float(np.sum(x_centered * y_centered)) / denom)
    return min(1.0, max(0.0, corr))


def _pairwise_abs_corr(x_imputed: FloatArray) -> FloatArray:
    centered = x_imputed - np.mean(x_imputed, axis=0, keepdims=True)
    norms = np.sqrt(np.sum(centered * centered, axis=0))
    cov = centered.T @ centered
    denom = np.outer(norms, norms)
    corr = np.zeros_like(cov, dtype=np.float64)
    np.divide(np.abs(cov), denom, out=corr, where=denom > 0.0)
    np.clip(corr, 0.0, 1.0, out=corr)
    return corr


class VarianceCorrelationFilter:
    """Deterministic training-only low-variance and collinear-pair feature filter."""

    def __init__(
        self,
        *,
        min_variance: float = DEFAULT_MIN_VARIANCE,
        max_correlation: float = DEFAULT_MAX_CORRELATION,
    ) -> None:
        validated_var, validated_corr = validate_filter_thresholds(min_variance, max_correlation)
        self._min_variance = validated_var
        self._max_correlation = validated_corr
        self._input_width: int | None = None
        self._selected_indices: tuple[int, ...] = ()
        self._selected_names: tuple[str, ...] = ()
        self._summary: FeatureSelectionSummary | None = None

    @property
    def selected_indices_(self) -> tuple[int, ...]:
        """Sorted column indices retained after fitting."""
        self._require_fitted()
        return self._selected_indices

    @property
    def selected_feature_names_(self) -> tuple[str, ...]:
        """Retained feature names in original column order."""
        self._require_fitted()
        return self._selected_names

    @property
    def summary_(self) -> FeatureSelectionSummary:
        """Retained/dropped feature report captured strictly on the training split."""
        return self._require_fitted()

    def _require_fitted(self) -> FeatureSelectionSummary:
        if self._summary is None or self._input_width is None:
            raise DataValidationError(
                "VarianceCorrelationFilter must be fit before inspect or transform."
            )
        return self._summary

    def fit(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
        *,
        feature_names: Sequence[str],
        feature_groups: Sequence[str],
    ) -> "VarianceCorrelationFilter":
        """Learn variance and collinearity masks strictly on the active training rows."""
        x_arr, y_arr = _validate_filter_inputs(features, targets, feature_names, feature_groups)
        n_cols = x_arr.shape[1]

        surviving_cols: list[int] = []
        dropped_by_col: dict[int, DroppedFeatureEntry] = {}
        for col_idx in range(n_cols):
            col = x_arr[:, col_idx]
            finite_vals = col[np.isfinite(col)]
            variance = float(np.var(finite_vals)) if finite_vals.size >= 2 else 0.0
            if finite_vals.size < 2 or variance <= self._min_variance:
                dropped_by_col[col_idx] = DroppedFeatureEntry(
                    name=feature_names[col_idx],
                    group=feature_groups[col_idx],
                    reason="low_variance",
                    correlated_with=None,
                )
            else:
                surviving_cols.append(col_idx)

        if not surviving_cols:
            raise DataValidationError("Feature filter eliminated all features due to low variance.")

        x_surv_imp = _impute_columns_with_train_median(x_arr[:, surviving_cols])
        target_corrs: list[float] = [
            _abs_pearson_corr(x_surv_imp[:, pos], y_arr) for pos in range(len(surviving_cols))
        ]
        pair_corr = _pairwise_abs_corr(x_surv_imp)

        ranked_positions = sorted(
            range(len(surviving_cols)),
            key=lambda pos: (-target_corrs[pos], surviving_cols[pos]),
        )

        kept_positions: list[int] = []
        for pos in ranked_positions:
            orig_idx = surviving_cols[pos]
            blocking_name: str | None = None
            for kept_pos in kept_positions:
                if float(pair_corr[pos, kept_pos]) > self._max_correlation:
                    blocking_name = feature_names[surviving_cols[kept_pos]]
                    break
            if blocking_name is not None:
                dropped_by_col[orig_idx] = DroppedFeatureEntry(
                    name=feature_names[orig_idx],
                    group=feature_groups[orig_idx],
                    reason="high_correlation",
                    correlated_with=blocking_name,
                )
            else:
                kept_positions.append(pos)

        kept_orig_indices = [surviving_cols[pos] for pos in kept_positions]
        selected_indices = tuple(sorted(kept_orig_indices))
        retained_entries = tuple(
            RetainedFeatureEntry(
                name=feature_names[surviving_cols[pos]],
                group=feature_groups[surviving_cols[pos]],
                target_abs_correlation=target_corrs[pos],
            )
            for pos in kept_positions
        )
        dropped_entries = tuple(dropped_by_col[idx] for idx in sorted(dropped_by_col))

        self._input_width = n_cols
        self._selected_indices = selected_indices
        self._selected_names = tuple(feature_names[idx] for idx in selected_indices)
        self._summary = FeatureSelectionSummary(
            enabled=True,
            min_variance=self._min_variance,
            max_correlation=self._max_correlation,
            total_input_features=n_cols,
            retained=retained_entries,
            dropped=dropped_entries,
        )
        return self

    def transform(
        self,
        features: Sequence[Sequence[float]],
    ) -> tuple[tuple[float, ...], ...]:
        """Project a feature matrix onto the training-selected columns cleanly."""
        self._require_fitted()
        assert self._input_width is not None
        if not features:
            raise DataValidationError("Cannot transform an empty feature matrix.")
        rows: list[tuple[float, ...]] = []
        for idx, row in enumerate(features):
            if len(row) != self._input_width:
                raise DataValidationError(
                    f"Feature filter expected {self._input_width} columns at row {idx}, "
                    f"got {len(row)}."
                )
            rows.append(tuple(float(row[col]) for col in self._selected_indices))
        return tuple(rows)

    def transform_one(self, feature_row: Sequence[float]) -> tuple[float, ...]:
        """Project a single inference row onto the training-selected columns."""
        self._require_fitted()
        assert self._input_width is not None
        if len(feature_row) != self._input_width:
            raise DataValidationError(
                f"Feature filter expected {self._input_width} columns, got {len(feature_row)}."
            )
        return tuple(float(feature_row[col]) for col in self._selected_indices)


def build_unfiltered_summary(
    features: Sequence[Sequence[float]],
    targets: Sequence[float],
    *,
    feature_names: Sequence[str],
    feature_groups: Sequence[str],
    min_variance: float = DEFAULT_MIN_VARIANCE,
    max_correlation: float = DEFAULT_MAX_CORRELATION,
) -> FeatureSelectionSummary:
    """Compute target correlation rankings without dropping any features."""
    validated_var, validated_corr = validate_filter_thresholds(min_variance, max_correlation)
    x_arr, y_arr = _validate_filter_inputs(features, targets, feature_names, feature_groups)
    x_imp = _impute_columns_with_train_median(x_arr)
    target_corrs: list[float] = []
    for col_idx in range(x_arr.shape[1]):
        finite_count = int(np.isfinite(x_arr[:, col_idx]).sum())
        corr_val = _abs_pearson_corr(x_imp[:, col_idx], y_arr) if finite_count >= 2 else 0.0
        target_corrs.append(corr_val)

    ranked_cols = sorted(
        range(x_arr.shape[1]),
        key=lambda col_idx: (-target_corrs[col_idx], col_idx),
    )
    retained = tuple(
        RetainedFeatureEntry(
            name=feature_names[col_idx],
            group=feature_groups[col_idx],
            target_abs_correlation=target_corrs[col_idx],
        )
        for col_idx in ranked_cols
    )
    return FeatureSelectionSummary(
        enabled=False,
        min_variance=validated_var,
        max_correlation=validated_corr,
        total_input_features=x_arr.shape[1],
        retained=retained,
        dropped=(),
    )
