"""Statistical distribution summaries and hypothesis tests for model benchmarking."""

import math
import warnings
from collections.abc import Sequence

import numpy as np
from scipy import stats

from stock_price_prediction.errors import DataValidationError
from stock_price_prediction.evaluation.metrics import _sign
from stock_price_prediction.types import (
    DieboldMarianoResult,
    DirectionalBinomialResult,
    FriedmanTestResult,
    MetricDistributionStats,
    PairwiseComparisonResult,
    ShapiroWilkResult,
)

_ZERO_VAR_EPS: float = 1e-15
_HAC_VAR_EPS: float = 1e-24


def _validate_finite_vector(values: Sequence[float], *, label: str) -> np.ndarray:
    if not values:
        raise DataValidationError(f"{label} must be non-empty.")
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise DataValidationError(f"{label} must contain only finite values.")
    return arr


def _validate_alpha(alpha: float) -> float:
    if not math.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise DataValidationError(f"alpha must be finite and in (0, 1), got {alpha}.")
    return float(alpha)


def compute_distribution_stats(
    values: Sequence[float],
    *,
    alpha: float = 0.05,
) -> MetricDistributionStats:
    """Compute descriptive statistics and a two-sided (1 - alpha) Student-t CI."""
    alpha_val = _validate_alpha(alpha)
    arr = _validate_finite_vector(values, label="distribution values")
    n = int(arr.size)
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    iqr_val = float(q75 - q25)
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))

    if n < 2:
        return MetricDistributionStats(
            mean=mean_val,
            std=0.0,
            median=median_val,
            iqr=iqr_val,
            min_val=min_val,
            max_val=max_val,
            ci_low=mean_val,
            ci_high=mean_val,
        )

    std_val = float(np.std(arr, ddof=1))
    if std_val <= _ZERO_VAR_EPS:
        return MetricDistributionStats(
            mean=mean_val,
            std=0.0,
            median=median_val,
            iqr=iqr_val,
            min_val=min_val,
            max_val=max_val,
            ci_low=mean_val,
            ci_high=mean_val,
        )

    t_crit = float(stats.t.ppf(1.0 - alpha_val / 2.0, df=n - 1))
    half_width = t_crit * std_val / math.sqrt(n)
    return MetricDistributionStats(
        mean=mean_val,
        std=std_val,
        median=median_val,
        iqr=iqr_val,
        min_val=min_val,
        max_val=max_val,
        ci_low=mean_val - half_width,
        ci_high=mean_val + half_width,
    )


def compute_shapiro_wilk(
    values: Sequence[float],
    *,
    alpha: float = 0.05,
) -> ShapiroWilkResult:
    """Run Shapiro-Wilk normality check, skipping cleanly when n < 3 or std == 0."""
    alpha_val = _validate_alpha(alpha)
    arr = _validate_finite_vector(values, label="Shapiro-Wilk values")
    if arr.size < 3 or float(np.std(arr, ddof=1)) <= _ZERO_VAR_EPS:
        return ShapiroWilkResult(
            statistic=1.0,
            p_value=1.0,
            is_normal=True,
            skipped_zero_variance=True,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = stats.shapiro(arr)
    stat_val = float(res.statistic)
    p_val = float(res.pvalue)
    if not (math.isfinite(stat_val) and math.isfinite(p_val)):
        return ShapiroWilkResult(
            statistic=1.0,
            p_value=1.0,
            is_normal=True,
            skipped_zero_variance=True,
        )
    clamped_p = min(1.0, max(0.0, p_val))
    return ShapiroWilkResult(
        statistic=stat_val,
        p_value=clamped_p,
        is_normal=clamped_p >= alpha_val,
        skipped_zero_variance=False,
    )


def compute_friedman_test(
    mae_by_model: Sequence[Sequence[float]],
    *,
    alpha: float = 0.05,
) -> FriedmanTestResult:
    """Run non-parametric Friedman omnibus test across k >= 3 paired model error vectors."""
    alpha_val = _validate_alpha(alpha)
    if len(mae_by_model) < 3:
        return FriedmanTestResult(statistic=0.0, p_value=1.0, significant=False)

    arrays = [_validate_finite_vector(row, label="Friedman model MAE") for row in mae_by_model]
    n_runs = int(arrays[0].size)
    if n_runs < 2 or any(int(arr.size) != n_runs for arr in arrays):
        raise DataValidationError("Friedman test requires equal-length vectors with n >= 2.")

    matrix = np.vstack(arrays)
    if np.all(np.ptp(matrix, axis=0) <= _ZERO_VAR_EPS):
        return FriedmanTestResult(statistic=0.0, p_value=1.0, significant=False)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = stats.friedmanchisquare(*arrays)
    stat_val = float(res.statistic)
    p_val = float(res.pvalue)
    if not (math.isfinite(stat_val) and math.isfinite(p_val)):
        return FriedmanTestResult(statistic=0.0, p_value=1.0, significant=False)
    clamped_p = min(1.0, max(0.0, p_val))
    return FriedmanTestResult(
        statistic=stat_val,
        p_value=clamped_p,
        significant=clamped_p < alpha_val,
    )


def apply_holm_bonferroni(raw_p_values: Sequence[float]) -> tuple[float, ...]:
    """Apply monotonic step-down Holm-Bonferroni correction clamped to [0, 1]."""
    m = len(raw_p_values)
    if m == 0:
        return ()
    for p in raw_p_values:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise DataValidationError(f"p-values must be finite in [0, 1], got {p}.")

    order = sorted(range(m), key=lambda idx: raw_p_values[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = (m - rank) * float(raw_p_values[idx])
        running_max = min(1.0, max(running_max, scaled))
        adjusted[idx] = running_max
    return tuple(adjusted)


def compute_pairwise_wilcoxon(
    model_names: Sequence[str],
    mae_by_model: Sequence[Sequence[float]],
    *,
    alpha: float = 0.05,
) -> tuple[PairwiseComparisonResult, ...]:
    """Run paired Wilcoxon signed-rank tests with Holm-Bonferroni correction and Cohen's d_z."""
    alpha_val = _validate_alpha(alpha)
    if len(model_names) != len(mae_by_model):
        raise DataValidationError("model_names and mae_by_model must have equal length.")
    if len(model_names) < 2:
        return ()

    arrays = [_validate_finite_vector(row, label="Wilcoxon MAE") for row in mae_by_model]
    n_runs = int(arrays[0].size)
    if any(int(arr.size) != n_runs for arr in arrays):
        raise DataValidationError("All model MAE vectors must have equal length.")

    raw_rows: list[tuple[str, str, float, float, float, float | None, str | None]] = []
    raw_ps: list[float] = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            name_a = model_names[i]
            name_b = model_names[j]
            diff = arrays[i] - arrays[j]
            mean_diff = float(np.mean(diff))

            if bool(np.all(np.abs(diff) <= _ZERO_VAR_EPS)):
                raw_rows.append((name_a, name_b, 0.0, 0.0, 1.0, 0.0, None))
                raw_ps.append(1.0)
                continue

            std_diff = float(np.std(diff, ddof=1)) if n_runs >= 2 else 0.0
            cohens_d: float | None
            if std_diff <= _ZERO_VAR_EPS:
                cohens_d = 0.0 if abs(mean_diff) <= _ZERO_VAR_EPS else None
            else:
                cohens_d = mean_diff / std_diff

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
            stat_val = float(res.statistic)
            p_raw = float(res.pvalue)
            if not (math.isfinite(stat_val) and math.isfinite(p_raw)):
                stat_val = 0.0
                p_raw = 1.0
            p_raw = min(1.0, max(0.0, p_raw))

            if abs(mean_diff) <= _ZERO_VAR_EPS:
                better: str | None = None
            else:
                better = name_a if mean_diff < 0.0 else name_b

            raw_rows.append((name_a, name_b, mean_diff, stat_val, p_raw, cohens_d, better))
            raw_ps.append(p_raw)

    adjusted_ps = apply_holm_bonferroni(raw_ps)
    return tuple(
        PairwiseComparisonResult(
            model_a=name_a,
            model_b=name_b,
            mean_mae_diff=mean_diff,
            wilcoxon_statistic=stat_val,
            p_raw=p_raw,
            p_holm=p_holm,
            cohens_d=cohens_d,
            better_model=better,
            significant=p_holm < alpha_val,
        )
        for (name_a, name_b, mean_diff, stat_val, p_raw, cohens_d, better), p_holm in zip(
            raw_rows, adjusted_ps, strict=True
        )
    )


def compute_diebold_mariano_pairs(
    model_names: Sequence[str],
    actuals: Sequence[float],
    preds_by_model: Sequence[Sequence[float]],
    *,
    alpha: float = 0.05,
) -> tuple[DieboldMarianoResult, ...]:
    """Run pairwise Diebold-Mariano squared-error tests with Bartlett Newey-West HAC variance."""
    alpha_val = _validate_alpha(alpha)
    if len(model_names) != len(preds_by_model):
        raise DataValidationError("model_names and preds_by_model must have equal length.")
    if len(model_names) < 2:
        return ()

    y = _validate_finite_vector(actuals, label="DM actuals")
    t_len = int(y.size)
    pred_arrays = [_validate_finite_vector(p, label="DM predictions") for p in preds_by_model]
    if any(int(p.size) != t_len for p in pred_arrays):
        raise DataValidationError("All DM prediction vectors must match actuals length.")

    errors_sq = [(y - p) ** 2 for p in pred_arrays]
    raw_rows: list[tuple[str, str, float, float, str | None]] = []
    raw_ps: list[float] = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            name_a = model_names[i]
            name_b = model_names[j]
            if t_len < 2:
                raw_rows.append((name_a, name_b, 0.0, 1.0, None))
                raw_ps.append(1.0)
                continue

            d = errors_sq[i] - errors_sq[j]
            d_mean = float(np.mean(d))
            d_centered = d - d_mean
            # Biased 1/T autocovariance estimator guarantees PSD under Bartlett weights.
            gamma_0 = float(np.dot(d_centered, d_centered)) / t_len
            max_lag = min(max(1, int(t_len ** (1.0 / 3.0))), t_len - 1)
            hac_sum = gamma_0
            for lag in range(1, max_lag + 1):
                gamma_k = float(np.dot(d_centered[lag:], d_centered[:-lag])) / t_len
                weight = 1.0 - lag / (max_lag + 1.0)
                hac_sum += 2.0 * weight * gamma_k
            var_mean = hac_sum / t_len

            if not math.isfinite(var_mean) or var_mean <= _HAC_VAR_EPS:
                raw_rows.append((name_a, name_b, 0.0, 1.0, None))
                raw_ps.append(1.0)
                continue

            dm_stat = d_mean / math.sqrt(var_mean)
            p_raw = float(2.0 * stats.t.sf(abs(dm_stat), df=t_len - 1))
            if not (math.isfinite(dm_stat) and math.isfinite(p_raw)):
                raw_rows.append((name_a, name_b, 0.0, 1.0, None))
                raw_ps.append(1.0)
                continue
            p_raw = min(1.0, max(0.0, p_raw))
            if abs(d_mean) <= _ZERO_VAR_EPS:
                better: str | None = None
            else:
                better = name_a if d_mean < 0.0 else name_b
            raw_rows.append((name_a, name_b, dm_stat, p_raw, better))
            raw_ps.append(p_raw)

    adjusted_ps = apply_holm_bonferroni(raw_ps)
    return tuple(
        DieboldMarianoResult(
            model_a=name_a,
            model_b=name_b,
            dm_statistic=dm_stat,
            p_raw=p_raw,
            p_holm=p_holm,
            better_model=better,
            significant=p_holm < alpha_val,
        )
        for (name_a, name_b, dm_stat, p_raw, better), p_holm in zip(
            raw_rows, adjusted_ps, strict=True
        )
    )


def compute_directional_binomial(
    actuals: Sequence[float],
    predictions: Sequence[float],
    reference_closes: Sequence[float],
    *,
    alpha: float = 0.05,
) -> DirectionalBinomialResult:
    """One-sided Binomial test (H0: p = 0.50, H1: p > 0.50) over non-flat actual moves."""
    alpha_val = _validate_alpha(alpha)
    y = _validate_finite_vector(actuals, label="Binomial actuals")
    p = _validate_finite_vector(predictions, label="Binomial predictions")
    ref = _validate_finite_vector(reference_closes, label="Binomial reference_closes")
    if not (y.size == p.size == ref.size):
        raise DataValidationError("Binomial test inputs must have identical length.")

    n_trials = 0
    n_hits = 0
    for actual, pred, base in zip(y, p, ref, strict=True):
        actual_dir = _sign(float(actual - base))
        if actual_dir == 0:
            continue
        n_trials += 1
        if _sign(float(pred - base)) == actual_dir:
            n_hits += 1

    if n_trials == 0:
        return DirectionalBinomialResult(
            n_hits=0,
            n_trials=0,
            observed_accuracy=0.0,
            p_value=1.0,
            significant=False,
        )

    res = stats.binomtest(n_hits, n_trials, p=0.5, alternative="greater")
    p_val = min(1.0, max(0.0, float(res.pvalue)))
    return DirectionalBinomialResult(
        n_hits=n_hits,
        n_trials=n_trials,
        observed_accuracy=n_hits / n_trials,
        p_value=p_val,
        significant=p_val < alpha_val,
    )
