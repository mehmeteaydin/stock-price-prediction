"""Evaluation metrics, feature filtering, and chronological 70/15/15 validation utilities."""

from stock_price_prediction.evaluation.benchmark import (
    DEFAULT_BENCHMARK_ALPHA,
    DEFAULT_BENCHMARK_RUNS,
    MIN_BENCHMARK_RUNS,
    VALID_BENCHMARK_MODES,
    run_statistical_benchmark,
    validate_benchmark_params,
)
from stock_price_prediction.evaluation.feature_filter import (
    DEFAULT_MAX_CORRELATION,
    DEFAULT_MIN_VARIANCE,
    VarianceCorrelationFilter,
    build_unfiltered_summary,
    validate_filter_thresholds,
)
from stock_price_prediction.evaluation.metrics import (
    compute_metrics,
    directional_accuracy,
    mae,
    mape,
    rmse,
)
from stock_price_prediction.evaluation.runner import evaluate_and_forecast
from stock_price_prediction.evaluation.split import (
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VAL_RATIO,
    ChronologicalSplit,
    WalkForwardFold,
    split_train_val_test,
    split_walk_forward,
)
from stock_price_prediction.evaluation.stats import (
    apply_holm_bonferroni,
    compute_diebold_mariano_pairs,
    compute_directional_binomial,
    compute_distribution_stats,
    compute_friedman_test,
    compute_pairwise_wilcoxon,
    compute_shapiro_wilk,
)

__all__ = [
    "ChronologicalSplit",
    "DEFAULT_BENCHMARK_ALPHA",
    "DEFAULT_BENCHMARK_RUNS",
    "DEFAULT_MAX_CORRELATION",
    "DEFAULT_MIN_VARIANCE",
    "DEFAULT_TEST_RATIO",
    "DEFAULT_TRAIN_RATIO",
    "DEFAULT_VAL_RATIO",
    "MIN_BENCHMARK_RUNS",
    "VALID_BENCHMARK_MODES",
    "VarianceCorrelationFilter",
    "WalkForwardFold",
    "apply_holm_bonferroni",
    "build_unfiltered_summary",
    "compute_diebold_mariano_pairs",
    "compute_directional_binomial",
    "compute_distribution_stats",
    "compute_friedman_test",
    "compute_metrics",
    "compute_pairwise_wilcoxon",
    "compute_shapiro_wilk",
    "directional_accuracy",
    "evaluate_and_forecast",
    "mae",
    "mape",
    "rmse",
    "run_statistical_benchmark",
    "split_train_val_test",
    "split_walk_forward",
    "validate_benchmark_params",
    "validate_filter_thresholds",
]
